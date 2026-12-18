from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFilter

DEFAULT_MODEL = "runwayml/stable-diffusion-inpainting"

# Normalized coordinates for FinalV's centered, frontal 1024x1024 face outputs.
# The moustache mask is intentionally centered over the upper lip, not the nose.
PRESETS = {
    "mustache": {
        "box": (0.355, 0.635, 0.645, 0.715),
        "shape": "ellipse",
        "prompt": (
            "photorealistic clearly visible dark brown moustache directly above the upper lip, "
            "short individual facial hairs following the upper lip line, a natural full moustache "
            "extending from below both nostrils toward the mouth corners, matching the person's "
            "dark brown hair, realistic skin and lighting; preserve the exact nose, lips, expression "
            "and identity"
        ),
        "negative": (
            "beard, goatee, changed nose, changed lips, extra mouth, distorted face, "
            "cartoon, painting, blurry"
        ),
    },
    "beard": {
        "box": (0.205, 0.665, 0.795, 0.955),
        "shape": "ellipse",
        "prompt": (
            "photorealistic clearly visible short dark brown beard covering the chin, jawline and "
            "lower cheeks, natural individual beard hairs, connected neatly to sideburn area, "
            "matching the person's dark brown hair and the scene lighting; preserve the exact nose, "
            "lips, eyes, expression and identity"
        ),
        "negative": (
            "changed mouth, changed nose, distorted jaw, extra lips, cartoon, painting, "
            "blurry, different person"
        ),
    },
    "goatee": {
        "box": (0.355, 0.695, 0.645, 0.925),
        "shape": "ellipse",
        "prompt": (
            "photorealistic clearly visible dark brown goatee around the chin and immediately below "
            "the lower lip, natural short individual facial hairs, matching the person's hair color "
            "and lighting; preserve the exact lips, nose, expression and identity"
        ),
        "negative": (
            "full beard, changed mouth, changed nose, distorted face, cartoon, painting, blurry"
        ),
    },
    "hair": {
        "box": (0.04, 0.015, 0.96, 0.405),
        "shape": "rounded",
        "prompt": (
            "natural realistic dark brown medium-length wavy hairstyle with individual hair strands, "
            "photographic texture and consistent lighting; preserve the person's face and identity"
        ),
        "negative": "hair covering eyes, altered face, deformed forehead, blurry, cartoon, painting",
    },
}

def dimensions_multiple_of_8(image: Image.Image) -> Image.Image:
    w = max(512, (image.width // 8) * 8)
    h = max(512, (image.height // 8) * 8)
    return image.resize((w, h), Image.Resampling.LANCZOS)

def create_mask(size: tuple[int, int], feature: str, feather: int) -> Image.Image:
    width, height = size
    x1, y1, x2, y2 = PRESETS[feature]["box"]
    box = (round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height))
    mask = Image.new("L", size, 0)
    draw = ImageDraw.Draw(mask)
    if PRESETS[feature]["shape"] == "rounded":
        draw.rounded_rectangle(box, radius=max(8, round(width * 0.035)), fill=255)
    else:
        draw.ellipse(box, fill=255)
    return mask.filter(ImageFilter.GaussianBlur(feather)) if feather else mask

def main() -> None:
    parser = argparse.ArgumentParser(
        description="FinalV masked appearance editor for centered frontal generated faces."
    )
    parser.add_argument("--image", required=True, help="Input photo (not pencil sketch).")
    parser.add_argument("--feature", required=True, choices=sorted(PRESETS))
    parser.add_argument("--output", required=True, help="Edited photo output path.")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--prompt", default=None)
    parser.add_argument("--negative-prompt", default=None)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--guidance", type=float, default=7.0)
    parser.add_argument("--strength", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--feather", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true", help="Save mask and overlay only.")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    source_path, output_path = Path(args.image), Path(args.output)
    if not source_path.is_file():
        parser.error(f"Input image not found: {source_path}")
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if not 0 <= args.strength <= 1:
        parser.error("--strength must be between 0 and 1")
    if args.feather < 0:
        parser.error("--feather must be >= 0")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but torch.cuda.is_available() is False")

    source = dimensions_multiple_of_8(Image.open(source_path).convert("RGB"))
    mask = create_mask(source.size, args.feature, args.feather)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path = output_path.with_name(output_path.stem + "_mask.png")
    overlay_path = output_path.with_name(output_path.stem + "_mask_overlay.png")
    mask.save(mask_path)

    # Red overlay makes mask alignment easy to inspect before inference.
    overlay = source.convert("RGBA")
    tint = Image.new("RGBA", source.size, (255, 0, 0, 0))
    tint.putalpha(mask.point(lambda p: int(p * 0.42)))
    Image.alpha_composite(overlay, tint).convert("RGB").save(overlay_path)

    x1, y1, x2, y2 = PRESETS[args.feature]["box"]
    print(f"Feature: {args.feature}")
    print(f"Input: {source_path.resolve()}")
    print(f"Mask: {mask_path.resolve()} (white=editable; black=preserved)")
    print(f"Overlay: {overlay_path.resolve()} (red=editable)")
    print(f"Normalized mask box: x={x1:.3f}..{x2:.3f}, y={y1:.3f}..{y2:.3f}")
    if args.dry_run:
        print("Dry run only. Check the red overlay before inference.")
        return

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32
    try:
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies. Run: python -m pip install diffusers transformers accelerate safetensors"
        ) from exc

    print(f"Loading {args.model!r} on {device}...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    if use_cuda and hasattr(pipe, "enable_model_cpu_offload"):
        pipe.enable_model_cpu_offload()
    else:
        pipe.to(device)

    generator_device = "cuda" if use_cuda else "cpu"
    generator = torch.Generator(device=generator_device).manual_seed(args.seed)
    prompt = args.prompt or PRESETS[args.feature]["prompt"]
    negative = args.negative_prompt or PRESETS[args.feature]["negative"]
    result = pipe(
        prompt=prompt,
        negative_prompt=negative,
        image=source,
        mask_image=mask,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        strength=args.strength,
        generator=generator,
    ).images[0]
    result.save(output_path)
    print(f"Edited photo: {output_path.resolve()}")
    print(f"Settings: steps={args.steps}, guidance={args.guidance}, strength={args.strength}, seed={args.seed}")
    print("Note: the preset assumes a centered frontal face. Inspect overlay and output; generative editing is not guaranteed.")

if __name__ == "__main__":
    main()
