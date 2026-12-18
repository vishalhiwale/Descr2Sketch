from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image, ImageFilter


DEFAULT_MODEL = "runwayml/stable-diffusion-inpainting"


def load_mask(path: Path, size: tuple[int, int], feather: int) -> Image.Image:
    mask = Image.open(path).convert("L")
    if mask.size != size:
        mask = mask.resize(size, Image.Resampling.NEAREST)
    # Strict black/white mask: white pixels are editable, black pixels preserved.
    mask = mask.point(lambda p: 255 if p >= 128 else 0)
    if feather > 0:
        mask = mask.filter(ImageFilter.GaussianBlur(radius=feather))
    return mask


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Optional prompt-guided appearance editor for a FinalV generated face. "
            "This is separate from the existing 40-D attribute model."
        )
    )
    parser.add_argument("--image", required=True, help="Input photo PNG/JPG.")
    parser.add_argument("--mask", required=True, help="Grayscale mask: white=edit, black=preserve.")
    parser.add_argument("--output", required=True, help="Output edited photo path.")
    parser.add_argument(
        "--prompt", required=True,
        help="Describe the desired appearance inside the white mask."
    )
    parser.add_argument(
        "--negative-prompt",
        default=(
            "different person, different identity, deformed face, asymmetrical eyes, "
            "extra facial hair, patchy moustache, blurry, low quality, cartoon, sketch, text"
        ),
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--steps", type=int, default=28)
    parser.add_argument("--guidance", type=float, default=6.0)
    parser.add_argument("--strength", type=float, default=0.42)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--mask-feather", type=int, default=5)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    args = parser.parse_args()

    image_path, mask_path, output_path = map(
        Path, (args.image, args.mask, args.output)
    )
    for path in (image_path, mask_path):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    if args.steps < 1:
        parser.error("--steps must be >= 1")
    if not 0.0 <= args.strength <= 1.0:
        parser.error("--strength must be between 0 and 1")
    if args.mask_feather < 0:
        parser.error("--mask-feather cannot be negative")

    use_cuda = torch.cuda.is_available() and args.device != "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    device = "cuda" if use_cuda else "cpu"
    dtype = torch.float16 if use_cuda else torch.float32

    # Imports are delayed so the existing FinalV application does not require
    # Diffusers unless this optional editor is explicitly run.
    try:
        from diffusers import StableDiffusionInpaintPipeline
    except ImportError as exc:
        raise SystemExit(
            "Missing optional dependencies. In your active FinalV environment run:\n"
            "python -m pip install diffusers transformers accelerate safetensors"
        ) from exc

    image = Image.open(image_path).convert("RGB")
    # SD 1.5 inpainting works best with dimensions divisible by 8.
    w = max(512, (image.width // 8) * 8)
    h = max(512, (image.height // 8) * 8)
    image = image.resize((w, h), Image.Resampling.LANCZOS)
    mask = load_mask(mask_path, (w, h), args.mask_feather)

    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()
    if use_cuda:
        # CPU offload is safer for 6 GB laptop GPUs than moving all weights at once.
        pipe.enable_model_cpu_offload()
    else:
        pipe.to("cpu")

    generator = torch.Generator(device=device).manual_seed(args.seed)
    result = pipe(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        image=image,
        mask_image=mask,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        strength=args.strength,
        generator=generator,
    ).images[0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f"Edited photo saved: {output_path.resolve()}")
    print(f"Model: {args.model}")
    print(f"Device: {device}; seed: {args.seed}; steps: {args.steps}")
    print("Review the output for identity drift before using it as a sketch source.")


if __name__ == "__main__":
    main()
