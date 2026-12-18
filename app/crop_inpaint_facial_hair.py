#!/usr/bin/env python
"""
Localized facial-hair inpainting for centered, near-frontal 1024x1024 face portraits.

This deliberately does NOT use StyleGAN latent search. It inpaints a contextual
crop around the target region, then feathers only the editable region back into
the original image. It does not guarantee a successful edit on every image.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFilter
from diffusers import StableDiffusionInpaintPipeline


def feature_geometry(feature):
    # Coordinates are fractions of the full image. Tuned for centered frontal
    # FFHQ-style portraits; use --roi-json for other compositions.
    if feature == "mustache":
        return {
            "crop": (0.20, 0.42, 0.80, 0.82),
            "mask": (0.30, 0.615, 0.70, 0.705),
            "prompt": (
                "photorealistic close-up of the same person's nose and mouth, "
                "a natural realistic dark brown moustache with individual short hairs, "
                "moustache growing directly on the upper lip, anatomically correct, "
                "same skin, same lighting, same identity, unedited face"
            ),
            "negative": (
                "paint, sticker, drawn moustache, fake overlay, beard covering mouth, "
                "changed nose, changed lips, distorted teeth, extra mouth, blurry, "
                "cartoon, illustration, low quality"
            ),
        }
    if feature == "beard":
        return {
            "crop": (0.18, 0.43, 0.82, 0.96),
            "mask": (0.20, 0.61, 0.80, 0.94),
            "prompt": (
                "photorealistic close-up of the same person's lower face with a "
                "natural realistic short beard, individual facial hairs following "
                "the jaw and chin, anatomically correct, same skin, same lighting, "
                "same identity, unedited nose and lips"
            ),
            "negative": (
                "paint, sticker, fake overlay, moustache only, changed nose, "
                "changed lips, distorted teeth, extra mouth, blurry, cartoon, illustration"
            ),
        }
    raise ValueError("feature must be mustache or beard")


def frac_box_to_pixels(box, w, h):
    x1, y1, x2, y2 = box
    return (int(x1*w), int(y1*h), int(x2*w), int(y2*h))


def make_local_mask(size, feature, mask_box):
    w, h = size
    x1, y1, x2, y2 = frac_box_to_pixels(mask_box, w, h)
    mask = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(mask)
    if feature == "mustache":
        # Rounded, upper-lip-shaped editable area, excluding most of the nose
        # and lower lip. The crop gives the diffusion model surrounding context.
        draw.polygon([
            (x1 + int((x2-x1)*0.03), y1 + int((y2-y1)*0.40)),
            (x1 + int((x2-x1)*0.18), y1 + int((y2-y1)*0.10)),
            (x1 + int((x2-x1)*0.38), y1 + int((y2-y1)*0.02)),
            (x1 + int((x2-x1)*0.50), y1 + int((y2-y1)*0.17)),
            (x1 + int((x2-x1)*0.62), y1 + int((y2-y1)*0.02)),
            (x1 + int((x2-x1)*0.82), y1 + int((y2-y1)*0.10)),
            (x2 - int((x2-x1)*0.03), y1 + int((y2-y1)*0.40)),
            (x2 - int((x2-x1)*0.10), y2 - int((y2-y1)*0.08)),
            (x1 + int((x2-x1)*0.50), y2),
            (x1 + int((x2-x1)*0.10), y2 - int((y2-y1)*0.08)),
        ], fill=255)
    else:
        draw.ellipse((x1, y1, x2, y2), fill=255)
    # Slightly soften mask edge for diffusion, but keep a hard-ish editable center.
    return mask.filter(ImageFilter.GaussianBlur(radius=max(1, int(w * 0.004))))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--feature", choices=["mustache", "beard"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default="runwayml/stable-diffusion-inpainting")
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--strength", type=float, default=0.95)
    p.add_argument("--guidance", type=float, default=8.0)
    p.add_argument("--seed", type=int, default=20261011)
    p.add_argument("--crop-padding", type=float, default=0.0,
                   help="Extra fraction added around crop, e.g. 0.05")
    p.add_argument("--roi-json", default=None,
                   help="Optional JSON with crop and mask normalized boxes: {'crop':[x1,y1,x2,y2],'mask':[x1,y1,x2,y2]}")
    args = p.parse_args()

    inp = Path(args.image).resolve()
    out = Path(args.output).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not inp.is_file():
        raise FileNotFoundError(f"Input image does not exist: {inp}")
    if not (1 <= args.steps <= 100):
        raise ValueError("--steps must be between 1 and 100")
    if not (0.1 <= args.strength <= 1.0):
        raise ValueError("--strength must be between 0.1 and 1.0")

    original = Image.open(inp).convert("RGB")
    W, H = original.size
    geom = feature_geometry(args.feature)
    if args.roi_json:
        user_geom = json.loads(Path(args.roi_json).read_text(encoding="utf-8"))
        geom["crop"] = tuple(user_geom["crop"])
        geom["mask"] = tuple(user_geom["mask"])

    crop_box = frac_box_to_pixels(geom["crop"], W, H)
    crop = original.crop(crop_box)
    cw, ch = crop.size
    # SD inpainting expects a square-ish working crop. Resize to 512x512;
    # final result is resized back and blended into the original resolution.
    working = crop.resize((512, 512), Image.Resampling.LANCZOS)

    # Convert global normalized mask box to crop-relative normalized coordinates.
    cx1, cy1, cx2, cy2 = geom["crop"]
    mx1, my1, mx2, my2 = geom["mask"]
    local_mask_box = (
        max(0.0, (mx1-cx1)/(cx2-cx1)),
        max(0.0, (my1-cy1)/(cy2-cy1)),
        min(1.0, (mx2-cx1)/(cx2-cx1)),
        min(1.0, (my2-cy1)/(cy2-cy1)),
    )
    mask = make_local_mask((512, 512), args.feature, local_mask_box)

    stem = out.stem
    mask_path = out.with_name(stem + "_crop_mask.png")
    crop_path = out.with_name(stem + "_context_crop.png")
    overlay_path = out.with_name(stem + "_mask_overlay.png")
    report_path = out.with_name(stem + "_report.json")
    mask.save(mask_path)
    working.save(crop_path)
    overlay = working.convert("RGBA")
    red = Image.new("RGBA", overlay.size, (255, 0, 0, 0))
    red.putalpha(mask.point(lambda v: int(v * 0.38)))
    Image.alpha_composite(overlay, red).convert("RGB").save(overlay_path)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Device: {device}")
    print(f"Input: {inp}")
    print(f"Crop: {crop_box} from original {W}x{H}; working crop 512x512")
    print(f"Mask preview: {overlay_path}")
    print("Loading inpainting pipeline; model must be available from Hugging Face cache or network...")
    pipe = StableDiffusionInpaintPipeline.from_pretrained(
        args.model, torch_dtype=dtype, safety_checker=None
    )
    pipe = pipe.to(device)
    if device == "cuda":
        try:
            pipe.enable_attention_slicing()
        except Exception:
            pass
        try:
            pipe.enable_vae_slicing()
        except Exception:
            pass

    gen = torch.Generator(device=device).manual_seed(args.seed)
    result = pipe(
        prompt=geom["prompt"],
        negative_prompt=geom["negative"],
        image=working,
        mask_image=mask,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance,
        strength=args.strength,
        generator=gen,
    ).images[0].convert("RGB")

    # Blend generated crop only through a feathered copy of the editable mask.
    # Diffusion may alter surrounding crop pixels; this blend constrains where
    # those changes can enter the final full-resolution image.
    alpha = mask.filter(ImageFilter.GaussianBlur(radius=8))
    result = result.resize((cw, ch), Image.Resampling.LANCZOS)
    alpha = alpha.resize((cw, ch), Image.Resampling.LANCZOS)
    original_crop = original.crop(crop_box)
    blended_crop = Image.composite(result, original_crop, alpha)

    final = original.copy()
    final.paste(blended_crop, (crop_box[0], crop_box[1]))
    final.save(out)

    # Preservation metric outside the actual feathered edit mask, RGB [0,1].
    a = np.asarray(original).astype(np.float32) / 255.0
    b = np.asarray(final).astype(np.float32) / 255.0
    full_alpha = Image.new("L", (W, H), 0)
    full_alpha.paste(alpha, (crop_box[0], crop_box[1]))
    am = np.asarray(full_alpha).astype(np.float32) / 255.0
    outside = am < 0.02
    outside_l1 = float(np.abs(a-b)[outside].mean()) if outside.any() else 0.0
    global_l1 = float(np.abs(a-b).mean())
    report = {
        "method": "crop-context Stable Diffusion inpainting with feathered ROI composite",
        "status": "GENERATED_REQUIRES_VISUAL_REVIEW",
        "feature": args.feature,
        "input": str(inp),
        "output": str(out),
        "mask_preview": str(overlay_path),
        "mask": str(mask_path),
        "crop": str(crop_path),
        "model": args.model,
        "device": device,
        "settings": {"steps": args.steps, "strength": args.strength,
                     "guidance": args.guidance, "seed": args.seed},
        "metrics": {"global_rgb_l1_0_1": global_l1,
                    "outside_feathered_roi_rgb_l1_0_1": outside_l1},
        "note": "Generation completing does not prove the requested feature is visible. Inspect output and mask overlay; this is a centered frontal-face preset."
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved output: {out}")
    print(f"Saved report: {report_path}")
    print(f"Outside editable region RGB L1 (0..1): {outside_l1:.6f}")
    print("IMPORTANT: inspect the mask overlay before judging the result.")


if __name__ == "__main__":
    main()
