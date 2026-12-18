\
from __future__ import annotations
import argparse
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageStat, ImageFilter, ImageOps


def compare(a_path: Path, b_path: Path) -> dict:
    a = Image.open(a_path).convert("RGB")
    b = Image.open(b_path).convert("RGB")
    if b.size != a.size:
        b = b.resize(a.size, Image.Resampling.LANCZOS)
    diff = ImageChops.difference(a, b).convert("L")
    stat = ImageStat.Stat(diff)
    hist = diff.histogram()
    total = sum(hist)
    unchanged = hist[0]
    # Edge-only difference gives a rough signal for structural changes.
    ea = ImageOps.grayscale(a).filter(ImageFilter.FIND_EDGES)
    eb = ImageOps.grayscale(b).filter(ImageFilter.FIND_EDGES)
    ed = ImageChops.difference(ea, eb)
    return {
        "image_a": str(a_path.resolve()),
        "image_b": str(b_path.resolve()),
        "size": list(a.size),
        "mean_absolute_pixel_difference_0_255": float(stat.mean[0]),
        "fraction_of_changed_pixels": float((total - unchanged) / max(1, total)),
        "mean_edge_difference_0_255": float(ImageStat.Stat(ed).mean[0]),
        "warning": "These metrics quantify pixel/edge changes, not semantic correctness or identity preservation."
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("image_a", type=Path)
    p.add_argument("image_b", type=Path)
    p.add_argument("--output", type=Path, default=None)
    args = p.parse_args()
    result = compare(args.image_a, args.image_b)
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        args.output.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
