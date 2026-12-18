from __future__ import annotations
import argparse
import json
from pathlib import Path
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageStat, ImageOps


def compare_images(before_path: Path, after_path: Path, output_dir: Path) -> dict:
    before = Image.open(before_path).convert('RGB')
    after = Image.open(after_path).convert('RGB')
    if after.size != before.size:
        after = after.resize(before.size, Image.Resampling.LANCZOS)

    diff = ImageChops.difference(before, after).convert('L')
    diff_stats = ImageStat.Stat(diff)
    edge_before = ImageOps.grayscale(before).filter(ImageFilter.FIND_EDGES)
    edge_after = ImageOps.grayscale(after).filter(ImageFilter.FIND_EDGES)
    edge_diff = ImageChops.difference(edge_before, edge_after)
    hist = diff.histogram()
    pixels = max(1, before.width * before.height)

    panel_width = min(640, before.width)
    panel_height = max(1, round(before.height * panel_width / before.width))
    before_thumb = before.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    after_thumb = after.resize((panel_width, panel_height), Image.Resampling.LANCZOS)
    header = 48
    sheet = Image.new('RGB', (panel_width * 2, panel_height + header), 'white')
    sheet.paste(before_thumb, (0, header))
    sheet.paste(after_thumb, (panel_width, header))
    draw = ImageDraw.Draw(sheet)
    draw.text((12, 14), 'BEFORE (existing output)', fill='black')
    draw.text((panel_width + 12, 14), 'AFTER (new output)', fill='black')

    output_dir.mkdir(parents=True, exist_ok=True)
    contact_path = output_dir / 'before_after_contact_sheet.png'
    metrics_path = output_dir / 'before_after_metrics.json'
    sheet.save(contact_path)
    metrics = {
        'before_image': str(before_path.resolve()),
        'after_image': str(after_path.resolve()),
        'image_size': list(before.size),
        'mean_absolute_pixel_difference_0_255': float(diff_stats.mean[0]),
        'fraction_of_pixels_changed': float((pixels - hist[0]) / pixels),
        'mean_absolute_edge_difference_0_255': float(ImageStat.Stat(edge_diff).mean[0]),
        'contact_sheet': str(contact_path.resolve()),
        'warning': 'Pixel and edge differences measure image change, not semantic quality or facial-geometry preservation.'
    }
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    return metrics


def main():
    parser = argparse.ArgumentParser(description='Compare an existing FinalV photo with a new run.')
    parser.add_argument('--before', required=True, type=Path, help='Path to the existing/baseline photo')
    parser.add_argument('--after', required=True, type=Path, help='Path to the new photo')
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    result = compare_images(args.before, args.after, args.output_dir)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
