from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageDraw
from src.core.face_generator import FaceGenerator
from src.latent.gender_editor import GenderPresentationEditor, load_celeba_classifier


def main():
    p = argparse.ArgumentParser(description="FinalV bidirectional gender-presentation pilot")
    p.add_argument("--presentation", choices=("masculine", "feminine", "both"), default="both")
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--strength", type=float, default=0.65)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--output-dir", default=str(ROOT / "outputs" / "gender_pilot"))
    args = p.parse_args()

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    classifier_path = ROOT.parent / "V2" / "Data" / "CelebA" / "models" / "all40_classifier" / "celeba_all40_best.pt"
    if not classifier_path.exists():
        raise FileNotFoundError(f"CelebA all-40 classifier not found: {classifier_path}")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading FinalV generator and existing 15-attribute models...")
    facegen = FaceGenerator(root=ROOT, device=str(device))
    # Use the existing attribute-to-W+ model's output for a deterministic default AttributeSet.
    from src.attributes.schema import AttributeSet, TARGET_RANGES, DEFAULT_CATEGORICAL
    vals = {name: spec["median"] for name, spec in TARGET_RANGES.items()}
    vals.update(DEFAULT_CATEGORICAL)
    attrs = AttributeSet.from_dict(vals)
    w_plus = facegen.attributes_to_wplus(attrs)

    # Save the same base face so both directions share the same starting W+.
    base = facegen.synthesizer.synthesize(w_plus)
    base_path = out / f"seed_{args.seed}_baseline.png"
    base.save(base_path)

    print("Loading CelebA all-40 classifier...")
    classifier = load_celeba_classifier(classifier_path, device)
    editor = GenderPresentationEditor(facegen.generator, classifier, device)
    modes = ("masculine", "feminine") if args.presentation == "both" else (args.presentation,)
    panels = [("Baseline", base)]
    reports = {}
    for mode in modes:
        print(f"Editing {mode} presentation...")
        result = editor.edit(w_plus, mode, strength=args.strength, steps=args.steps)
        image_path = out / f"seed_{args.seed}_{mode}.png"
        result["edited_image"].save(image_path)
        result["baseline_image"].save(out / f"seed_{args.seed}_{mode}_baseline.png")
        (out / f"seed_{args.seed}_{mode}.json").write_text(json.dumps(result["metrics"], indent=2), encoding="utf-8")
        panels.append((mode.title(), result["edited_image"]))
        reports[mode] = result["metrics"]
        print(f"  Male score: {result['metrics']['base_male_probability']:.4f} -> {result['metrics']['final_male_probability']:.4f}")
        print(f"  Saved: {image_path}")

    # Contact sheet with labels
    thumb_w, thumb_h = 384, 384
    sheet = Image.new("RGB", (thumb_w * len(panels), thumb_h + 34), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, image) in enumerate(panels):
        image = image.convert("RGB").resize((thumb_w, thumb_h))
        sheet.paste(image, (i * thumb_w, 34))
        draw.text((i * thumb_w + 8, 8), label, fill="black")
    contact = out / "gender_presentation_contact_sheet.jpg"
    sheet.save(contact, quality=92)
    (out / "summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"\nContact sheet: {contact}")
    print("Compare the images visually. A changed classifier score alone is not proof of a good edit.")


if __name__ == "__main__":
    main()
