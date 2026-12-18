from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image, ImageChops, ImageStat

from src.attributes.validator import validate_attributes
from src.core.face_generator import FaceGenerator
from src.text.parser import TextAttributeParser
from src.text.correction_resolver import resolve_correction
from src.stylegan.sketch_renderer import render_pencil_sketch
from src.stylegan.region_preserver import preserve_nonface_regions


def write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def parsed_parts(parsed: Any):
    for key in ("attributes", "recognized", "defaults_used"):
        if not hasattr(parsed, key):
            raise TypeError(f"Text parser result missing .{key}; check your existing parser.py.")
    if not isinstance(parsed.recognized, dict):
        raise TypeError("Text parser result .recognized must be a dictionary.")
    return parsed.attributes, parsed.recognized, list(parsed.defaults_used)


def unsupported_features(text: str) -> list[str]:
    checks = [
        ("gender presentation", r"\b(man|male|masculine|woman|female|feminine)\b",
         "Gender presentation is not a trained control in the current model."),
        ("facial hair", r"\b(moustache|mustache|beard|goatee|stubble)\b",
         "Moustache/beard is not directly controllable in the current model."),
        ("hair", r"\b(hair|hairstyle|bald|balding|buzz ?cut|crew cut|sideburns|fringe|bangs)\b",
         "Hair style/length is not directly controllable in the current model."),
    ]
    return [message for _, pattern, message in checks if re.search(pattern, text, re.I)]


def main() -> None:
    cli = argparse.ArgumentParser(
        description="FinalV persistent-latent witness composite with sketch output."
    )
    cli.add_argument("--prompt", required=True)
    cli.add_argument("--output-dir", default=None)
    cli.add_argument("--steps", type=int, default=20)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    cli.add_argument("--preservation", type=float, default=0.02,
                     help="W+ preservation coefficient for edits; higher means less latent movement.")
    cli.add_argument("--non-interactive", action="store_true")
    args = cli.parse_args()
    if not args.prompt.strip():
        cli.error("--prompt cannot be empty")
    if args.steps < 1:
        cli.error("--steps must be >= 1")
    if args.preservation < 0:
        cli.error("--preservation must be >= 0")

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (
        ROOT / "outputs" / "composites" / f"session_{session_id}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = TextAttributeParser()
    parsed = parser.parse(args.prompt)
    attributes, recognized, defaults = parsed_parts(parsed)
    attributes = validate_attributes(attributes)

    print("\n" + "=" * 72)
    print("FinalV — PERSISTENT-LATENT COMPOSITE + SKETCH OUTPUT")
    print("=" * 72)
    print("Prompt:", args.prompt)
    print("\nRecognized mappings:")
    for k, v in recognized.items():
        print(f"  {k}: {v}")
    if defaults:
        print("Defaults used:", ", ".join(defaults))
    for warning in unsupported_features(args.prompt):
        print("LIMITATION:", warning)

    print("\nLoading FinalV once...")
    face_generator = FaceGenerator(root=ROOT, device=args.device)
    # Save original refiner weight and apply stronger latent preservation only
    # during revisions. The initial validated generation remains unchanged.
    original_w_reg = face_generator.refiner.W_REG_WEIGHT

    revision = 0
    revisions: list[dict[str, Any]] = []
    latent: torch.Tensor | None = None
    current_photo: Image.Image | None = None
    initial_photo: Image.Image | None = None  # immutable reference for non-face preservation
    current_sketch_path: Path | None = None
    attribute_history: list[dict[str, Any]] = [attributes.to_dict()]
    previous_latent_for_metrics: torch.Tensor | None = None
    previous_photo_for_metrics: Image.Image | None = None
    previous_attributes_for_metrics: dict[str, Any] | None = None

    def save_revision(instruction: str, changed: list[str], warnings: list[str] | None = None,
                      initial: bool = False) -> None:
        nonlocal revision, latent, current_photo, current_sketch_path, initial_photo
        nonlocal previous_latent_for_metrics, previous_photo_for_metrics, previous_attributes_for_metrics
        revision += 1
        latent_before = latent.detach().clone() if latent is not None else None
        photo_before = current_photo.copy() if current_photo is not None else None
        attributes_before = dict(previous_attributes_for_metrics) if previous_attributes_for_metrics is not None else None

        if initial:
            photo, details = face_generator.generate_from_attributes(
                attributes,
                refine=True,
                refinement_steps=args.steps,
                return_details=True,
            )
            latent = details["final_w_plus"].detach().clone().to(face_generator.device)
        else:
            if latent is None:
                raise RuntimeError("Persistent W+ latent is missing; cannot apply an edit.")
            # Refine the EXISTING latent, not a newly predicted W+.
            face_generator.refiner.W_REG_WEIGHT = args.preservation
            try:
                result = face_generator.refiner.refine(
                    initial_w_plus=latent,
                    target=attributes,
                    steps=args.steps,
                    # For ordinary revisions, optimize only the attributes
                    # explicitly changed by this correction.
                    optimize_attributes=changed,
                )
            finally:
                face_generator.refiner.W_REG_WEIGHT = original_w_reg
            latent = result.w_plus.detach().clone().to(face_generator.device)
            photo = face_generator.synthesizer.synthesize(latent)

        if not isinstance(photo, Image.Image):
            raise TypeError(f"Expected PIL image, got {type(photo).__name__}")
        generated_photo = photo.convert("RGB")
        if initial:
            # The initial candidate is the immutable reference. Hair/background are
            # not re-synthesized into later revisions outside the editable face mask.
            initial_photo = generated_photo.copy()
            current_photo = generated_photo
        else:
            if initial_photo is None:
                raise RuntimeError("Initial reference image is missing; cannot preserve non-face regions.")
            current_photo = preserve_nonface_regions(
                reference=initial_photo,
                edited=generated_photo,
                feather_px=max(12, round(generated_photo.width * 0.018)),
            )
        sketch = render_pencil_sketch(current_photo)

        # Diagnostics distinguish a target-resolution issue from latent/image issues.
        latent_delta_l2 = None
        latent_delta_mean_abs = None
        if latent_before is not None and latent is not None:
            delta = (latent.detach().float() - latent_before.to(latent.device).float()).abs()
            latent_delta_l2 = float(torch.linalg.vector_norm(delta).item())
            latent_delta_mean_abs = float(delta.mean().item())

        image_diff_mean_abs = None
        image_diff_changed_fraction = None
        if photo_before is not None:
            before = photo_before.convert("RGB")
            after = current_photo.convert("RGB")
            if before.size != after.size:
                after = after.resize(before.size, Image.Resampling.LANCZOS)
            diff = ImageChops.difference(before, after).convert("L")
            image_diff_mean_abs = float(ImageStat.Stat(diff).mean[0])
            histogram = diff.histogram()
            total_pixels = sum(histogram)
            unchanged = histogram[0] if histogram else total_pixels
            image_diff_changed_fraction = float((total_pixels - unchanged) / max(1, total_pixels))

        photo_path = out_dir / f"revision_{revision:03d}_photo.png"
        sketch_path = out_dir / f"revision_{revision:03d}_sketch.png"
        current_photo.save(photo_path, format="PNG")
        sketch.save(sketch_path, format="PNG")
        current_sketch_path = sketch_path

        record = {
            "pipeline": "FinalV",
            "session_id": session_id,
            "revision": revision,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "initial_prompt": args.prompt,
            "revision_instruction": instruction,
            "changed_attributes": changed,
            "attributes": attributes.to_dict(),
            "unsupported_features": warnings or [],
            "photo_path": str(photo_path),
            "sketch_path": str(sketch_path),
            "latent_persistence": "same W+ tensor reused and refined across revisions; non-face image regions composited from immutable initial candidate",
            "latent_preservation_weight": None if initial else args.preservation,
            "diagnostics": {
                "latent_delta_l2_from_previous": latent_delta_l2,
                "latent_delta_mean_abs_from_previous": latent_delta_mean_abs,
                "photo_mean_absolute_pixel_difference_0_255": image_diff_mean_abs,
                "photo_fraction_of_pixels_changed": image_diff_changed_fraction,
                "attributes_before": attributes_before,
                "attributes_after": attributes.to_dict(),
                "note": "Metrics quantify change, not correctness. A changed image does not prove the requested feature changed; inspect the saved before/after photos.",
            },
            "refinement_steps": args.steps,
            "sketch_method": "PIL grayscale/invert/blur/color-dodge pencil stylization",
            "caveats": [
                "Sketch conversion is a stylization step, not a sketch-trained generator.",
                "Gender presentation, moustache/beard, and hairstyle lack dedicated trained controls; unsupported requests are warnings, not guaranteed edits.",
                "W+ regularization reduces latent drift. Non-face regions are composited from the immutable initial image outside a conservative central-face mask; this is not semantic face parsing and may clip edits near the hairline/face boundary.",
                "Attribute encoder targets are estimates and edits may be imperfect.",
            ],
        }
        write_json(out_dir / f"revision_{revision:03d}.json", record)
        revisions.append(record)
        previous_latent_for_metrics = latent.detach().clone() if latent is not None else None
        previous_photo_for_metrics = current_photo.copy()
        previous_attributes_for_metrics = attributes.to_dict()
        write_json(out_dir / "session.json", {
            "pipeline": "FinalV",
            "session_id": session_id,
            "initial_prompt": args.prompt,
            "latest_revision": revision,
            "revisions": revisions,
        })
        print(f"\nRevision {revision} saved:")
        print(f"  Sketch: {sketch_path}")
        print(f"  Photo : {photo_path}")
        print(f"  JSON  : {out_dir / f'revision_{revision:03d}.json'}")

    save_revision(args.prompt, list(recognized.keys()), unsupported_features(args.prompt), initial=True)
    if args.non_interactive:
        print("\nInitial composite complete.")
        return

    print("\nCorrections: make the eyes smaller | make the jaw a little narrower | fuller lips")
    print("Commands: show | diagnose | undo | quit")
    print("Every revision saves a photo intermediate and a sketch output.")
    while True:
        try:
            instruction = input("\nCorrection> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nEnding session.")
            break
        if not instruction:
            continue
        command = instruction.strip().strip('"').strip("'").lower()
        if command in {"quit", "exit", "q"}:
            break
        if command == "show":
            print(json.dumps(attributes.to_dict(), indent=2))
            print("Latest sketch:", current_sketch_path)
            continue
        if command == "diagnose":
            latest = revisions[-1] if revisions else {}
            print(json.dumps(latest.get("diagnostics", {}), indent=2))
            print("Latest JSON:", out_dir / f"revision_{revision:03d}.json")
            continue
        if command == "undo":
            if len(attribute_history) <= 1:
                print("Nothing to undo.")
                continue
            attribute_history.pop()
            from src.attributes.schema import AttributeSet
            attributes = validate_attributes(AttributeSet.from_dict(attribute_history[-1]))
            # Undo is a multi-attribute restoration, so optimize all supported
            # targets instead of passing an empty feature list.
            save_revision("UNDO: restore previous attribute values", list(attributes.to_dict().keys()), [])
            continue

        result = resolve_correction(attributes, instruction)
        for message in result.messages:
            print(message)
        for warning in result.unsupported:
            print("LIMITATION:", warning)
        if not result.changed:
            continue
        attribute_history.append(attributes.to_dict())
        attributes = result.attributes
        save_revision(instruction, result.changed, result.unsupported)

    print("\nSession finished.")
    print("Output folder:", out_dir)
    print("Latest sketch:", current_sketch_path)
    print("History:", out_dir / "session.json")


if __name__ == "__main__":
    main()
