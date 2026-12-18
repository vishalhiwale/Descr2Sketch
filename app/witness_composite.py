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
from src.latent.gender_editor import detect_gender_presentation
from src.stylegan.sketch_renderer import render_pencil_sketch, render_pencil_sketch_baseline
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


def detect_facial_hair_request(text: str) -> str | None:
    text = (text or "").lower().replace("-", " ")
    if re.search(r"\b(clean shaven|clean shaven|no facial hair|without facial hair|remove (the )?(beard|mustache|moustache))\b", text):
        return "clean_shaven"
    if re.search(r"\b(add|with|having|a)\s+(a\s+)?(mustache|moustache)\b|\bmustache\b|\bmoustache\b", text):
        return "mustache"
    if re.search(r"\b(stubble|goatee|beard)\b", text):
        return "beard"
    return None


def unsupported_features(text: str) -> list[str]:
    checks = [
        ("facial hair", r"\b(moustache|mustache|beard|goatee|stubble|clean[- ]shaven)\b",
         "Mustache and clean-shaven have coarse classifier-guided controls; beard style/density is not directly represented."),
        ("hair", r"\b(hair|hairstyle|bald|balding|buzz ?cut|crew cut|sideburns|fringe|bangs|straight|wavy|curly|coily|side[- ]part)\b",
         "Bald, fringe/bangs, straight, and wavy have classifier-guided controls; hair length and most named hairstyles remain unsupported."),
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
    cli.add_argument("--seed", type=int, default=None,
                     help="Optional seed for reproducible fresh-latent generation; omitted means a new candidate each run.")
    cli.add_argument("--initialization", choices=("random", "attribute"), default="random",
                     help="random: start from a fresh StyleGAN latent and guide it with parsed attributes (default); attribute: deterministic Attribute->W+ starting point.")
    cli.add_argument("--non-interactive", action="store_true")
    args = cli.parse_args()
    if not args.prompt.strip():
        cli.error("--prompt cannot be empty")
    if args.steps < 1:
        cli.error("--steps must be >= 1")
    if args.preservation < 0:
        cli.error("--preservation must be >= 0")

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_dir = Path(args.output_dir).resolve() if args.output_dir else (
        ROOT / "outputs" / "composites" / f"session_{session_id}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    parser = TextAttributeParser()
    parsed = parser.parse(args.prompt)
    attributes, recognized, defaults = parsed_parts(parsed)
    attributes = validate_attributes(attributes)
    hair_attributes = getattr(parsed, "hair_attributes", {}) or {}
    active_hair_attributes = {k: v for k, v in hair_attributes.items() if v is not None}

    print("\n" + "=" * 72)
    print("FinalV — PERSISTENT-LATENT COMPOSITE + SKETCH OUTPUT")
    print("=" * 72)
    print("Prompt:", args.prompt)
    print(f"Initialization: {args.initialization}")
    print(f"Generation seed: {args.seed if args.seed is not None else 'random per run'}")
    print("\nRecognized mappings:")
    for k, v in recognized.items():
        print(f"  {k}: {v}")
    if defaults:
        print("Defaults used (not explicit prompt constraints):", ", ".join(defaults))
    print("Description-conditioned face attributes:", ", ".join(recognized.keys()) or "none")
    if active_hair_attributes:
        from src.latent.hair_editor import requested_hair_targets
        preview_targets, preview_unsupported = requested_hair_targets(hair_attributes)
        print("Recognized hair descriptors:")
        for key, value in active_hair_attributes.items():
            print(f"  {key}: {value}")
        if preview_targets:
            print("Hair classifier targets to optimize:")
            for key, value in preview_targets.items():
                print(f"  {key}: {value:g}")
        if preview_unsupported:
            print("Hair controls not directly supported by CelebA labels:")
            for item in preview_unsupported:
                print(f"  - {item}")
    for warning in unsupported_features(args.prompt):
        print("LIMITATION:", warning)
    initial_gender_presentation = detect_gender_presentation(args.prompt)
    initial_facial_hair_request = detect_facial_hair_request(args.prompt)
    gender_words = re.search(
        r"\b(masculine|masculine[- ]looking|man|male|boy|feminine|feminine[- ]looking|woman|female|girl)\b",
        args.prompt, re.I,
    )
    if gender_words and initial_gender_presentation is None:
        print("LIMITATION: Both masculine and feminine terms were found; no gender-presentation edit will be guessed.")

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

        gender_edit_metrics = None
        gender_comparison_image = None
        hair_edit_metrics = None
        hair_unsupported = []
        facial_hair_edit_metrics = None
        facial_hair_unsupported = []
        generated_seed = None
        actual_initialization = None
        if initial:
            photo, details = face_generator.generate_from_attributes(
                attributes,
                refine=True,
                refinement_steps=args.steps,
                return_details=True,
                gender_presentation=initial_gender_presentation,
                gender_strength=0.75,
                seed=args.seed,
                initialization=args.initialization,
                conditioning_attributes=list(recognized.keys()),
                hair_attributes=hair_attributes,
                facial_hair_request=initial_facial_hair_request,
            )
            latent = details["final_w_plus"].detach().clone().to(face_generator.device)
            gender_edit_metrics = details.get("gender_edit")
            gender_comparison_image = details.get("gender_comparison_image")
            hair_edit_metrics = details.get("hair_edit")
            hair_unsupported = details.get("hair_unsupported", [])
            facial_hair_edit_metrics = details.get("facial_hair_edit")
            facial_hair_unsupported = details.get("facial_hair_unsupported", [])
            generated_seed = details.get("seed")
            actual_initialization = details.get("initialization", args.initialization)
        else:
            if latent is None:
                raise RuntimeError("Persistent W+ latent is missing; cannot apply an edit.")
            # Refine the EXISTING latent, not a newly predicted W+.
            # Gender presentation is handled by a separate classifier-guided W+ editor.
            morphology_changes = [name for name in changed if name in attributes.to_dict()]
            if morphology_changes:
                face_generator.refiner.W_REG_WEIGHT = args.preservation
                try:
                    result = face_generator.refiner.refine(
                        initial_w_plus=latent,
                        target=attributes,
                        steps=args.steps,
                        optimize_attributes=morphology_changes,
                    )
                finally:
                    face_generator.refiner.W_REG_WEIGHT = original_w_reg
                latent = result.w_plus.detach().clone().to(face_generator.device)

            requested_gender = detect_gender_presentation(instruction)
            if requested_gender is not None:
                gender_result = face_generator.apply_gender_presentation(
                    latent, presentation=requested_gender, strength=0.65, steps=24,
                )
                latent = gender_result["w_plus"].detach().clone().to(face_generator.device)
                gender_edit_metrics = gender_result["metrics"]
                gender_comparison_image = gender_result.get("comparison_image")

            requested_facial_hair = detect_facial_hair_request(instruction)
            if requested_facial_hair is not None:
                facial_result = face_generator.apply_facial_hair_request(
                    latent, request=requested_facial_hair, steps=18,
                )
                latent = facial_result["w_plus"].detach().clone().to(face_generator.device)
                facial_hair_edit_metrics = facial_result.get("metrics")
                facial_hair_unsupported = facial_result.get("unsupported", [])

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
        # Preserve the prior sketch output for direct comparison; the refined sketch
        # is a separate derived artifact and does not alter the photo or latent.
        sketch_baseline = render_pencil_sketch_baseline(current_photo)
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
        sketch_baseline_path = out_dir / f"revision_{revision:03d}_sketch_baseline.png"
        current_photo.save(photo_path, format="PNG")
        sketch.save(sketch_path, format="PNG")
        sketch_baseline.save(sketch_baseline_path, format="PNG")
        gender_comparison_path = None
        if gender_comparison_image is not None:
            gender_comparison_path = out_dir / f"revision_{revision:03d}_gender_comparison.png"
            gender_comparison_image.save(gender_comparison_path, format="PNG")
        current_sketch_path = sketch_path

        record = {
            "pipeline": "FinalV",
            "session_id": session_id,
            "revision": revision,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "initial_prompt": args.prompt,
            "revision_instruction": instruction,
            "changed_attributes": changed,
            "gender_presentation_request": (
                initial_gender_presentation if initial else detect_gender_presentation(instruction)
            ),
            "gender_edit_metrics": gender_edit_metrics,
            "gender_comparison_path": str(gender_comparison_path) if gender_comparison_path else None,
            "facial_hair_request": (
                initial_facial_hair_request if initial else detect_facial_hair_request(instruction)
            ),
            "facial_hair_edit_metrics": facial_hair_edit_metrics,
            "facial_hair_unsupported_controls": facial_hair_unsupported,
            "generation_seed": generated_seed,
            "initialization": actual_initialization,
            "attributes": attributes.to_dict(),
            "hair_attributes": hair_attributes,
            "hair_conditioning_status": (
                "classifier_guided_for_available_celeba_labels"
                if hair_edit_metrics else (
                    "parsed_but_no_direct_supported_label"
                    if active_hair_attributes else "not_specified"
                )
            ),
            "hair_edit_metrics": hair_edit_metrics,
            "hair_unsupported_controls": hair_unsupported,
            "unsupported_features": warnings or [],
            "photo_path": str(photo_path),
            "sketch_path": str(sketch_path),
            "sketch_baseline_path": str(sketch_baseline_path),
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
            "sketch_method": "Refined PIL tonal pencil stylization with smoothed microtexture and restrained edge emphasis; baseline also saved for comparison",
            "caveats": [
                "Sketch conversion is a stylization step, not a sketch-trained generator.",
                "Gender presentation uses a conservative multi-objective per-image optimizer: Male score is guided while the other 39 CelebA probabilities, image similarity, and W+ movement are regularized. Failed preservation checks restore the pre-edit latent. This is not a learned semantic direction, and exact jaw/eye/nose geometry is not measured without a landmark model.",
                "Initial generation starts from a fresh StyleGAN latent. Only parser-recognized trained face attributes are optimized; unspecified defaults are not treated as explicit facts. Hair editing uses existing CelebA-40 labels where available (Bald, Bangs, Straight_Hair, Wavy_Hair) via classifier-guided W+ optimization. Hair length and most named hairstyles are not directly represented by CelebA labels, so they remain unsupported. Classifier probabilities are proxies; this is not full free-form text-to-image conditioning.",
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
        print(f"  Sketch (refined): {sketch_path}")
        print(f"  Sketch (baseline): {sketch_baseline_path}")
        print(f"  Photo : {photo_path}")
        if gender_comparison_path:
            print(f"  Gender comparison: {gender_comparison_path}")
        print(f"  JSON  : {out_dir / f'revision_{revision:03d}.json'}")

    save_revision(args.prompt, list(recognized.keys()), unsupported_features(args.prompt), initial=True)
    if args.non_interactive:
        print("\nInitial composite complete.")
        return

    print("\nCorrections: make the eyes smaller | make the jaw a little narrower | fuller lips | make it more masculine/feminine")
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

        # Non-morphology edits (presentation / facial hair) must be allowed to run
        # even when no 15-attribute geometry field changed.
        has_presentation_request = detect_gender_presentation(instruction) is not None
        has_facial_hair_request = detect_facial_hair_request(instruction) is not None
        if not result.changed and not has_presentation_request and not has_facial_hair_request:
            continue
        if result.changed:
            attribute_history.append(attributes.to_dict())
            attributes = result.attributes
        save_revision(instruction, result.changed, result.unsupported)

    print("\nSession finished.")
    print("Output folder:", out_dir)
    print("Latest sketch:", current_sketch_path)
    print("History:", out_dir / "session.json")


if __name__ == "__main__":
    main()
