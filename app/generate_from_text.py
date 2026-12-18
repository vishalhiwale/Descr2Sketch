from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torchvision import transforms

from src.attributes.schema import (
    CONTINUOUS_ATTRIBUTES,
    CATEGORICAL_ATTRIBUTES,
)
from src.core.face_generator import FaceGenerator
from src.text.parser import TextAttributeParser
from src.latent.gender_editor import detect_gender_presentation


def get_encoder(manager: Any):
    """Find the already-loaded attribute encoder without changing ModelManager."""
    candidates = (
        "attribute_encoder",
        "encoder",
        "unified_attribute_encoder",
    )
    for name in candidates:
        value = getattr(manager, name, None)
        if isinstance(value, torch.nn.Module):
            return value

    # Some implementations keep loaded modules in a dictionary.
    for name in ("models", "loaded_models"):
        collection = getattr(manager, name, None)
        if isinstance(collection, dict):
            for key in ("attribute_encoder", "encoder", "unified_attribute_encoder"):
                value = collection.get(key)
                if isinstance(value, torch.nn.Module):
                    return value
    return None


def get_category_maps(manager: Any):
    metadata = getattr(manager, "attribute_metadata", None)
    if isinstance(metadata, dict):
        maps = metadata.get("category_maps")
        if isinstance(maps, dict):
            return maps
    return {}


def evaluate_generated_image(image: Image.Image, manager: Any, device: torch.device):
    """
    Evaluate the output with the same frozen 15-attribute encoder.
    This is a model-based estimate, not a guarantee of human-perceived accuracy.
    """
    encoder = get_encoder(manager)
    if encoder is None:
        return {
            "available": False,
            "note": "Could not locate the loaded attribute encoder on ModelManager; generation still succeeded.",
        }

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    encoder.eval()
    with torch.inference_mode():
        output = encoder(tensor)

    if not isinstance(output, dict):
        return {
            "available": False,
            "note": f"Encoder returned unexpected output type: {type(output).__name__}.",
        }

    predicted = {"continuous": {}, "categorical": {}}
    for name in CONTINUOUS_ATTRIBUTES:
        value = output.get("continuous", {}).get(name)
        if value is not None:
            predicted["continuous"][name] = float(value.reshape(-1)[0].detach().cpu())

    maps = get_category_maps(manager)
    for name in CATEGORICAL_ATTRIBUTES:
        logits = output.get("categorical", {}).get(name)
        if logits is None:
            continue
        index = int(logits[0].argmax().detach().cpu())
        classes = maps.get(name, {}).get("classes", [])
        predicted["categorical"][name] = (
            classes[index] if index < len(classes) else {"class_index": index}
        )

    return {
        "available": True,
        "method": "frozen FinalV 15-attribute encoder",
        "warning": (
            "These are encoder predictions on the generated image. They are useful "
            "for automated feedback but are not independent proof of visual correctness."
        ),
        "predicted_attributes": predicted,
    }


def main() -> None:
    cli = argparse.ArgumentParser(
        description="FinalV: natural-language prompt -> attributes -> refined face -> attribute evaluation"
    )
    cli.add_argument("--prompt", required=True, help="Natural-language face description.")
    cli.add_argument("--output", default=None, help="Output PNG path.")
    cli.add_argument("--steps", type=int, default=20, help="W+ refinement steps (default: 20).")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = cli.parse_args()

    if args.steps < 0:
        cli.error("--steps must be >= 0.")
    if not args.prompt.strip():
        cli.error("--prompt cannot be empty.")

    output_path = (
        Path(args.output).resolve()
        if args.output
        else ROOT / "outputs" / "generated" / "text_face.png"
    )
    metadata_path = output_path.with_suffix(".json")

    print("\n" + "=" * 70)
    print("FinalV — TEXT → ATTRIBUTES → FACE → EVALUATION")
    print("=" * 70)
    print(f"\nPrompt:\n  {args.prompt}")

    parsed = TextAttributeParser().parse(args.prompt)
    attributes = parsed.attributes

    print("\nResolved attributes:")
    for name, value in attributes.to_dict().items():
        print(f"  {name:32s}: {value}")

    if parsed.recognized:
        print("\nPrompt mappings used:")
        for name, mapping in parsed.recognized.items():
            print(f"  {name:32s}: {mapping}")

    if parsed.defaults_used:
        print("\nDefaults used:")
        for name in parsed.defaults_used:
            print(f"  - {name}")

    print("\nLoading production generator...")
    generator = FaceGenerator(root=ROOT, device=args.device)

    # FaceGenerator.generate_from_attributes returns a PIL image in the
    # current FinalV production implementation.
    gender_presentation = detect_gender_presentation(args.prompt)
    image = generator.generate_from_attributes(
        attributes,
        refine=args.steps > 0,
        refinement_steps=args.steps,
        gender_presentation=gender_presentation,
    )
    if not isinstance(image, Image.Image):
        raise TypeError(
            "Expected FaceGenerator.generate_from_attributes() to return a PIL Image, "
            f"received {type(image).__name__}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")

    device = torch.device(args.device if args.device == "cpu" or torch.cuda.is_available() else "cpu")
    manager = getattr(generator, "manager", None)
    evaluation = evaluate_generated_image(image, manager, device) if manager is not None else {
        "available": False,
        "note": "FaceGenerator does not expose its ModelManager; image was generated but not evaluated.",
    }

    metadata = {
        "pipeline": "FinalV",
        "mode": "text_with_attribute_evaluation",
        "prompt": args.prompt,
        "resolved_attributes": attributes.to_dict(),
        "recognized": parsed.recognized,
        "defaults_used": parsed.defaults_used,
        "refinement_steps": args.steps,
        "gender_presentation_request": gender_presentation,
        "output_image": str(output_path),
        "evaluation": evaluation,
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print("\n" + "=" * 70)
    print("GENERATED-IMAGE ATTRIBUTE EVALUATION")
    print("=" * 70)
    if evaluation.get("available"):
        predicted = evaluation.get("predicted_attributes", {})
        print("\nEncoder-predicted continuous attributes:")
        for name, value in predicted.get("continuous", {}).items():
            target = attributes.to_dict().get(name)
            delta = value - float(target) if isinstance(target, (int, float)) else None
            delta_text = f" | delta vs target: {delta:+.4f}" if delta is not None else ""
            print(f"  {name:32s}: {value:.6f}{delta_text}")

        print("\nEncoder-predicted categorical attributes:")
        for name, value in predicted.get("categorical", {}).items():
            target = attributes.to_dict().get(name)
            print(f"  {name:32s}: {value} | target: {target}")
        print("\nNote: encoder estimates are diagnostic signals, not proof of visual correctness.")
    else:
        print("Evaluation unavailable:", evaluation.get("note", "unknown reason"))

    print("\n" + "=" * 70)
    print("TEXT GENERATION COMPLETE")
    print("=" * 70)
    print(f"Image   : {output_path}")
    print(f"Metadata: {metadata_path}")
    print()


if __name__ == "__main__":
    main()
