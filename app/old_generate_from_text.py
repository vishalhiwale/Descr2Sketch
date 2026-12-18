from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.face_generator import FaceGenerator
from src.text.parser import TextAttributeParser


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="FinalV production text-to-face generation."
    )

    parser.add_argument(
        "--prompt",
        type=str,
        required=True,
        help="Natural-language face description.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional output PNG path. Defaults to outputs/generated/text_face.png",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=20,
        help="W+ refinement steps. Default: 20.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        choices=("cuda", "cpu"),
        help="Generation device.",
    )

    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.steps < 0:
        raise ValueError("--steps must be >= 0.")

    output_path = (
        Path(args.output).resolve()
        if args.output
        else ROOT / "outputs" / "generated" / "text_face.png"
    )

    print()
    print("=" * 70)
    print("FinalV — TEXT → ATTRIBUTE → FACE")
    print("=" * 70)

    print()
    print("Prompt:")
    print(f"  {args.prompt}")

    parser = TextAttributeParser()
    parsed = parser.parse(args.prompt)

    print()
    print("Resolved attributes:")
    for name, value in parsed.attributes.to_dict().items():
        print(f"  {name:32s}: {value}")

    if parsed.defaults_used:
        print()
        print("Defaults used:")
        for name in parsed.defaults_used:
            print(f"  - {name}")

    print()
    print("Loading production generator...")

    generator = FaceGenerator(
        root=ROOT,
        device=args.device,
    )

    image = generator.generate_from_attributes(
        parsed.attributes,
        refine=args.steps > 0,
        refinement_steps=args.steps,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, format="PNG")

    metadata_path = output_path.with_suffix(".json")

    metadata = {
        "pipeline": "FinalV",
        "mode": "text",
        "prompt": args.prompt,
        "resolved_attributes": parsed.attributes.to_dict(),
        "recognized": parsed.recognized,
        "defaults_used": parsed.defaults_used,
        "refinement_steps": args.steps,
        "output_image": str(output_path),
        # "generation_details": details,
    }

    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print()
    print("=" * 70)
    print("TEXT GENERATION COMPLETE")
    print("=" * 70)
    print(f"Image   : {output_path}")
    print(f"Metadata: {metadata_path}")
    print()


if __name__ == "__main__":
    main()
