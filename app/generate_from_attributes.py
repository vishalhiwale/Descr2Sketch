from pathlib import Path
import sys


# ============================================================
# FinalV project root
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ============================================================
# Production imports
# ============================================================

from src.attributes.schema import AttributeSet
from src.core.face_generator import FaceGenerator


def main():

    # --------------------------------------------------------
    # Initialize production generator
    # --------------------------------------------------------

    generator = FaceGenerator(
        root=ROOT,
        device="cuda",
    )

    # --------------------------------------------------------
    # Production attribute specification
    # --------------------------------------------------------

    attributes = AttributeSet(

        # Continuous
        jaw_width_ratio=0.799261,
        cheek_width_ratio=0.896940,
        eye_distance_ratio=0.441001,
        eye_width_ratio=0.197034,
        mouth_width_ratio=0.390542,
        lip_fullness_ratio=0.293845,
        nose_width_ratio=0.293199,
        nose_height_ratio=0.292915,
        chin_width_ratio=0.576694,

        # Categorical
        face_shape="oval",
        eye_shape="almond",
        eyebrow_geometry="arched_medium",
        mouth_state="closed",
        age="20_29",
        expression="happy",
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    output = (
        ROOT
        / "outputs"
        / "generated"
        / "production_face.png"
    )

    # --------------------------------------------------------
    # Generate
    # --------------------------------------------------------

    result = (
        generator
        .generate_from_attributes_to_file(
            attributes=attributes,
            output_path=output,
        )
    )

    print()
    print("=" * 70)
    print("FINALV PRODUCTION GENERATION")
    print("=" * 70)
    print()
    print(f"Output: {result}")
    print()


if __name__ == "__main__":
    main()