from pathlib import Path
import sys


# ---------------------------------------------------------
# Add FinalV root to Python path
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from src.core.model_manager import ModelManager


def main():

    print()
    print("=" * 72)
    print("FINALV — MODEL LOADING TEST")
    print("=" * 72)

    manager = ModelManager(
        root=ROOT,
        device="cuda",
    )

    manager.load()

    status = manager.status()

    print()
    print("Model status:")

    for key, value in status.items():
        print(f"  {key}: {value}")

    # -----------------------------------------------------
    # Assertions
    # -----------------------------------------------------

    assert status["stylegan_loaded"], (
        "StyleGAN was not loaded."
    )

    assert status["attribute_encoder_loaded"], (
        "Attribute encoder was not loaded."
    )

    assert status["attribute_to_wplus_loaded"], (
        "Attribute-to-W+ model was not loaded."
    )

    # -----------------------------------------------------
    # StyleGAN architecture
    # -----------------------------------------------------

    assert manager.stylegan.z_dim == 512

    assert manager.stylegan.w_dim == 512

    assert manager.stylegan.num_ws == 18

    # -----------------------------------------------------
    # Attribute → W+
    # -----------------------------------------------------

    assert (
        manager.attribute_to_wplus.condition_dim
        == 40
    )

    assert (
        manager.attribute_to_wplus.num_ws
        == 18
    )

    assert (
        manager.attribute_to_wplus.w_dim
        == 512
    )

    print()
    print("=" * 72)
    print("FINALV MODEL FOUNDATION: PASS")
    print("=" * 72)
    print()


if __name__ == "__main__":
    main()