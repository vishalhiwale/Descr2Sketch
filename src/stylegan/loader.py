import sys
from pathlib import Path

import torch


def import_stylegan(stylegan_repo: str | Path):
    """
    Import the local StyleGAN2-ADA repository.
    """

    stylegan_repo = Path(stylegan_repo).resolve()

    if not stylegan_repo.exists():
        raise FileNotFoundError(
            f"StyleGAN repository not found:\n"
            f"{stylegan_repo}"
        )

    repo_path = str(stylegan_repo)

    if repo_path not in sys.path:
        sys.path.insert(0, repo_path)

    import legacy
    import torch_utils.custom_ops as custom_ops

    return legacy, custom_ops


def disable_custom_ops(custom_ops) -> None:
    """
    Disable StyleGAN CUDA custom-op compilation.

    This forces StyleGAN to use the reference PyTorch
    implementations.

    This is intentional for the FinalV Windows environment.
    """

    custom_ops.get_plugin = lambda *args, **kwargs: None


def load_stylegan(
    checkpoint_path: str | Path,
    stylegan_repo: str | Path,
    device: torch.device,
):
    """
    Load the pretrained FFHQ StyleGAN2-ADA generator.
    """

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"StyleGAN checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    legacy, custom_ops = import_stylegan(
        stylegan_repo
    )

    disable_custom_ops(custom_ops)

    print(
        f"Loading StyleGAN checkpoint:\n"
        f"  {checkpoint_path}"
    )

    with checkpoint_path.open("rb") as file:

        network = legacy.load_network_pkl(file)

    if "G_ema" not in network:
        raise RuntimeError(
            "StyleGAN checkpoint does not contain G_ema."
        )

    generator = network["G_ema"]

    generator = generator.to(device)
    generator.eval()

    for parameter in generator.parameters():
        parameter.requires_grad_(False)

    return generator