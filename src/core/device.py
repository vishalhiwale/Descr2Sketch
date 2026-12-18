import torch


def get_device(preferred="cuda"):
    # """
    # Resolve the requested device.

    # Accepts either:
    #     - "cuda"
    #     - "cpu"
    #     - torch.device("cuda")
    #     - torch.device("cpu")
    # """

    # Already resolved
    if isinstance(preferred, torch.device):
        if preferred.type == "cuda":
            if torch.cuda.is_available():
                return preferred

            print("WARNING: CUDA requested but unavailable. Falling back to CPU.")
            return torch.device("cpu")

        return preferred

    # String/device name
    preferred = str(preferred).lower().strip()

    if preferred == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")

        print("WARNING: CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")

    if preferred == "cpu":
        return torch.device("cpu")

    # Support explicit CUDA device strings such as cuda:0
    if preferred.startswith("cuda:"):
        if torch.cuda.is_available():
            return torch.device(preferred)

        print("WARNING: CUDA requested but unavailable. Falling back to CPU.")
        return torch.device("cpu")

    raise ValueError(
        f"Unsupported device specification: {preferred!r}. "
        f"Use 'cuda', 'cuda:0', 'cpu', or torch.device(...)."
    )


def describe_device(device):
    """Return a human-readable device description."""

    device = get_device(device)

    if device.type == "cuda":
        index = (
            device.index
            if device.index is not None
            else torch.cuda.current_device()
        )

        name = torch.cuda.get_device_name(index)

        return f"CUDA:{index} - {name}"

    return "CPU"