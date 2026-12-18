from pathlib import Path

import torch
import torch.nn as nn


class AttributeToWPlus(nn.Module):
    """
    Production Attribute -> W+ predictor.

    Input:
        40-dimensional attribute condition

    Output:
        W+ latent with shape [18, 512]
    """

    def __init__(
        self,
        condition_dim: int = 40,
        num_ws: int = 18,
        w_dim: int = 512,
    ):
        super().__init__()

        self.condition_dim = condition_dim
        self.num_ws = num_ws
        self.w_dim = w_dim

        output_dim = num_ws * w_dim

        self.network = nn.Sequential(
            nn.Linear(
                condition_dim,
                1024,
            ),

            nn.LayerNorm(1024),

            nn.ReLU(inplace=True),

            nn.Dropout(0.10),

            nn.Linear(
                1024,
                1024,
            ),

            nn.LayerNorm(1024),

            nn.ReLU(inplace=True),

            nn.Dropout(0.10),

            nn.Linear(
                1024,
                output_dim,
            ),
        )

    def forward(
        self,
        condition: torch.Tensor,
    ) -> torch.Tensor:

        single_input = condition.ndim == 1

        if single_input:
            condition = condition.unsqueeze(0)

        if condition.ndim != 2:
            raise ValueError(
                "Expected condition shape "
                f"[40] or [B, 40], "
                f"got {tuple(condition.shape)}"
            )

        if condition.shape[1] != self.condition_dim:
            raise ValueError(
                f"Expected condition dimension "
                f"{self.condition_dim}, "
                f"got {condition.shape[1]}"
            )

        output = self.network(condition)

        output = output.view(
            -1,
            self.num_ws,
            self.w_dim,
        )

        if single_input:
            output = output.squeeze(0)

        return output


def load_attribute_to_wplus(
    checkpoint_path: str | Path,
    device: torch.device,
) -> AttributeToWPlus:

    checkpoint_path = Path(
        checkpoint_path
    ).resolve()

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            "Attribute-to-W+ checkpoint not found:\n"
            f"{checkpoint_path}"
        )

    # -----------------------------------------------------
    # Load checkpoint
    # -----------------------------------------------------

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            "Attribute-to-W+ checkpoint must be "
            "a dictionary."
        )

    # -----------------------------------------------------
    # Read trained model metadata
    # -----------------------------------------------------

    required_keys = [
        "model_state_dict",
        "condition_dim",
        "num_ws",
        "w_dim",
    ]

    missing = [
        key
        for key in required_keys
        if key not in checkpoint
    ]

    if missing:
        raise RuntimeError(
            "Attribute-to-W+ checkpoint is missing "
            "required fields:\n"
            + "\n".join(missing)
        )

    condition_dim = int(
        checkpoint["condition_dim"]
    )

    num_ws = int(
        checkpoint["num_ws"]
    )

    w_dim = int(
        checkpoint["w_dim"]
    )

    # -----------------------------------------------------
    # Validate dimensions
    # -----------------------------------------------------

    if condition_dim != 40:
        raise RuntimeError(
            "Unexpected trained condition dimension: "
            f"{condition_dim}. "
            "FinalV expects 40."
        )

    if num_ws != 18:
        raise RuntimeError(
            "Unexpected trained num_ws: "
            f"{num_ws}. "
            "FinalV expects 18."
        )

    if w_dim != 512:
        raise RuntimeError(
            "Unexpected trained w_dim: "
            f"{w_dim}. "
            "FinalV expects 512."
        )

    # -----------------------------------------------------
    # Build architecture
    # -----------------------------------------------------

    model = AttributeToWPlus(
        condition_dim=condition_dim,
        num_ws=num_ws,
        w_dim=w_dim,
    )

    # -----------------------------------------------------
    # IMPORTANT:
    # The actual weights are inside model_state_dict.
    # -----------------------------------------------------

    state_dict = checkpoint[
        "model_state_dict"
    ]

    if not isinstance(
        state_dict,
        dict,
    ):
        raise RuntimeError(
            "model_state_dict inside the "
            "Attribute-to-W+ checkpoint is invalid."
        )

    # -----------------------------------------------------
    # Strict loading
    # -----------------------------------------------------

    try:

        model.load_state_dict(
            state_dict,
            strict=True,
        )

    except RuntimeError as exc:

        raise RuntimeError(
            "Attribute-to-W+ architecture does "
            "not match its trained checkpoint.\n\n"
            f"{exc}"
        ) from exc

    # -----------------------------------------------------
    # Production inference mode
    # -----------------------------------------------------

    model.to(device)

    model.eval()

    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return model