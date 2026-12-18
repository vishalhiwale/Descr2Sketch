from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image


class StyleGANSynthesizer:
    """
    Production StyleGAN synthesis wrapper.

    Takes W+ and produces a 1024x1024 RGB image.
    """

    def __init__(
        self,
        generator,
        device: torch.device,
    ):
        self.generator = generator
        self.device = device

    @torch.inference_mode()
    def synthesize_tensor(
        self,
        w_plus: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        w_plus:
            [18, 512] or [B, 18, 512]

        Returns
        -------
        image:
            [B, 3, 1024, 1024]
            values in [0, 1]
        """

        if w_plus.ndim == 2:
            w_plus = w_plus.unsqueeze(0)

        if w_plus.ndim != 3:
            raise ValueError(
                "W+ must have shape "
                "[18,512] or [B,18,512]."
            )

        if w_plus.shape[-2:] != (
            self.generator.num_ws,
            self.generator.w_dim,
        ):
            raise ValueError(
                "W+ shape does not match StyleGAN: "
                f"got {tuple(w_plus.shape)}, "
                f"expected [B,{self.generator.num_ws},"
                f"{self.generator.w_dim}]"
            )

        w_plus = w_plus.to(
            self.device,
            dtype=torch.float32,
        )

        image = self.generator.synthesis(
            w_plus,
            noise_mode="const",
        )

        image = (
            image
            .clamp(-1, 1)
            .add(1)
            .div(2)
        )

        return image

    @torch.inference_mode()
    def synthesize(
        self,
        w_plus: torch.Tensor,
    ) -> Image.Image:

        image = self.synthesize_tensor(
            w_plus
        )[0]

        image = (
            image
            .permute(1, 2, 0)
            .mul(255)
            .round()
            .byte()
            .cpu()
            .numpy()
        )

        return Image.fromarray(
            image,
            mode="RGB",
        )

    def save(
        self,
        image: Image.Image,
        path: str | Path,
    ) -> Path:

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        image.save(
            path,
            format="PNG",
        )

        return path