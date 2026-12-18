from __future__ import annotations

from pathlib import Path

import torch

from src.attributes.encoder import (
    encode_condition,
)

from src.attributes.schema import (
    AttributeSet,
)

from src.core.model_manager import (
    ModelManager,
)

from src.stylegan.synthesizer import (
    StyleGANSynthesizer,
)


class FaceGenerator:
    """
    Main production face generation engine.

    Current production path:

        AttributeSet
            ↓
        40-D condition
            ↓
        Attribute → W+
            ↓
        StyleGAN
            ↓
        1024x1024 face
    """

    def __init__(
        self,
        root: str | Path,
        device: str = "cuda",
    ):

        self.root = Path(
            root
        ).resolve()

        self.models = ModelManager(
            root=self.root,
            device=device,
        )

        self.models.load()

        self.device = self.models.device

        self.synthesizer = (
            StyleGANSynthesizer(
                generator=self.models.stylegan,
                device=self.device,
            )
        )

    @torch.inference_mode()
    def attributes_to_wplus(
        self,
        attributes: AttributeSet,
    ) -> torch.Tensor:
        """
        Convert semantic attributes to W+.
        """

        condition = encode_condition(
            attributes,
            device=self.device,
        )

        w_plus = (
            self.models
            .attribute_to_wplus(
                condition
            )
        )

        return w_plus

    @torch.inference_mode()
    def generate_from_attributes(
        self,
        attributes: AttributeSet,
    ):
        """
        Generate a face directly from attributes.

        Returns:
            PIL.Image
        """

        w_plus = self.attributes_to_wplus(
            attributes
        )

        image = self.synthesizer.synthesize(
            w_plus
        )

        return image

    def generate_from_attributes_to_file(
        self,
        attributes: AttributeSet,
        output_path: str | Path,
    ) -> Path:
        """
        Generate and save a face.
        """

        image = self.generate_from_attributes(
            attributes
        )

        return self.synthesizer.save(
            image,
            output_path,
        )