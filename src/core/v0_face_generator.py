from __future__ import annotations

import json
from pathlib import Path

import torch

from src.attributes.encoder import encode_condition
from src.attributes.schema import AttributeSet
from src.core.device import get_device
from src.core.model_manager import FinalVPaths, ModelManager
from src.latent.refiner import WPlusRefiner
from src.stylegan.synthesizer import StyleGANSynthesizer


class FaceGenerator:
    # """
    # Production face generation pipeline.

    # Modes:
    #   direct:
    #       attributes -> 40-D condition -> Attribute->W+ -> StyleGAN

    #   refined:
    #       attributes -> 40-D condition -> Attribute->W+
    #       -> validated V5 W+ refinement -> StyleGAN
    # """

    def __init__(self, root, device="cuda"):
        self.root = Path(root).resolve()
        self.device = get_device(device)

        print("\n" + "=" * 72)
        print("FinalV — Production Model Foundation")
        print("=" * 72)
        print(f"Device: {self.device}")

        self.paths = FinalVPaths(self.root)
        self.manager = ModelManager(self.root, self.device)
        self.manager.load()

        self.generator = self.manager.stylegan
        self.attribute_encoder = self.manager.attribute_encoder
        self.attribute_to_wplus = self.manager.attribute_to_wplus

        self.synthesizer = StyleGANSynthesizer(
            self.generator,
            self.device,
        )

        self.refiner = WPlusRefiner(
            generator=self.generator,
            encoder=self.attribute_encoder,
            synthesizer=self.synthesizer,
            device=self.device,
        )

    def attributes_to_wplus(self, attributes: AttributeSet):
        condition = encode_condition(
            attributes,
            device=self.device,
        )
        with torch.no_grad():
            w_plus = self.attribute_to_wplus(condition)
        return w_plus

    def generate_from_attributes(
        self,
        attributes: AttributeSet,
        refine: bool = True,
        refinement_steps: int = 20,
        return_details: bool = False,
    ):
        initial_w_plus = self.attributes_to_wplus(attributes)

        refinement_result = None
        final_w_plus = initial_w_plus

        if refine:
            refinement_result = self.refiner.refine(
                initial_w_plus=initial_w_plus,
                target=attributes,
                steps=refinement_steps,
            )
            final_w_plus = refinement_result.w_plus

        image = self.synthesizer.synthesize(final_w_plus)

        if return_details:
            return image, {
                "refined": bool(refine),
                "refinement_steps": refinement_steps if refine else 0,
                "initial_w_plus": initial_w_plus.detach().cpu(),
                "final_w_plus": final_w_plus.detach().cpu(),
                "refinement": refinement_result,
            }

        return image

    def generate_from_attributes_to_file(
        self,
        attributes: AttributeSet,
        output_path,
        refine: bool = True,
        refinement_steps: int = 20,
        save_metadata: bool = True,
    ):
        output_path = Path(output_path).resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)

        image, details = self.generate_from_attributes(
            attributes,
            refine=refine,
            refinement_steps=refinement_steps,
            return_details=True,
        )

        image.save(output_path)

        metadata_path = output_path.with_suffix(".json")

        if save_metadata:
            refinement = details["refinement"]

            metadata = {
                "pipeline": "FinalV",
                "mode": "refined" if refine else "direct",
                "refinement_steps": details["refinement_steps"],
                "attributes": attributes.to_dict(),
                "output_image": str(output_path),
            }

            if refinement is not None:
                metadata["refinement_metrics"] = {
                    "final_loss": refinement.final_loss,
                    "continuous_loss": refinement.continuous_loss,
                    "categorical_loss": refinement.categorical_loss,
                    "w_regularization": refinement.w_regularization,
                    "smoothness_regularization": refinement.smoothness_regularization,
                    "steps": refinement.steps,
                }

                metadata["refinement_history"] = refinement.history

            metadata_path.write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )

        return output_path
