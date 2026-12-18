from __future__ import annotations

import json
import secrets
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
        # Loaded only when the user explicitly requests a gender-presentation edit.
        self._gender_editor = None
        self._hair_editor = None
        self._gender_classifier_checkpoint = (
            self.root.parent
            / "V2" / "Data" / "CelebA" / "models"
            / "all40_classifier" / "celeba_all40_best.pt"
        )

    def _get_gender_editor(self, classifier_checkpoint=None):
        from src.latent.gender_editor import (
            GenderPresentationEditor,
            load_celeba_classifier,
        )

        checkpoint = (
            Path(classifier_checkpoint).resolve()
            if classifier_checkpoint
            else self._gender_classifier_checkpoint
        )
        if self._gender_editor is not None and checkpoint == self._gender_classifier_checkpoint:
            return self._gender_editor

        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Gender-presentation editing requires the existing all-40 CelebA "
                f"classifier checkpoint. Expected it at:\\n  {checkpoint}\\n"
                "Keep the checkpoint outside the source patch; do not retrain or replace "
                "the existing FinalV 40-D condition model."
            )
        classifier = load_celeba_classifier(checkpoint, self.device)
        editor = GenderPresentationEditor(self.generator, classifier, self.device)
        if checkpoint == self._gender_classifier_checkpoint:
            self._gender_editor = editor
        return editor

    def apply_gender_presentation(
        self,
        w_plus: torch.Tensor,
        presentation: str,
        strength: float = 0.65,
        steps: int = 24,
        classifier_checkpoint=None,
    ):
        """Edit an existing W+ latent while retaining its identity as far as possible."""
        editor = self._get_gender_editor(classifier_checkpoint)
        return editor.edit(
            w_plus=w_plus,
            presentation=presentation,
            strength=strength,
            steps=steps,
        )

    def apply_hair_attributes(
        self,
        w_plus: torch.Tensor,
        targets: dict[str, float],
        steps: int = 18,
        classifier_checkpoint=None,
    ):
        """Apply available CelebA hair-label targets to an existing W+ latent."""
        from src.latent.hair_editor import HairAttributeEditor

        checkpoint = (
            Path(classifier_checkpoint).resolve()
            if classifier_checkpoint
            else self._gender_classifier_checkpoint
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Hair-attribute editing requires the existing CelebA-40 classifier at "
                f"{checkpoint}"
            )
        if self._hair_editor is None:
            classifier = self._get_gender_editor(classifier_checkpoint).classifier
            self._hair_editor = HairAttributeEditor(self.generator, classifier, self.device)
        return self._hair_editor.edit(w_plus=w_plus, targets=targets, steps=steps)

    def apply_facial_hair_request(
        self,
        w_plus: torch.Tensor,
        request: str,
        steps: int = 18,
        classifier_checkpoint=None,
    ):
        """Apply an explicit coarse facial-hair request; never infer it from 'masculine' alone."""
        from src.latent.hair_editor import HairAttributeEditor, requested_facial_hair_targets

        targets, unsupported = requested_facial_hair_targets(request)
        if not targets:
            return {"w_plus": w_plus, "metrics": None, "unsupported": unsupported}
        checkpoint = (
            Path(classifier_checkpoint).resolve()
            if classifier_checkpoint
            else self._gender_classifier_checkpoint
        )
        if not checkpoint.is_file():
            raise FileNotFoundError(
                "Facial-hair control requires the existing CelebA-40 classifier at "
                f"{checkpoint}"
            )
        if self._hair_editor is None:
            classifier = self._get_gender_editor(classifier_checkpoint).classifier
            self._hair_editor = HairAttributeEditor(self.generator, classifier, self.device)
        result = self._hair_editor.edit(w_plus=w_plus, targets=targets, steps=steps)
        result["unsupported"] = unsupported
        return result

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
        gender_presentation: str | None = None,
        gender_strength: float = 0.65,
        gender_steps: int = 24,
        seed: int | None = None,
        initialization: str = "random",
        conditioning_attributes: list[str] | tuple[str, ...] | set[str] | None = None,
        hair_attributes: dict[str, str | None] | None = None,
        hair_steps: int = 18,
        facial_hair_request: str | None = None,
    ):
        """Start from a fresh StyleGAN latent and guide it with parsed attributes.

        ``random`` samples z from the pretrained StyleGAN prior, maps it to W+,
        then optimizes that latent toward the parsed AttributeSet. It never starts
        from or retrieves an existing photograph. ``attribute`` is retained only
        as a deterministic comparison/fallback. A supplied seed reproduces z;
        otherwise a fresh seed is generated and recorded.
        """
        if initialization not in {"random", "attribute"}:
            raise ValueError("initialization must be 'random' or 'attribute'")
        if seed is None:
            seed = secrets.randbits(32)
        seed = int(seed)

        if initialization == "random":
            rng = torch.Generator(device=self.device)
            rng.manual_seed(seed)
            z = torch.randn(
                (1, int(self.generator.z_dim)), device=self.device,
                dtype=torch.float32, generator=rng,
            )
            with torch.no_grad():
                initial_w_plus = self.generator.mapping(z, None)
            expected = (1, int(self.generator.num_ws), int(self.generator.w_dim))
            if tuple(initial_w_plus.shape) != expected:
                raise RuntimeError(
                    f"StyleGAN mapping returned {tuple(initial_w_plus.shape)}; expected {expected}"
                )
        else:
            initial_w_plus = self.attributes_to_wplus(attributes)
            if initial_w_plus.ndim == 2:
                initial_w_plus = initial_w_plus.unsqueeze(0)

        refinement_result = None
        gender_result = None
        hair_result = None
        facial_hair_result = None
        final_w_plus = initial_w_plus
        selected_conditioning = (
            sorted(set(conditioning_attributes))
            if conditioning_attributes is not None else None
        )
        # Defaults are stored in AttributeSet, but only parser-recognized values
        # are treated as explicit prompt constraints for a fresh candidate.
        if refine and selected_conditioning:
            refinement_result = self.refiner.refine(
                initial_w_plus=initial_w_plus,
                target=attributes,
                steps=refinement_steps,
                optimize_attributes=selected_conditioning,
            )
            final_w_plus = refinement_result.w_plus

        if gender_presentation is not None:
            w_for_gender = final_w_plus.unsqueeze(0) if final_w_plus.ndim == 2 else final_w_plus
            gender_result = self.apply_gender_presentation(
                w_for_gender, presentation=gender_presentation,
                strength=gender_strength, steps=gender_steps,
            )
            final_w_plus = gender_result["w_plus"]

        # Actually apply the parsed hair request. The previous integration
        # accepted the argument but accidentally omitted this execution block.
        hair_unsupported = []
        if hair_attributes:
            from src.latent.hair_editor import requested_hair_targets
            hair_targets, hair_unsupported = requested_hair_targets(hair_attributes)
            if hair_targets:
                hair_result = self.apply_hair_attributes(
                    final_w_plus,
                    targets=hair_targets,
                    steps=hair_steps,
                )
                final_w_plus = hair_result["w_plus"]

        if facial_hair_request:
            facial_hair_result = self.apply_facial_hair_request(
                final_w_plus, request=facial_hair_request, steps=hair_steps
            )
            final_w_plus = facial_hair_result["w_plus"]

        image = self.synthesizer.synthesize(final_w_plus)
        if return_details:
            return image, {
                "refined": bool(refine and refinement_result is not None),
                "refinement_steps": refinement_steps if refinement_result is not None else 0,
                "conditioning_attributes": selected_conditioning,
                "initialization": initialization,
                "initial_w_plus": initial_w_plus.detach().cpu(),
                "final_w_plus": final_w_plus.detach().cpu(),
                "refinement": refinement_result,
                "gender_edit": gender_result["metrics"] if gender_result is not None else None,
                "gender_comparison_image": gender_result.get("comparison_image") if gender_result is not None else None,
                "hair_edit": hair_result["metrics"] if hair_result is not None else None,
                "hair_unsupported": hair_unsupported,
                "facial_hair_edit": (
                    facial_hair_result.get("metrics")
                    if facial_hair_result is not None else None
                ),
                "facial_hair_unsupported": (
                    facial_hair_result.get("unsupported", [])
                    if facial_hair_result is not None else []
                ),
                "seed": seed,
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
