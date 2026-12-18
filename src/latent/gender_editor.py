from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import torch
import torch.nn.functional as F
from torchvision import models


# Official CelebA attribute order, zero-based. Male is index 20.
CELEBA_ATTRIBUTE_NAMES = [
    "5_o_Clock_Shadow", "Arched_Eyebrows", "Attractive", "Bags_Under_Eyes",
    "Bald", "Bangs", "Big_Lips", "Big_Nose", "Black_Hair", "Blond_Hair",
    "Blurry", "Brown_Hair", "Bushy_Eyebrows", "Chubby", "Double_Chin",
    "Eyeglasses", "Goatee", "Gray_Hair", "Heavy_Makeup", "High_Cheekbones",
    "Male", "Mouth_Slightly_Open", "Mustache", "Narrow_Eyes", "No_Beard",
    "Oval_Face", "Pale_Skin", "Pointy_Nose", "Receding_Hairline", "Rosy_Cheeks",
    "Sideburns", "Smiling", "Straight_Hair", "Wavy_Hair", "Wearing_Earrings",
    "Wearing_Hat", "Wearing_Lipstick", "Wearing_Necklace", "Wearing_Necktie", "Young",
]
MALE_INDEX = 20


def _state_dict_from_checkpoint(obj: Any) -> dict:
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model", "net", "classifier"):
            value = obj.get(key)
            if isinstance(value, dict) and value and all(torch.is_tensor(v) for v in value.values()):
                return value
        if obj and all(torch.is_tensor(v) for v in obj.values()):
            return obj
    raise RuntimeError(
        "Could not locate a model state_dict in the CelebA checkpoint. "
        "Inspect checkpoint keys and adapt _state_dict_from_checkpoint()."
    )


def load_celeba_classifier(checkpoint: str | Path, device: torch.device):
    """Load the all-40 CelebA ResNet-18 classifier without changing its weights."""
    raw = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state = _state_dict_from_checkpoint(raw)

    # Support checkpoints saved from DataParallel.
    state = {k.removeprefix("module."): v for k, v in state.items()}
    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 40)

    # Some training scripts wrap the model in a "model." prefix.
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError:
        stripped = {k.removeprefix("model."): v for k, v in state.items()}
        model.load_state_dict(stripped, strict=True)

    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def classifier_input(image: torch.Tensor) -> torch.Tensor:
    """StyleGAN image tensor [B,3,H,W] in [0,1] -> ImageNet-normalized 224x224."""
    image = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    mean = image.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
    std = image.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    return (image - mean) / std


class GenderPresentationEditor:
    """Conservative multi-objective presentation editor for the existing CelebA-40 model.

    It moves the Male classifier score toward a moderate target while preserving the
    other 39 CelebA probabilities, the original image, and W+ as much as possible.
    Candidate edits are rejected when preservation limits fail. This is still a
    classifier-guided optimizer, not a learned disentangled semantic direction.
    """
    def __init__(self, generator, classifier, device: torch.device):
        self.generator = generator
        self.classifier = classifier
        self.device = device

    def edit(
        self,
        w_plus: torch.Tensor,
        presentation: str,
        strength: float = 0.75,
        steps: int = 24,
        lr: float = 0.006,
        latent_weight: float = 0.20,
        attribute_preservation_weight: float = 8.0,
        image_preservation_weight: float = 0.35,
        max_delta: float = 0.12,
        max_non_target_mean_drift: float = 0.04,
        max_non_target_single_drift: float = 0.16,
        layer_start: int = 3,
        layer_end: int = 14,
    ):
        presentation = presentation.lower().strip()
        if presentation not in {"masculine", "feminine"}:
            raise ValueError("presentation must be 'masculine' or 'feminine'")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("strength must be between 0 and 1")
        if steps < 1:
            raise ValueError("steps must be >= 1")

        original = w_plus.detach().to(self.device, dtype=torch.float32)
        if original.ndim == 2:
            original = original.unsqueeze(0)
        if original.shape[0] != 1:
            raise ValueError("Gender editor currently edits one W+ face at a time.")

        mask = torch.zeros_like(original)
        start = max(0, min(layer_start, original.shape[1] - 1))
        end = max(start + 1, min(layer_end, original.shape[1]))
        mask[:, start:end, :] = 1.0
        edited = original.clone().requires_grad_(True)

        def synth(w):
            return self.generator.synthesis(w, noise_mode="const").clamp(-1, 1).add(1).div(2)

        with torch.no_grad():
            base_image = synth(original)
            base_logits = self.classifier(classifier_input(base_image))
            base_probs = torch.sigmoid(base_logits).detach()
            base_male_probability = float(base_probs[0, MALE_INDEX].cpu())

        # Avoid extreme classifier targets. This is a direction, not a requirement
        # to force the classifier to 0/1 or to imply a particular facial-hair style.
        if presentation == "masculine":
            target_probability = base_male_probability + strength * (0.80 - base_male_probability)
            target_probability = min(0.80, max(base_male_probability, target_probability))
        else:
            target_probability = base_male_probability + strength * (0.20 - base_male_probability)
            target_probability = max(0.20, min(base_male_probability, target_probability))
        target_logit = torch.logit(torch.tensor(target_probability, device=self.device).clamp(0.05, 0.95))
        preserved_indices = [i for i in range(base_probs.shape[1]) if i != MALE_INDEX]
        preserved_reference = base_probs[:, preserved_indices]

        optimizer = torch.optim.Adam([edited], lr=lr)
        history = []
        # Keep the best intermediate candidate that satisfies preservation gates.
        # A late optimizer step can drift even after an earlier step was acceptable.
        best_safe = None
        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
            effective = original + delta
            image = synth(effective)
            logits = self.classifier(classifier_input(image))
            probs = torch.sigmoid(logits)

            male_loss = F.smooth_l1_loss(logits[:, MALE_INDEX], target_logit.expand_as(logits[:, MALE_INDEX]))
            non_target_probs = probs[:, preserved_indices]
            attribute_preservation_loss = (non_target_probs - preserved_reference).square().mean()
            image_preservation_loss = F.l1_loss(image, base_image)
            latent_loss = delta.square().mean()
            loss = (
                male_loss
                + attribute_preservation_weight * attribute_preservation_loss
                + image_preservation_weight * image_preservation_loss
                + latent_weight * latent_loss
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                after_delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
                after_image = synth(original + after_delta)
                after_probs = torch.sigmoid(self.classifier(classifier_input(after_image)))
                after_drift = (after_probs[:, preserved_indices] - preserved_reference).abs()
                after_mean_drift = float(after_drift.mean().cpu())
                after_max_drift = float(after_drift.max().cpu())
                after_male = float(after_probs[0, MALE_INDEX].cpu())
                after_latent_delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
                after_max_latent = float(after_latent_delta.abs().max().cpu())
                moved_in_direction = (
                    after_male > base_male_probability
                    if presentation == "masculine"
                    else after_male < base_male_probability
                )
                safe = (
                    moved_in_direction
                    and after_mean_drift <= max_non_target_mean_drift
                    and after_max_drift <= max_non_target_single_drift
                    and after_max_latent <= max_delta + 1e-6
                )
                history.append({
                    "step": step + 1,
                    "loss": float(loss.detach().cpu()),
                    "male_probability": after_male,
                    "non_target_mean_abs_drift": after_mean_drift,
                    "non_target_max_abs_drift": after_max_drift,
                    "max_abs_latent_delta": after_max_latent,
                    "safe_candidate": bool(safe),
                    "image_l1_drift": float((after_image - base_image).abs().mean().cpu()),
                })
                if safe and (
                    best_safe is None or
                    (after_male > best_safe["male_probability"] if presentation == "masculine"
                     else after_male < best_safe["male_probability"])
                ):
                    best_safe = {
                        "w": (original + after_latent_delta).detach().clone(),
                        "image": after_image.detach().clone(),
                        "probs": after_probs.detach().clone(),
                        "male_probability": after_male,
                        "step": step + 1,
                    }

        with torch.no_grad():
            proposed_delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
            proposed_w = original + proposed_delta
            proposed_image = synth(proposed_w)
            proposed_logits = self.classifier(classifier_input(proposed_image))
            proposed_probs = torch.sigmoid(proposed_logits)
            drift = (proposed_probs[:, preserved_indices] - preserved_reference).abs()
            mean_non_target_drift = float(drift.mean().cpu())
            max_non_target_drift = float(drift.max().cpu())
            proposed_male_probability = float(proposed_probs[0, MALE_INDEX].cpu())
            image_mean_abs_drift = float((proposed_image - base_image).abs().mean().cpu())
            max_latent_delta = float(proposed_delta.abs().max().cpu())
            mean_latent_delta = float(proposed_delta.abs().mean().cpu())

            moved_correctly = (
                proposed_male_probability > base_male_probability
                if presentation == "masculine"
                else proposed_male_probability < base_male_probability
            )
            accepted = best_safe is not None
            if accepted:
                final_w = best_safe["w"]
                final_image = best_safe["image"]
                final_probs = best_safe["probs"]
                selected_safe_step = best_safe["step"]
            else:
                final_w = original
                final_image = base_image
                final_probs = base_probs
                selected_safe_step = None
            final_male_probability = float(final_probs[0, MALE_INDEX].cpu())
            final_drift = (final_probs[:, preserved_indices] - preserved_reference).abs()
            final_mean_non_target_drift = float(final_drift.mean().cpu())
            final_max_non_target_drift = float(final_drift.max().cpu())
            final_image_mean_abs_drift = float((final_image - base_image).abs().mean().cpu())
            final_latent_delta = (final_w - original).abs()
            final_max_latent_delta = float(final_latent_delta.max().cpu())
            final_mean_latent_delta = float(final_latent_delta.mean().cpu())

        from PIL import Image, ImageDraw
        import numpy as np

        def to_pil(t):
            a = (t[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
            return Image.fromarray(a, "RGB")

        baseline_pil = to_pil(base_image)
        final_pil = to_pil(final_image)
        # A comparison artifact is always returned, including rejected edits.
        thumb_w = 512
        thumb_h = max(1, round(baseline_pil.height * thumb_w / baseline_pil.width))
        left = baseline_pil.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        right = final_pil.resize((thumb_w, thumb_h), Image.Resampling.LANCZOS)
        header_h = 52
        contact = Image.new("RGB", (thumb_w * 2, thumb_h + header_h), "white")
        contact.paste(left, (0, header_h))
        contact.paste(right, (thumb_w, header_h))
        draw = ImageDraw.Draw(contact)
        draw.text((12, 12), f"BEFORE | Male score {base_male_probability:.3f}", fill="black")
        draw.text((thumb_w + 12, 12), f"AFTER | {final_male_probability:.3f} | {'ACCEPTED' if accepted else 'REJECTED'}", fill="black")

        all_attribute_drift = {
            CELEBA_ATTRIBUTE_NAMES[i]: float((final_probs[0, i] - base_probs[0, i]).cpu())
            for i in range(base_probs.shape[1]) if i != MALE_INDEX
        }
        return {
            "w_plus": final_w.detach(),
            "baseline_image": baseline_pil,
            "edited_image": final_pil,
            "comparison_image": contact,
            "metrics": {
                "presentation": presentation,
                "strength": strength,
                "target_male_probability": float(target_probability),
                "base_male_probability": base_male_probability,
                "proposed_male_probability": proposed_male_probability,
                "final_male_probability": final_male_probability,
                "probability_change": final_male_probability - base_male_probability,
                "accepted": bool(accepted),
                "rejection_reason": None if accepted else (
                    "no_intermediate_candidate_passed_preservation_gates"
                ),
                "non_target_mean_abs_probability_drift": final_mean_non_target_drift,
                "non_target_max_abs_probability_drift": final_max_non_target_drift,
                "proposed_non_target_mean_abs_probability_drift": mean_non_target_drift,
                "proposed_non_target_max_abs_probability_drift": max_non_target_drift,
                "selected_safe_step": selected_safe_step,
                "non_target_probability_drift_by_celeba_index": all_attribute_drift,
                "image_mean_abs_drift_0_1": final_image_mean_abs_drift,
                "proposed_image_mean_abs_drift_0_1": image_mean_abs_drift,
                "max_abs_latent_delta": final_max_latent_delta,
                "mean_abs_latent_delta": final_mean_latent_delta,
                "proposed_max_abs_latent_delta": max_latent_delta,
                "proposed_mean_abs_latent_delta": mean_latent_delta,
                "thresholds": {
                    "max_non_target_mean_drift": max_non_target_mean_drift,
                    "max_non_target_single_drift": max_non_target_single_drift,
                    "max_abs_latent_delta": max_delta,
                },
                "loss_weights": {
                    "latent": latent_weight,
                    "non_target_attributes": attribute_preservation_weight,
                    "image_similarity": image_preservation_weight,
                },
                "steps": steps,
                "layers": [start, end - 1],
                "history": history,
                "geometry_preservation_note": "The image-similarity and 39-label losses discourage drift, but no landmark/segmentation model is installed here; exact jaw, eye, nose, mouth, and expression geometry is not directly measured by this editor.",
                "warning": "Classifier scores are proxies. Facial hair, jaw width, and eyebrow geometry remain independent controls and are not inferred from this score.",
            },
        }


_GENDER_PATTERNS = {
    "masculine": re.compile(r"\b(masculine|masculine[- ]looking|man|male|boy)\b", re.I),
    "feminine": re.compile(r"\b(feminine|feminine[- ]looking|woman|female|girl)\b", re.I),
}

def detect_gender_presentation(text: str) -> str | None:
    """
    Return an explicit requested presentation, or None when absent/ambiguous.
    This is intentionally a small deterministic intent detector, not an LLM.
    """
    masculine = bool(_GENDER_PATTERNS["masculine"].search(text or ""))
    feminine = bool(_GENDER_PATTERNS["feminine"].search(text or ""))
    if masculine == feminine:  # neither or both
        return None
    return "masculine" if masculine else "feminine"
