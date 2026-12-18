\
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from src.latent.gender_editor import classifier_input


# Official CelebA attribute indices (zero-based).
HAIR_LABELS = {
    "Bald": 4,
    "Bangs": 5,
    "Straight_Hair": 32,
    "Wavy_Hair": 33,
    "Receding_Hairline": 28,
    "Mustache": 22,
    "No_Beard": 24,
}


def requested_hair_targets(hair_attributes: dict[str, str | None]) -> tuple[dict[str, float], list[str]]:
    """Map only attributes directly represented by CelebA labels.

    Returns classifier targets and descriptions that cannot yet be controlled
    directly. Do not infer a hairstyle/length class from unrelated labels.
    """
    targets: dict[str, float] = {}
    unsupported: list[str] = []

    length = hair_attributes.get("length")
    style = hair_attributes.get("hairstyle")
    texture = hair_attributes.get("texture")

    if length == "bald":
        targets["Bald"] = 1.0
    elif length is not None:
        unsupported.append(f"hair length={length} (CelebA has no direct hair-length label)")

    if style == "fringe":
        targets["Bangs"] = 1.0
    elif style is not None:
        unsupported.append(f"hairstyle={style} (no direct CelebA hairstyle label)")

    if texture == "straight":
        targets["Straight_Hair"] = 1.0
        targets["Wavy_Hair"] = 0.0
    elif texture == "wavy":
        targets["Wavy_Hair"] = 1.0
        targets["Straight_Hair"] = 0.0
    elif texture is not None:
        unsupported.append(f"hair texture={texture} (not represented by current CelebA labels)")

    return targets, unsupported


def requested_facial_hair_targets(request: str | None) -> tuple[dict[str, float], list[str]]:
    """Map only explicit, coarse facial-hair requests to CelebA labels."""
    if not request:
        return {}, []
    value = request.strip().lower().replace("-", "_").replace(" ", "_")
    if value in {"mustache", "moustache"}:
        return {"Mustache": 1.0, "No_Beard": 0.0}, []
    if value in {"clean_shaven", "clean_shaven_face", "no_facial_hair"}:
        return {"No_Beard": 1.0, "Mustache": 0.0}, []
    if value in {"beard", "stubble", "goatee"}:
        # CelebA has no beard-style label. No_Beard=0 is only a coarse proxy.
        return {"No_Beard": 0.0}, [
            f"{value} (CelebA only provides No_Beard, not beard type/length/density)"
        ]
    return {}, [f"facial hair={request} (not represented by a supported CelebA label)"]


class HairAttributeEditor:
    """Classifier-guided hair-related W+ optimization using the existing CelebA-40 model.

    Only early W+ layers are editable in this pilot. This is a coarse hair-region
    prior, not semantic segmentation, so edits can still affect the face.
    """
    def __init__(self, generator, classifier, device):
        self.generator = generator
        self.classifier = classifier
        self.device = torch.device(device)

    def edit(
        self,
        w_plus: torch.Tensor,
        targets: dict[str, float],
        steps: int = 18,
        lr: float = 0.003,
        latent_weight: float = 1.0,
        max_delta: float = 0.08,
        preservation_weight: float = 4.0,
        max_non_target_mean_drift: float = 0.035,
        max_non_target_single_drift: float = 0.12,
    ) -> dict[str, Any]:
        if not targets:
            return {"w_plus": w_plus, "metrics": {"applied_targets": {}, "skipped": True}}
        if steps < 1:
            raise ValueError("steps must be >= 1")
        invalid = set(targets) - set(HAIR_LABELS)
        if invalid:
            raise ValueError(f"Unsupported hair labels: {sorted(invalid)}")
        if any(v not in (0, 1, 0.0, 1.0) for v in targets.values()):
            raise ValueError("Hair classifier targets must be binary 0/1")

        original = w_plus.detach().to(self.device, dtype=torch.float32)
        if original.ndim == 2:
            original = original.unsqueeze(0)
        if original.shape[0] != 1:
            raise ValueError("Hair editor currently supports one face at a time.")

        edited = original.clone().requires_grad_(True)
        # Avoid editing every W+ layer for a texture request. Texture labels use
        # fine layers; coverage/fringe labels can affect broader structure.
        mask = torch.zeros_like(edited)
        layer_ranges = []
        for name in targets:
            if name == "Bald":
                start, end = 0, min(10, edited.shape[1])
            elif name == "Bangs":
                start, end = min(2, edited.shape[1] - 1), min(12, edited.shape[1])
            elif name in {"Mustache", "No_Beard"}:
                start, end = min(8, edited.shape[1] - 1), edited.shape[1]
            else:  # Straight_Hair / Wavy_Hair are primarily texture cues.
                start, end = min(8, edited.shape[1] - 1), edited.shape[1]
            if end <= start:
                end = start + 1
            mask[:, start:end, :] = 1.0
            layer_ranges.append([start, end - 1])

        optimizer = torch.optim.Adam([edited], lr=lr)
        history = []

        def probabilities(w):
            image = self.generator.synthesis(w, noise_mode="const").clamp(-1, 1).add(1).div(2)
            logits = self.classifier(classifier_input(image))
            probs = torch.sigmoid(logits)
            return image, logits, probs

        with torch.no_grad():
            _, _, base_probs = probabilities(original)

        # Preserve all non-target CelebA outputs. Hair edits must not be allowed
        # to freely trade away other classifier attributes to improve one score.
        target_indices = {HAIR_LABELS[name] for name in targets}
        preserved_indices = [i for i in range(base_probs.shape[1]) if i not in target_indices]
        preserved_reference = base_probs[:, preserved_indices].detach()

        for step in range(steps):
            optimizer.zero_grad(set_to_none=True)
            delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
            effective = original + delta
            _, logits, probs = probabilities(effective)
            losses = []
            for name, target in targets.items():
                index = HAIR_LABELS[name]
                desired = torch.full_like(logits[:, index], float(target))
                losses.append(F.binary_cross_entropy_with_logits(logits[:, index], desired))
            target_loss = torch.stack(losses).mean()
            preserved_probs = torch.sigmoid(logits[:, preserved_indices])
            preservation_loss = (preserved_probs - preserved_reference).square().mean()
            delta = (effective - original) * mask
            latent_loss = delta.square().mean()
            loss = (
                target_loss
                + latent_weight * latent_loss
                + preservation_weight * preservation_loss
            )
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
                effective = original + delta
                _, _, probs = probabilities(effective)
                history.append({
                    "step": step + 1,
                    "loss": float(loss.detach().cpu()),
                    "target_loss": float(target_loss.detach().cpu()),
                    "latent_loss": float(latent_loss.detach().cpu()),
                    "preservation_loss": float(preservation_loss.detach().cpu()),
                    "probabilities": {name: float(probs[0, idx].cpu()) for name, idx in HAIR_LABELS.items() if name in targets},
                })

        with torch.no_grad():
            proposed_delta = ((edited - original) * mask).clamp(-max_delta, max_delta)
            proposed_w = original + proposed_delta
            _, _, proposed_probs = probabilities(proposed_w)
            proposed_preserved = proposed_probs[:, preserved_indices]
            drift = (proposed_preserved - preserved_reference).abs()
            mean_non_target_drift = float(drift.mean().cpu())
            max_non_target_drift = float(drift.max().cpu())

            # A conservative gate: reject the edit if the target did not move in
            # the requested direction or non-target classifier attributes drift too far.
            target_improved = True
            for name, target in targets.items():
                before = float(base_probs[0, HAIR_LABELS[name]].cpu())
                after = float(proposed_probs[0, HAIR_LABELS[name]].cpu())
                if target == 1.0 and after <= before:
                    target_improved = False
                if target == 0.0 and after >= before:
                    target_improved = False

            accepted = (
                target_improved
                and mean_non_target_drift <= max_non_target_mean_drift
                and max_non_target_drift <= max_non_target_single_drift
            )
            final_w = proposed_w if accepted else original
            final_delta = proposed_delta if accepted else torch.zeros_like(proposed_delta)
            _, _, final_probs = probabilities(final_w)

        return {
            "w_plus": final_w.detach(),
            "metrics": {
                "applied_targets": targets,
                "accepted": accepted,
                "rejection_reason": None if accepted else (
                    "target_did_not_improve" if not target_improved else
                    "non_target_attribute_drift_exceeded_safety_threshold"
                ),
                "base_probabilities": {name: float(base_probs[0, HAIR_LABELS[name]].cpu()) for name in targets},
                "proposed_probabilities": {name: float(proposed_probs[0, HAIR_LABELS[name]].cpu()) for name in targets},
                "final_probabilities": {name: float(final_probs[0, HAIR_LABELS[name]].cpu()) for name in targets},
                "non_target_mean_abs_probability_drift": mean_non_target_drift,
                "non_target_max_abs_probability_drift": max_non_target_drift,
                "preservation_weight": preservation_weight,
                "max_non_target_mean_drift": max_non_target_mean_drift,
                "max_non_target_single_drift": max_non_target_single_drift,
                "steps": steps,
                "optimized_layer_ranges": layer_ranges,
                "latent_weight": latent_weight,
                "max_abs_latent_delta": float(final_delta.abs().max().cpu()),
                "mean_abs_latent_delta": float(final_delta.abs().mean().cpu()),
                "history": history,
                "warning": "This safety gate preserves non-target CelebA classifier outputs, not exact eye/jaw/nose geometry. W+ layer ranges are not a hair segmentation mask. Inspect the image even when accepted.",
            },
        }
