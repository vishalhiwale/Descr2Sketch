from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
import torch.nn.functional as F

from src.attributes.schema import (
    AttributeSet,
    CATEGORICAL_ATTRIBUTES,
    CONTINUOUS_ATTRIBUTES,
    CATEGORY_MAPS,
    TARGET_RANGES,
)


@dataclass
class RefinementResult:
    w_plus: torch.Tensor
    initial_w_plus: torch.Tensor
    final_loss: float
    continuous_loss: float
    categorical_loss: float
    w_regularization: float
    smoothness_regularization: float
    steps: int
    history: list[dict]


class WPlusRefiner:
    # """
    # Production implementation of the validated V5 W+ refinement objective.

    # V5 validated settings:
    #   - continuous weights: mouth_width=2, lip_fullness=3, all others=1
    #   - q05/q95-normalized continuous targets
    #   - SmoothL1 beta=0.02
    #   - Adam lr=0.008
    #   - W+ regularization=0.002
    #   - W+ smoothness=0.0005

    # The production default is fewer optimization steps for latency. The
    # objective itself is unchanged; use 140 steps for the original V5 setting.
    # """

    CONTINUOUS_WEIGHTS = {
        "jaw_width_ratio": 1.0,
        "cheek_width_ratio": 1.0,
        "eye_distance_ratio": 1.0,
        "eye_width_ratio": 1.0,
        "mouth_width_ratio": 2.0,
        "lip_fullness_ratio": 3.0,
        "nose_width_ratio": 1.0,
        "nose_height_ratio": 1.0,
        "chin_width_ratio": 1.0,
    }

    LR = 0.008
    W_REG_WEIGHT = 0.002
    SMOOTH_WEIGHT = 0.0005
    SMOOTH_L1_BETA = 0.02
    CATEGORICAL_WEIGHTS = {
        "face_shape": 1.5, "eye_shape": 1.0,
        "eyebrow_geometry": 1.0, "mouth_state": 1.0,
        "age": 2.5, "expression": 1.5,
    }

    def __init__(self, generator, encoder, synthesizer, device):
        self.generator = generator
        self.encoder = encoder
        self.synthesizer = synthesizer
        self.device = torch.device(device)

        self.generator.eval()
        self.encoder.eval()

        for parameter in self.generator.parameters():
            parameter.requires_grad_(False)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

        # The encoder is trained as a normal ImageNet-style ResNet18.
        self.mean = torch.tensor(
            [0.485, 0.456, 0.406],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)
        self.std = torch.tensor(
            [0.229, 0.224, 0.225],
            device=self.device,
            dtype=torch.float32,
        ).view(1, 3, 1, 1)

    def _preprocess_for_encoder(self, image):
        # """
        # Differentiable replacement for the usual PIL/torchvision preprocessing.

        # StyleGAN gives [B,3,H,W] in [0,1]. Resize to the ResNet input size,
        # then apply ImageNet normalization without breaking the W+ gradient.
        # """
        if image.ndim == 3:
            image = image.unsqueeze(0)

        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                f"Expected image tensor [B,3,H,W], got {tuple(image.shape)}"
            )

        image = image.float().clamp(0.0, 1.0)
        image = F.interpolate(
            image,
            size=(224, 224),
            mode="bilinear",
            align_corners=False,
        )
        return (image - self.mean) / self.std

    def _encode(self, image):
        x = self._preprocess_for_encoder(image)
        return self.encoder(x)

    @staticmethod
    def _categorical_target_index(attribute_name: str, value: str) -> int:
        classes = CATEGORY_MAPS[attribute_name]["classes"]
        try:
            return classes.index(value)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {attribute_name}={value!r}; expected one of {classes}"
            ) from exc

    def _continuous_loss(self, prediction, target: AttributeSet, optimize_attributes=None):
        losses = {}
        weighted = []
        selected = set(CONTINUOUS_ATTRIBUTES if optimize_attributes is None else optimize_attributes)

        for name in CONTINUOUS_ATTRIBUTES:
            if name not in selected:
                continue
            range_info = TARGET_RANGES[name]

            low = float(range_info["low"])
            high = float(range_info["high"])

            if high <= low:
                raise ValueError(
                    f"Invalid target range for {name}: "
                    f"low={low}, high={high}"
                )

            low_t = torch.tensor(
                low,
                device=self.device,
                dtype=torch.float32,
            )

            high_t = torch.tensor(
                high,
                device=self.device,
                dtype=torch.float32,
            )

            # ------------------------------------------------------------
            # V4/V5 corrected q05/q95 normalization.
            #
            # prediction is produced by the frozen attribute encoder.
            # We normalize it using the same q05/q95 range used during
            # V4/V5 optimization.
            # ------------------------------------------------------------
            prediction_normalized = (
                prediction[name] - low_t
            ) / (high_t - low_t)

            target_raw = float(getattr(target, name))

            # Keep the target inside the calibrated q05/q95 range.
            target_raw = max(low, min(high, target_raw))
            
            target_normalized = (
                target_raw - low
            ) / (high - low)

            target_tensor = torch.tensor(
                target_normalized,
                device=self.device,
                dtype=torch.float32,
            )

            loss = F.smooth_l1_loss(
                prediction_normalized,
                target_tensor.expand_as(prediction_normalized),
                beta=self.SMOOTH_L1_BETA,
            )

            losses[name] = loss
            weighted.append(
                self.CONTINUOUS_WEIGHTS[name] * loss
            )

        if not weighted:
            return torch.zeros((), device=self.device), losses
        return sum(weighted), losses

    def _categorical_loss(self, categorical_logits, target: AttributeSet, optimize_attributes=None):
        losses = {}
        selected = set(CATEGORICAL_ATTRIBUTES if optimize_attributes is None else optimize_attributes)

        for name in CATEGORICAL_ATTRIBUTES:
            if name not in selected:
                continue
            target_index = self._categorical_target_index(
                name,
                getattr(target, name),
            )
            target_tensor = torch.tensor(
                [target_index],
                device=self.device,
                dtype=torch.long,
            )
            logits = categorical_logits[name]
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)

            raw_loss = F.cross_entropy(logits, target_tensor)
            losses[name] = raw_loss
            losses[f"{name}_weighted"] = raw_loss * self.CATEGORICAL_WEIGHTS.get(name, 1.0)

        if not losses:
            return torch.zeros((), device=self.device), losses
        weighted = [
            losses[f"{name}_weighted"] for name in CATEGORICAL_ATTRIBUTES
            if f"{name}_weighted" in losses
        ]
        return sum(weighted) / max(1, len(weighted)), losses

    def _w_regularization(self, w_plus, initial_w_plus):
        return F.mse_loss(w_plus, initial_w_plus)

    def _smoothness_regularization(self, w_plus):
        # Penalize abrupt changes between neighboring StyleGAN W+ layers.
        if w_plus.shape[1] < 2:
            return torch.zeros((), device=self.device)
        return F.mse_loss(w_plus[:, 1:], w_plus[:, :-1])

    def refine(
        self,
        initial_w_plus: torch.Tensor,
        target: AttributeSet,
        steps: int = 20,
        lr: float | None = None,
        return_history: bool = True,
        optimize_attributes: list[str] | tuple[str, ...] | set[str] | None = None,
    ) -> RefinementResult:
        if steps <= 0:
            raise ValueError("steps must be > 0")

        if initial_w_plus.ndim == 2:
            initial_w_plus = initial_w_plus.unsqueeze(0)

        if initial_w_plus.ndim != 3:
            raise ValueError(
                f"Expected W+ [18,512] or [B,18,512], got "
                f"{tuple(initial_w_plus.shape)}"
            )

        if initial_w_plus.shape[0] != 1:
            raise ValueError("Production refinement currently expects one face at a time.")

        valid_attributes = set(CONTINUOUS_ATTRIBUTES) | set(CATEGORICAL_ATTRIBUTES)
        if optimize_attributes is not None:
            optimize_attributes = set(optimize_attributes)
            unknown = optimize_attributes - valid_attributes
            if unknown:
                raise ValueError(f"Unknown attributes: {sorted(unknown)}")
            if not optimize_attributes:
                raise ValueError("optimize_attributes must contain at least one attribute")
        w0 = initial_w_plus.detach().to(self.device).float()
        w = w0.clone().requires_grad_(True)

        optimizer = torch.optim.Adam(
            [w],
            lr=self.LR if lr is None else float(lr),
        )

        history = []

        for step in range(1, steps + 1):
            optimizer.zero_grad(set_to_none=True)

            image = self.generator.synthesis(
                w,
                noise_mode="const",
            )
            image = (image + 1.0) / 2.0

            encoded = self._encode(image)

            continuous_loss, _continuous_parts = self._continuous_loss(
                encoded["continuous"], target, optimize_attributes=optimize_attributes
            )
            categorical_loss, _categorical_parts = self._categorical_loss(
                encoded["categorical"], target, optimize_attributes=optimize_attributes
            )
            w_reg = self._w_regularization(w, w0)
            smooth_reg = self._smoothness_regularization(w)

            total_loss = (
                continuous_loss
                + categorical_loss
                + self.W_REG_WEIGHT * w_reg
                + self.SMOOTH_WEIGHT * smooth_reg
            )

            total_loss.backward()
            optimizer.step()

            if return_history:
                history.append(
                    {
                        "step": step,
                        "total_loss": float(total_loss.detach().cpu()),
                        "continuous_loss": float(continuous_loss.detach().cpu()),
                        "categorical_loss": float(categorical_loss.detach().cpu()),
                        "w_regularization": float(w_reg.detach().cpu()),
                        "smoothness_regularization": float(smooth_reg.detach().cpu()),
                    }
                )

        final = history[-1] if history else {
            "total_loss": float("nan"),
            "continuous_loss": float("nan"),
            "categorical_loss": float("nan"),
            "w_regularization": float("nan"),
            "smoothness_regularization": float("nan"),
        }

        return RefinementResult(
            w_plus=w.detach().squeeze(0),
            initial_w_plus=w0.detach().squeeze(0),
            final_loss=final["total_loss"],
            continuous_loss=final["continuous_loss"],
            categorical_loss=final["categorical_loss"],
            w_regularization=final["w_regularization"],
            smoothness_regularization=final["smoothness_regularization"],
            steps=steps,
            history=history,
        )
