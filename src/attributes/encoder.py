from __future__ import annotations

import torch

from src.attributes.schema import (
    AttributeSet,
    CATEGORICAL_ATTRIBUTES,
    CONTINUOUS_ATTRIBUTES,
    CATEGORY_MAPS,
    TARGET_RANGES,
)

from src.attributes.validator import (
    validate_attributes,
)


def normalize_continuous(
    attributes: AttributeSet,
) -> list[float]:
    """
    Normalize the nine continuous attributes to [0, 1]
    using the trained target ranges.
    """

    values = []

    for name in CONTINUOUS_ATTRIBUTES:

        value = getattr(attributes, name)

        low = TARGET_RANGES[name]["low"]
        high = TARGET_RANGES[name]["high"]

        normalized = (
            float(value) - low
        ) / (
            high - low
        )

        normalized = max(
            0.0,
            min(1.0, normalized),
        )

        values.append(normalized)

    return values


def encode_condition(
    attributes: AttributeSet,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Convert the 15 semantic attributes into the exact
    40-dimensional condition expected by AttributeToWPlus.

    Layout:

        9 continuous normalized values

        +
        
        6 one-hot categorical blocks:

            face_shape       6
            eye_shape        4
            eyebrow_geometry 5
            mouth_state      4
            age               6
            expression        6

        Total = 40
    """

    attributes = validate_attributes(
        attributes
    )

    condition = []

    # --------------------------------------------------------
    # Continuous
    # --------------------------------------------------------

    condition.extend(
        normalize_continuous(attributes)
    )

    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    for attribute in CATEGORICAL_ATTRIBUTES:

        selected = getattr(
            attributes,
            attribute,
        )

        mapping = CATEGORY_MAPS[
            attribute
        ]["class_to_index"]

        class_count = len(
            CATEGORY_MAPS[attribute]["classes"]
        )

        index = mapping[selected]

        one_hot = [0.0] * class_count

        one_hot[index] = 1.0

        condition.extend(one_hot)

    if len(condition) != 40:
        raise RuntimeError(
            "Production condition encoder produced "
            f"{len(condition)} dimensions. "
            "Expected exactly 40."
        )

    tensor = torch.tensor(
        condition,
        dtype=torch.float32,
        device=device,
    )

    return tensor


def decode_condition(
    condition: torch.Tensor,
) -> AttributeSet:
    """
    Decode a 40-D condition back into semantic attributes.

    Useful for debugging, editing, and pipeline inspection.
    """

    if condition.ndim != 1:
        raise ValueError(
            "decode_condition expects [40]."
        )

    if condition.numel() != 40:
        raise ValueError(
            f"Expected 40 values, got "
            f"{condition.numel()}."
        )

    values = condition.detach().cpu().tolist()

    # --------------------------------------------------------
    # Continuous
    # --------------------------------------------------------

    result = {}

    cursor = 0

    for name in CONTINUOUS_ATTRIBUTES:

        normalized = values[cursor]

        low = TARGET_RANGES[name]["low"]
        high = TARGET_RANGES[name]["high"]

        raw = (
            low
            + normalized * (high - low)
        )

        result[name] = raw

        cursor += 1

    # --------------------------------------------------------
    # Categorical
    # --------------------------------------------------------

    for name in CATEGORICAL_ATTRIBUTES:

        classes = CATEGORY_MAPS[
            name
        ]["classes"]

        block = values[
            cursor:
            cursor + len(classes)
        ]

        index = max(
            range(len(block)),
            key=lambda i: block[i],
        )

        result[name] = classes[index]

        cursor += len(classes)

    return AttributeSet.from_dict(result)