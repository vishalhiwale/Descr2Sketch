from __future__ import annotations

from dataclasses import replace

from src.attributes.schema import (
    AttributeSet,
    CATEGORICAL_ATTRIBUTES,
    CONTINUOUS_ATTRIBUTES,
    CATEGORY_MAPS,
    TARGET_RANGES,
)


class AttributeValidationError(ValueError):
    pass


def validate_attributes(
    attributes: AttributeSet,
) -> AttributeSet:
    """
    Validate and clamp a complete AttributeSet.

    Values outside the trained target ranges are clamped
    because the generator was trained within these ranges.
    """

    values = attributes.to_dict()

    # --------------------------------------------------------
    # Continuous values
    # --------------------------------------------------------

    for name in CONTINUOUS_ATTRIBUTES:

        value = values[name]

        if not isinstance(value, (int, float)):
            raise AttributeValidationError(
                f"{name} must be numeric, "
                f"got {type(value).__name__}"
            )

        if not float("-inf") < float(value) < float("inf"):
            raise AttributeValidationError(
                f"{name} contains a non-finite value."
            )

        low = TARGET_RANGES[name]["low"]
        high = TARGET_RANGES[name]["high"]

        values[name] = min(
            max(float(value), low),
            high,
        )

    # --------------------------------------------------------
    # Categorical values
    # --------------------------------------------------------

    for name in CATEGORICAL_ATTRIBUTES:

        value = values[name]

        valid = CATEGORY_MAPS[name]["classes"]

        if value not in valid:

            raise AttributeValidationError(
                f"Invalid value for '{name}': "
                f"'{value}'. "
                f"Expected one of: {valid}"
            )

    return AttributeSet.from_dict(values)