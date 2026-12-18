from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any


# ============================================================
# CONTINUOUS ATTRIBUTES
# ============================================================

CONTINUOUS_ATTRIBUTES = [
    "jaw_width_ratio",
    "cheek_width_ratio",
    "eye_distance_ratio",
    "eye_width_ratio",
    "mouth_width_ratio",
    "lip_fullness_ratio",
    "nose_width_ratio",
    "nose_height_ratio",
    "chin_width_ratio",
]


# ============================================================
# CATEGORICAL ATTRIBUTES
# ============================================================

CATEGORICAL_ATTRIBUTES = [
    "face_shape",
    "eye_shape",
    "eyebrow_geometry",
    "mouth_state",
    "age",
    "expression",
]


# ============================================================
# TRAINING-DERIVED TARGET RANGES
# ============================================================

TARGET_RANGES = {
    "jaw_width_ratio": {
        "low": 0.760531,
        "high": 0.838125,
        "median": 0.799261,
    },

    "cheek_width_ratio": {
        "low": 0.869337,
        "high": 0.929692,
        "median": 0.896940,
    },

    "eye_distance_ratio": {
        "low": 0.410645,
        "high": 0.471589,
        "median": 0.441001,
    },

    "eye_width_ratio": {
        "low": 0.177946,
        "high": 0.215560,
        "median": 0.197034,
    },

    "mouth_width_ratio": {
        "low": 0.322914,
        "high": 0.494283,
        "median": 0.390542,
    },

    "lip_fullness_ratio": {
        "low": 0.200203,
        "high": 0.414769,
        "median": 0.293845,
    },

    "nose_width_ratio": {
        "low": 0.260499,
        "high": 0.332302,
        "median": 0.293199,
    },

    "nose_height_ratio": {
        "low": 0.268381,
        "high": 0.313126,
        "median": 0.292915,
    },

    "chin_width_ratio": {
        "low": 0.538174,
        "high": 0.617017,
        "median": 0.576694,
    },
}


# ============================================================
# CATEGORICAL MAPS
# ============================================================

CATEGORY_MAPS = {
    "face_shape": {
        "classes": [
            "long",
            "oval",
            "oval_narrow",
            "round",
            "square",
            "square_round",
        ],
        "class_to_index": {
            "long": 0,
            "oval": 1,
            "oval_narrow": 2,
            "round": 3,
            "square": 4,
            "square_round": 5,
        },
    },

    "eye_shape": {
        "classes": [
            "almond",
            "narrow",
            "round",
            "wide",
        ],
        "class_to_index": {
            "almond": 0,
            "narrow": 1,
            "round": 2,
            "wide": 3,
        },
    },

    "eyebrow_geometry": {
        "classes": [
            "arched_high",
            "arched_low",
            "arched_medium",
            "slight_arch_medium",
            "straight_medium",
        ],
        "class_to_index": {
            "arched_high": 0,
            "arched_low": 1,
            "arched_medium": 2,
            "slight_arch_medium": 3,
            "straight_medium": 4,
        },
    },

    "mouth_state": {
        "classes": [
            "closed",
            "open",
            "slightly_open",
            "wide_open",
        ],
        "class_to_index": {
            "closed": 0,
            "open": 1,
            "slightly_open": 2,
            "wide_open": 3,
        },
    },

    "age": {
        "classes": [
            "20_29",
            "30_39",
            "40_49",
            "50_59",
            "60_plus",
            "under_20",
        ],
        "class_to_index": {
            "20_29": 0,
            "30_39": 1,
            "40_49": 2,
            "50_59": 3,
            "60_plus": 4,
            "under_20": 5,
        },
    },

    "expression": {
        "classes": [
            "angry",
            "fear",
            "happy",
            "neutral",
            "sad",
            "surprise",
        ],
        "class_to_index": {
            "angry": 0,
            "fear": 1,
            "happy": 2,
            "neutral": 3,
            "sad": 4,
            "surprise": 5,
        },
    },
}


# ============================================================
# DEFAULTS
# ============================================================

DEFAULT_CATEGORICAL = {
    "face_shape": "oval",
    "eye_shape": "almond",
    "eyebrow_geometry": "arched_medium",
    "mouth_state": "closed",
    "age": "20_29",
    "expression": "neutral",
}


@dataclass
class AttributeSet:
    """
    Complete 15-attribute production representation.

    Nine continuous attributes + six categorical attributes.
    """

    jaw_width_ratio: float
    cheek_width_ratio: float
    eye_distance_ratio: float
    eye_width_ratio: float
    mouth_width_ratio: float
    lip_fullness_ratio: float
    nose_width_ratio: float
    nose_height_ratio: float
    chin_width_ratio: float

    face_shape: str = DEFAULT_CATEGORICAL["face_shape"]
    eye_shape: str = DEFAULT_CATEGORICAL["eye_shape"]
    eyebrow_geometry: str = DEFAULT_CATEGORICAL["eyebrow_geometry"]
    mouth_state: str = DEFAULT_CATEGORICAL["mouth_state"]
    age: str = DEFAULT_CATEGORICAL["age"]
    expression: str = DEFAULT_CATEGORICAL["expression"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(
        cls,
        values: dict[str, Any],
    ) -> "AttributeSet":
        return cls(**values)


# ============================================================
# DESCRIPTIVE HAIR ATTRIBUTES (NOT PART OF THE TRAINED 15-ATTRIBUTE HEAD)
# ============================================================

HAIR_LENGTH_CLASSES = (
    "bald", "very_short", "short", "medium", "long"
)
HAIRSTYLE_CLASSES = (
    "buzz_cut", "crew_cut", "side_part", "fringe", "bob",
    "ponytail", "slicked_back", "layered", "undercut", "curly_style",
)
HAIR_TEXTURE_CLASSES = (
    "straight", "wavy", "curly", "coily"
)


@dataclass
class HairAttributeSet:
    """Hair descriptors parsed from text; not yet learned generator controls."""
    length: str | None = None
    hairstyle: str | None = None
    texture: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
