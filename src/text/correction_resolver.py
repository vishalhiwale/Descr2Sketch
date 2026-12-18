from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from src.attributes.schema import (
    AttributeSet, CONTINUOUS_ATTRIBUTES, CATEGORICAL_ATTRIBUTES,
    CATEGORY_MAPS, TARGET_RANGES,
)
from src.attributes.validator import validate_attributes


@dataclass
class EditResult:
    attributes: AttributeSet
    changed: list[str]
    unsupported: list[str]
    messages: list[str]
    gender_presentation: str | None = None


# Deterministic aliases; values are deliberately conservative because the
# geometry encoder's numeric ranges are dataset-specific.
CATEGORY_ALIASES = {
    "face_shape": {
        "oval": "oval", "round": "round", "square": "square",
        "long": "long", "narrow oval": "oval_narrow",
        "square round": "square_round", "square-round": "square_round",
    },
    "eye_shape": {
        "almond": "almond", "almond-shaped": "almond",
        "narrow": "narrow", "small": "narrow",
        "round": "round", "wide": "wide",
    },
    "eyebrow_geometry": {
        "high arched": "arched_high", "high arch": "arched_high",
        "low arched": "arched_low", "low arch": "arched_low",
        "medium arched": "arched_medium", "arched medium": "arched_medium",
        "slight arch": "slight_arch_medium", "straight": "straight_medium",
    },
    "mouth_state": {
        "closed": "closed", "slightly open": "slightly_open",
        "open": "open", "wide open": "wide_open",
    },
    "age": {
        "under 20": "under_20", "teenager": "under_20",
        "in his twenties": "20_29", "in her twenties": "20_29",
        "twenties": "20_29", "in his thirties": "30_39",
        "in her thirties": "30_39", "thirties": "30_39",
        "in his forties": "40_49", "in her forties": "40_49",
        "forties": "40_49", "in his fifties": "50_59",
        "in her fifties": "50_59", "fifties": "50_59",
        "over 60": "60_plus", "over sixty": "60_plus",
    },
    "expression": {
        "angry": "angry", "fearful": "fear", "afraid": "fear",
        "happy": "happy", "smiling": "happy", "neutral": "neutral",
        "sad": "sad", "surprised": "surprise", "surprise": "surprise",
    },
}

# Map ordinary witness language onto the actual continuous attribute schema.
FEATURES = {
    "jaw_width_ratio": {
        "patterns": [r"\b(jaw|jaws)\b", r"\b(jawline)\b"],
        "smaller": ("narrow", "narrower", "smaller", "less broad", "less wide", "thinner", "reduce", "decrease", "less"),
        "larger": ("broad", "broader", "wider", "larger", "large", "bigger", "big", "stronger", "more prominent", "increase", "expand", "more"),
        "weight": 0.18,
    },
    "eye_width_ratio": {
        "patterns": [r"\b(eyes?|eye size)\b"],
        "smaller": ("smaller", "narrower", "less wide", "squintier", "reduce", "decrease", "less"),
        "larger": ("larger", "bigger", "big", "large", "wider", "more open", "increase", "expand", "more"),
        "weight": 0.10,
    },
    "eye_distance_ratio": {
        "patterns": [r"\b(eye distance|eyes? spacing|space between (the )?eyes)\b"],
        "smaller": ("closer", "closer together", "less far apart", "reduce", "decrease", "less"),
        "larger": ("farther apart", "further apart", "wider set", "more separated", "increase", "expand", "more"),
        "weight": 0.10,
    },
    "cheek_width_ratio": {
        "patterns": [r"\b(cheeks?|cheekbones?)\b"],
        "smaller": ("narrower", "smaller", "less broad", "less wide", "reduce", "decrease", "less"),
        "larger": ("wider", "broader", "fuller", "larger", "large", "bigger", "more prominent", "increase", "expand", "more"),
        "weight": 0.10,
    },
    "mouth_width_ratio": {
        "patterns": [r"\b(mouth)\b"],
        "smaller": ("smaller", "narrower", "less wide", "reduce", "decrease", "less"),
        "larger": ("wider", "larger", "large", "bigger", "big", "increase", "expand", "more"),
        "weight": 0.10,
    },
    "lip_fullness_ratio": {
        "patterns": [r"\b(lips?|lip fullness)\b"],
        "smaller": ("thinner", "less full", "smaller", "less prominent", "reduce", "decrease", "less"),
        "larger": ("fuller", "thicker", "larger", "large", "bigger", "more prominent", "increase", "more"),
        "weight": 0.14,
    },
    "nose_width_ratio": {
        "patterns": [r"\b(nose)\b"],
        "smaller": ("narrower", "smaller", "thinner", "less wide", "reduce", "decrease", "less"),
        "larger": ("wider", "broader", "larger", "large", "bigger", "big", "increase", "expand", "more"),
        "weight": 0.10,
    },
    "nose_height_ratio": {
        "patterns": [r"\b(nose)\b"],
        "smaller": ("shorter", "lower", "smaller", "reduce", "decrease", "less"),
        "larger": ("longer", "higher", "larger", "bigger", "increase", "more"),
        "weight": 0.08,
    },
    "chin_width_ratio": {
        "patterns": [r"\b(chin)\b"],
        "smaller": ("narrower", "smaller", "pointier", "less wide", "less broad", "reduce", "decrease", "less"),
        "larger": ("wider", "broader", "larger", "large", "bigger", "big", "squarer", "increase", "expand", "more"),
        # In the user's saved revision, decreasing this encoded value made the chin
        # look broader. Reverse only the natural-language direction for this control.
        "invert_direction": True,
        "weight": 0.10,
    },
}

UNSUPPORTED_PATTERNS = {
    "facial_hair": r"\b(moustache|mustache|beard|goatee|stubble|clean[- ]shaven)\b",
    "hair": r"\b(hair|hairstyle|hairstyles|bald|balding|buzz ?cut|crew cut|sideburns|fringe|bangs|ponytail)\b",
    "pose_or_view": r"\b(profile|side view|three[- ]quarter|looking left|looking right|head tilted)\b",
}

def _normal(text: str) -> str:
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^a-z0-9_\-\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def _detect_gender_presentation(text: str) -> str | None:
    masculine = bool(re.search(r"\b(masculine|masculine[- ]looking|man|male|boy)\b", text))
    feminine = bool(re.search(r"\b(feminine|feminine[- ]looking|woman|female|girl)\b", text))
    if masculine == feminine:
        return None
    return "masculine" if masculine else "feminine"


def _amount(text: str) -> float:
    # Small/slightly = mild; very/much/significantly = strong.
    if re.search(r"\b(very|much|significantly|a lot|far)\b", text):
        return 1.65
    if re.search(r"\b(slightly|a little|little bit|just a bit|slightly more)\b", text):
        return 0.55
    return 1.0

def _match_category(text: str, current: dict[str, Any]) -> dict[str, Any]:
    updates = {}
    for attr, aliases in CATEGORY_ALIASES.items():
        for phrase, value in sorted(aliases.items(), key=lambda x: len(x[0]), reverse=True):
            if re.search(rf"\b{re.escape(phrase)}\b", text):
                # Avoid treating negation as a positive instruction.
                if re.search(rf"\b(not|isn't|is not|don't make|do not make)\s+(?:it|the face|the eyes|the eyebrows)?\s*{re.escape(phrase)}\b", text):
                    continue
                if value in CATEGORY_MAPS[attr]["classes"]:
                    updates[attr] = value
                    break
    return updates

def _range_values(attr: str) -> tuple[float, float, float]:
    """Support both dict-based and legacy tuple TARGET_RANGES schemas."""
    spec = TARGET_RANGES[attr]
    if isinstance(spec, dict):
        low = spec.get("low")
        high = spec.get("high")
        center = spec.get("median", spec.get("center", (float(low) + float(high)) / 2))
    else:
        low, high, *rest = spec
        center = rest[0] if rest else (float(low) + float(high)) / 2
    return float(low), float(high), float(center)


def resolve_correction(current: AttributeSet, instruction: str) -> EditResult:
    text = _normal(instruction)
    values = current.to_dict()
    original = dict(values)
    messages, unsupported = [], []
    gender_presentation = _detect_gender_presentation(text)
    has_gender_term = bool(re.search(
        r"\b(masculine|masculine[- ]looking|man|male|boy|feminine|feminine[- ]looking|woman|female|girl)\b",
        text,
    ))

    if not text:
        return EditResult(current, [], [], ["Empty correction."])
    if has_gender_term and gender_presentation is None:
        unsupported.append(
            "The correction mentions both masculine and feminine presentation (or is ambiguous); "
            "no gender-presentation edit was applied."
        )

    for key, pattern in UNSUPPORTED_PATTERNS.items():
        if re.search(pattern, text):
            if key == "facial_hair":
                unsupported.append(
                    "Facial hair is not directly controllable in the current model. This package "
                    "does not pretend a moustache/beard was applied."
                )
            elif key == "hair":
                unsupported.append(
                    "Hair style/length is not a directly controllable FinalV attribute."
                )
            else:
                unsupported.append(
                    "Pose/viewpoint is not a directly controllable attribute in the current model."
                )

    # Categorical changes: phrases are checked against supported vocabularies.
    values.update(_match_category(text, values))

    # Direct categorical "not X" handling isn't attempted automatically.
    # Geometry edits require both a feature and a direction.
    magnitude = _amount(text)
    found_geometry = False
    for attr, spec in FEATURES.items():
        if not any(re.search(pattern, text) for pattern in spec["patterns"]):
            continue

        direction = None
        if any(re.search(rf"\b{re.escape(word)}\b", text) for word in spec["smaller"]):
            direction = -1
        if any(re.search(rf"\b{re.escape(word)}\b", text) for word in spec["larger"]):
            # If a phrase has both directions, don't guess.
            if direction == -1:
                messages.append(f"Ambiguous direction for {attr}; no numeric change applied.")
                continue
            direction = 1
        if direction is None:
            continue

        low, high, center = _range_values(attr)
        span = high - low
        if spec.get("invert_direction", False):
            direction *= -1
        delta = span * float(spec["weight"]) * magnitude * direction
        values[attr] = max(float(low), min(float(high), float(values[attr]) + delta))
        found_geometry = True

    # Explicit semantic phrases for face shape and common correction forms.
    # Reuse supported categories instead of making up class labels.
    values = validate_attributes(AttributeSet.from_dict(values)).to_dict()
    changed = [k for k in values if values[k] != original[k]]
    if gender_presentation is not None:
        changed.append("gender_presentation")

    if not changed:
        messages.append(
            "No supported attribute changed. Try 'make the eyes smaller', "
            "'make the jaw a little narrower', 'round face', or 'fuller lips'."
        )
    else:
        messages.append("Updated: " + ", ".join(changed))
        if unsupported:
            messages.append("Unsupported features were not applied.")
    return EditResult(
        AttributeSet.from_dict(values), changed, unsupported, messages,
        gender_presentation=gender_presentation,
    )
