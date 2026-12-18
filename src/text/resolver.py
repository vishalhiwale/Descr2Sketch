from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src.attributes.schema import (
    AttributeSet,
    HairAttributeSet,
    CATEGORICAL_ATTRIBUTES,
    CONTINUOUS_ATTRIBUTES,
    TARGET_RANGES,
)
from src.attributes.validator import validate_attributes
from src.text.templates import (
    CATEGORICAL_SYNONYMS,
    CONTINUOUS_LEVELS,
    CONTINUOUS_PHRASES,
    LEVEL_WORDS,
)


@dataclass
class ResolutionResult:
    attributes: AttributeSet
    recognized: Dict[str, str] = field(default_factory=dict)
    unrecognized: List[str] = field(default_factory=list)
    defaults_used: List[str] = field(default_factory=list)
    hair_attributes: HairAttributeSet = field(default_factory=HairAttributeSet)


def _normalized_text(text: str) -> str:
    text = text.lower().strip()
    text = text.replace("–", "-").replace("—", "-")
    text = re.sub(r"[^a-z0-9_+\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text


DEFAULT_CATEGORICALS = {
    "face_shape": "oval",
    "eye_shape": "almond",
    "eyebrow_geometry": "arched_medium",
    "mouth_state": "closed",
    "age": "20_29",
    # Neutral is the least assumptive default when the prompt does not specify expression.
    "expression": "neutral",
}


def _defaults() -> Dict[str, object]:
    values: Dict[str, object] = {}

    for name in CONTINUOUS_ATTRIBUTES:
        values[name] = float(TARGET_RANGES[name]["median"])

    for name in CATEGORICAL_ATTRIBUTES:
        if name not in DEFAULT_CATEGORICALS:
            raise RuntimeError(f"No production default defined for {name!r}.")
        values[name] = DEFAULT_CATEGORICALS[name]

    return values


def _find_longest_phrase(text: str, mapping: Dict[str, str]) -> Optional[Tuple[str, str]]:
    # Longest first prevents "arched" from winning over "high arched".
    for phrase in sorted(mapping.keys(), key=len, reverse=True):
        pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
        if re.search(pattern, text):
            return phrase, mapping[phrase]
    return None


def _resolve_categorical(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    # Context is important: "round eyes" must not accidentally become
    # face_shape=round. Each morphology category is therefore resolved in
    # its own local linguistic context.
    context_terms = {
        "face_shape": ("face", "face shape", "facial shape"),
        "eye_shape": ("eye", "eyes", "eye shape"),
        "eyebrow_geometry": ("eyebrow", "eyebrows", "brow", "brows"),
        "mouth_state": ("mouth", "mouth state"),
        "age": (),
        "expression": (),
    }

    for attribute in CATEGORICAL_ATTRIBUTES:
        mapping = CATEGORICAL_SYNONYMS.get(attribute, {})

        for phrase in sorted(mapping.keys(), key=len, reverse=True):
            pattern = rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])"
            matches = list(re.finditer(pattern, text))
            if not matches:
                continue

            canonical = mapping[phrase]

            if attribute in ("age", "expression"):
                match = matches[0]
                values[attribute] = canonical
                recognized[attribute] = f"{phrase} -> {canonical}"
                break

            accepted = False
            for match in matches:
                left = text[max(0, match.start() - 35):match.start()]
                right = text[
                    match.end():min(len(text), match.end() + 35)
                ]
                local_context = f"{left} {right}"

                if any(term in local_context for term in context_terms[attribute]):
                    accepted = True
                    break

            if accepted:
                values[attribute] = canonical
                recognized[attribute] = f"{phrase} -> {canonical}"
                break


def _resolve_age_numbers(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    # Explicit age ranges have priority over generic "young".
    patterns = [
        (r"\b(under|below)\s*20\b", "under_20"),
        (r"\b20\s*(?:-|to)\s*29\b", "20_29"),
        (r"\b30\s*(?:-|to)\s*39\b", "30_39"),
        (r"\b40\s*(?:-|to)\s*49\b", "40_49"),
        (r"\b50\s*(?:-|to)\s*59\b", "50_59"),
        (r"\b60\s*(?:\+|plus|and above)\b", "60_plus"),
    ]

    for pattern, canonical in patterns:
        match = re.search(pattern, text)
        if match:
            values["age"] = canonical
            recognized["age"] = f"{match.group(0)} -> {canonical}"
            return



def _resolve_continuous_numeric(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    # Accept explicit values when the user names the exact production
    # attribute. Values are validated/clamped later by validate_attributes().
    aliases = {
        "jaw_width_ratio": ("jaw_width_ratio", "jaw width ratio"),
        "cheek_width_ratio": ("cheek_width_ratio", "cheek width ratio"),
        "eye_distance_ratio": ("eye_distance_ratio", "eye distance ratio"),
        "eye_width_ratio": ("eye_width_ratio", "eye width ratio"),
        "mouth_width_ratio": ("mouth_width_ratio", "mouth width ratio"),
        "lip_fullness_ratio": ("lip_fullness_ratio", "lip fullness ratio"),
        "nose_width_ratio": ("nose_width_ratio", "nose width ratio"),
        "nose_height_ratio": ("nose_height_ratio", "nose height ratio"),
        "chin_width_ratio": ("chin_width_ratio", "chin width ratio"),
    }

    for attribute, names in aliases.items():
        if attribute in recognized:
            continue

        for alias in sorted(names, key=len, reverse=True):
            pattern = rf"(?<![a-z0-9_]){re.escape(alias)}(?![a-z0-9_])\s*(?:=|:|is|of)?\s*(-?\d+(?:\.\d+)?)"
            match = re.search(pattern, text)
            if not match:
                continue

            value = float(match.group(1))
            recognized[attribute] = f"{match.group(1)} -> {value:.6f}"
            values[attribute] = value
            break

def _resolve_continuous_exact(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    for attribute, phrases in CONTINUOUS_PHRASES.items():
        result = _find_longest_phrase(text, phrases)
        if not result:
            continue

        phrase, level = result
        fraction = CONTINUOUS_LEVELS[level]
        info = TARGET_RANGES[attribute]
        low = float(info["low"])
        high = float(info["high"])
        value = low + fraction * (high - low)

        values[attribute] = value
        recognized[attribute] = f"{phrase} -> {value:.6f}"


def _resolve_explicit_common_morphology(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    """Resolve common, high-value descriptors without conflating nose width and height."""
    # Big/small nose normally describes width/prominence, not nose length.
    nose_patterns = [
        (r"\b(big|large|bigger|larger|wide|wider|broad|broader)\s+(?:nose)\b", "nose_width_ratio", 0.82),
        (r"\b(small|smaller|narrow|narrower|thin|thinner)\s+(?:nose)\b", "nose_width_ratio", 0.18),
        (r"\b(long|longer|high|higher)\s+(?:nose)\b", "nose_height_ratio", 0.82),
        (r"\b(short|shorter|low|lower)\s+(?:nose)\b", "nose_height_ratio", 0.18),
    ]
    for pattern, attribute, fraction in nose_patterns:
        match = re.search(pattern, text)
        if match and attribute not in recognized:
            info = TARGET_RANGES[attribute]
            low, high = float(info["low"]), float(info["high"])
            values[attribute] = low + fraction * (high - low)
            recognized[attribute] = f"{match.group(0)} -> {values[attribute]:.6f}"


def _resolve_continuous_generic(text: str, values: Dict[str, object], recognized: Dict[str, str]):
    # Conservative fallback patterns. These only run if an exact phrase did
    # not already resolve the attribute.
    attribute_terms = {
        "jaw_width_ratio": ("jaw", "jawline"),
        "cheek_width_ratio": ("cheek", "cheeks"),
        "eye_distance_ratio": ("eye distance", "eyes"),
        "eye_width_ratio": ("eye width", "eyes"),
        "mouth_width_ratio": ("mouth width", "mouth"),
        "lip_fullness_ratio": ("lip fullness", "lips", "lip"),
        "nose_width_ratio": ("nose width", "nose"),
        "nose_height_ratio": ("nose height", "nose"),
        "chin_width_ratio": ("chin width", "chin"),
    }

    # Only apply a generic mapping where the phrase is reasonably explicit.
    # We intentionally do not infer all morphology from vague words such as
    # "beautiful" or "attractive".
    for attribute, terms in attribute_terms.items():
        if attribute in recognized:
            continue

        matching_term = next((term for term in terms if term in text), None)
        if matching_term is None:
            continue

        # Search for a level word within a local window around the term.
        positions = [m.start() for m in re.finditer(re.escape(matching_term), text)]
        if not positions:
            continue

        for pos in positions:
            window = text[max(0, pos - 30): min(len(text), pos + len(matching_term) + 30)]

            level_match = None
            for phrase in sorted(LEVEL_WORDS.keys(), key=len, reverse=True):
                if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", window):
                    level_match = LEVEL_WORDS[phrase]
                    break

            if level_match is None:
                continue

            fraction = CONTINUOUS_LEVELS[level_match]
            info = TARGET_RANGES[attribute]
            low = float(info["low"])
            high = float(info["high"])
            value = low + fraction * (high - low)

            values[attribute] = value
            recognized[attribute] = f"{matching_term} ({level_match}) -> {value:.6f}"
            break



HAIR_PHRASES = {
    "length": {
        "bald": "bald",
        "shaved head": "bald",
        "shaved": "bald",
        "very short hair": "very_short",
        "buzz cut": "very_short",
        "buzzcut": "very_short",
        "crew cut": "short",
        "short hair": "short",
        "medium length hair": "medium",
        "medium-length hair": "medium",
        "shoulder length hair": "long",
        "shoulder-length hair": "long",
        "long hair": "long",
    },
    "hairstyle": {
        "buzz cut": "buzz_cut",
        "buzzcut": "buzz_cut",
        "crew cut": "crew_cut",
        "side part": "side_part",
        "side-parted": "side_part",
        "fringe": "fringe",
        "bangs": "fringe",
        "bob cut": "bob",
        "bob hairstyle": "bob",
        "ponytail": "ponytail",
        "slicked back": "slicked_back",
        "slicked-back": "slicked_back",
        "layered hair": "layered",
        "undercut": "undercut",
        "curly hairstyle": "curly_style",
    },
    "texture": {
        "straight hair": "straight",
        "straight-haired": "straight",
        "wavy hair": "wavy",
        "wavy-haired": "wavy",
        "curly hair": "curly",
        "curly-haired": "curly",
        "coily hair": "coily",
        "coily-haired": "coily",
        "afro-textured hair": "coily",
    },
}


def _resolve_hair_attributes(text: str) -> HairAttributeSet:
    """Parse hair descriptors separately from the trained face-attribute schema."""
    values = {"length": None, "hairstyle": None, "texture": None}
    for field_name, phrases in HAIR_PHRASES.items():
        for phrase in sorted(phrases, key=len, reverse=True):
            if re.search(rf"(?<![a-z0-9]){re.escape(phrase)}(?![a-z0-9])", text):
                values[field_name] = phrases[phrase]
                break

    # Support compositional descriptions such as "short side-parted wavy hair",
    # where a length word and "hair" are separated by style/texture words.
    if values["length"] is None:
        for word, canonical in (
            ("very short", "very_short"), ("short", "short"),
            ("medium", "medium"), ("long", "long"),
        ):
            if re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text):
                word_match = re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text)
                hair_matches = list(re.finditer(r"(?<![a-z0-9])hair(?![a-z0-9])", text))
                if word_match and any(abs(h.start() - word_match.start()) <= 45 for h in hair_matches):
                    values["length"] = canonical
                    break
    return HairAttributeSet(**values)


def resolve_text(text: str) -> ResolutionResult:
    if not isinstance(text, str):
        raise TypeError("Text prompt must be a string.")

    text = _normalized_text(text)

    if not text:
        raise ValueError("Text prompt cannot be empty.")

    values = _defaults()
    recognized: Dict[str, str] = {}

    _resolve_categorical(text, values, recognized)
    _resolve_age_numbers(text, values, recognized)
    _resolve_continuous_numeric(text, values, recognized)
    _resolve_continuous_exact(text, values, recognized)
    _resolve_explicit_common_morphology(text, values, recognized)

    defaults_used = [
        name
        for name in list(CONTINUOUS_ATTRIBUTES) + list(CATEGORICAL_ATTRIBUTES)
        if name not in recognized
    ]

    attributes = validate_attributes(AttributeSet.from_dict(values))

    return ResolutionResult(
        attributes=attributes,
        recognized=recognized,
        defaults_used=defaults_used,
        unrecognized=[],
        hair_attributes=_resolve_hair_attributes(text),
    )
