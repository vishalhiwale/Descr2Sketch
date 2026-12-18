from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.attributes.schema import AttributeSet
from src.text.resolver import ResolutionResult, resolve_text


@dataclass
class TextParseResult:
    prompt: str
    attributes: AttributeSet
    recognized: Dict[str, str]
    defaults_used: List[str]
    hair_attributes: dict


class TextAttributeParser:
    """Production text-to-attribute parser for the FinalV schema."""

    def parse(self, prompt: str) -> TextParseResult:
        result: ResolutionResult = resolve_text(prompt)

        return TextParseResult(
            prompt=prompt,
            attributes=result.attributes,
            recognized=result.recognized,
            defaults_used=result.defaults_used,
            hair_attributes=result.hair_attributes.to_dict(),
        )
