"""Lightweight text-level smoke tests; does not load GPU models."""
from src.attributes.schema import AttributeSet, DEFAULT_CATEGORICAL, TARGET_RANGES
from src.text.correction_resolver import resolve_correction


def make_default_attributes():
    values = {name: spec["median"] for name, spec in TARGET_RANGES.items()}
    values.update(DEFAULT_CATEGORICAL)
    return AttributeSet.from_dict(values)


def test_masculine_correction_is_routed_to_gender_editor():
    result = resolve_correction(make_default_attributes(), "make it more masculine")
    assert result.gender_presentation == "masculine"
    assert "gender_presentation" in result.changed
    assert not result.unsupported


def test_feminine_correction_is_routed_to_gender_editor():
    result = resolve_correction(make_default_attributes(), "make it more feminine")
    assert result.gender_presentation == "feminine"
    assert "gender_presentation" in result.changed
    assert not result.unsupported


def test_existing_geometry_correction_still_works():
    result = resolve_correction(make_default_attributes(), "make the jaw narrower")
    assert result.gender_presentation is None
    assert "jaw_width_ratio" in result.changed


def test_ambiguous_gender_request_is_not_guessed():
    result = resolve_correction(make_default_attributes(), "make it masculine and feminine")
    assert result.gender_presentation is None
    assert result.unsupported
