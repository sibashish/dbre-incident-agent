from dbre.applicability import Situation, applies_to_situation, version_in_range

MYSQL_80 = Situation("mysql", "8.0.36")


def test_version_range_bounds_match_by_prefix():
    assert version_in_range("8.0.36", "8.0", "8.0")
    assert version_in_range("16.2", "16", None)
    assert not version_in_range("5.7.44", "8.0", None)
    assert not version_in_range("8.0.36", None, "8.0.22")
    assert version_in_range("8.0.10", "8.0.5", "8.0.22")


def test_unknown_when_nothing_to_compare():
    assert applies_to_situation({}, MYSQL_80) == "unknown"
    assert applies_to_situation({"applies_to": {"min": "8.0"}}, Situation("mysql", None)) == "unknown"


def test_engine_mismatch_is_no_and_version_decides_the_rest():
    assert applies_to_situation({"engines": ["postgres"]}, MYSQL_80) == "no"
    assert applies_to_situation({"engines": ["mysql"], "applies_to": {"max": "8.0.22"}}, MYSQL_80) == "no"
    assert applies_to_situation({"engines": ["mysql"], "applies_to": {"min": "8.0"}}, MYSQL_80) == "yes"
