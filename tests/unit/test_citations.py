from atlas.core.citations import validate_source_citations


def test_citation_reference_validation_is_deterministic():
    result = validate_source_citations("Fact [S1], another [S2], invalid [S4]", 2)
    assert result["valid_source_numbers"] == [1, 2]
    assert result["invalid_source_numbers"] == [4]
    assert result["has_invalid_citations"] is True
    assert result["semantic_support_verified"] is False


def test_citations_without_sources_are_invalid():
    result = validate_source_citations("Unsupported [S1]", 0)
    assert result["invalid_source_numbers"] == [1]
