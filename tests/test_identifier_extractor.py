"""
Identifier extraction/canonicalization is the highest-leverage component to
test (per TechDocRAG's robustness finding: identifier corruption > relation
loss in terms of damage to end-to-end performance). Expand this file with
real examples from your target document family before trusting the pipeline.
"""
from src.ingestion.identifier_extractor import canonicalize, extract_identifiers


def test_extracts_clause_numbers():
    ids = extract_identifiers("See Section 4.2.1 for the operating range.")
    assert "4.2.1" in ids


def test_canonicalizes_section_aliases():
    assert canonicalize("Section 4.2") == "4.2"
    assert canonicalize("Sec. 4.2") == "4.2"
    assert canonicalize("§4.2") == "4.2"


def test_extracts_version_tags():
    ids = extract_identifiers("Updated in v2.3 of the specification.")
    assert any("2.3" in i for i in ids)


def test_empty_text_returns_empty_set():
    assert extract_identifiers("") == set()
    assert extract_identifiers(None) == set()
