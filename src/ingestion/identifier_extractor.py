"""
Identifier extraction & canonicalization.

Per TechDocRAG's robustness study, this is the single most fragile and most
important stage: identifier corruption above ~10% causes sharp end-to-end
collapse, while relation (edge) loss degrades gracefully. Invest disproportionate
testing here — golden-file regression tests on real parsed identifiers,
not just unit tests on synthetic strings.

Handles: clause/section numbers, parameter names, revision/version tags,
command tokens, error codes, units.
"""
from __future__ import annotations

import re

# TODO: expand these patterns to match your target document family
# (e.g. semiconductor datasheets vs. software API references vs. mechanical
# specs will each need their own identifier grammar).
CLAUSE_PATTERN = re.compile(r"\b\d+(?:\.\d+){0,4}\b")
VERSION_PATTERN = re.compile(r"\b[vV]?\d+\.\d+(?:\.\d+)?\b")
PARAM_PATTERN = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")  # crude: all-caps tokens as param names

# Common alias forms that should canonicalize to the same identifier, e.g.
# "Sec. 4.2" / "Section 4.2" / "§4.2" -> "4.2"
ALIAS_PREFIXES = re.compile(r"^(section|sec\.?|clause|§)\s*", re.IGNORECASE)


def extract_identifiers(text: str) -> set[str]:
    """Extract candidate technical identifiers from a raw text span."""
    if not text:
        return set()

    ids: set[str] = set()
    ids.update(CLAUSE_PATTERN.findall(text))
    ids.update(VERSION_PATTERN.findall(text))
    ids.update(PARAM_PATTERN.findall(text))
    return {canonicalize(i) for i in ids}


def canonicalize(identifier: str) -> str:
    """
    Normalize a raw identifier string to a canonical form so that
    "Section 4.2", "Sec. 4.2", and "§4.2" all map to the same graph node.
    """
    cleaned = ALIAS_PREFIXES.sub("", identifier.strip())
    cleaned = cleaned.lower().lstrip("v")
    return cleaned


def validate_identifier(identifier: str, section_paths_seen: set[str]) -> bool:
    """
    Rule-based sanity check to catch parsing failures before they enter the
    index (e.g. an identifier with a section depth deeper than anything
    else observed in the doc, or a version tag with an impossible format).
    TODO: tighten these rules per-document-family; this is intentionally loose.
    """
    if not identifier:
        return False
    if identifier.count(".") > 4:
        return False
    return True
