"""
Query analysis: (k_q, e_q, z_q) = Analyze(q) — Eq. 8.
Decomposes a query into extracted identifiers, a semantic embedding, and a
predicted intent, which determines the graph expansion policy Omega(z_q).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.ingestion.identifier_extractor import extract_identifiers


class QueryIntent(str, Enum):
    DEFINITION = "definition_requirement"
    PROCEDURE = "procedure_troubleshooting"
    TEXT_TABLE = "text_table_reasoning"
    TEXT_FIGURE = "text_figure_grounding"
    CROSS_REFERENCE = "cross_reference_resolution"
    VERSION_SENSITIVE = "version_sensitive"
    UNKNOWN = "unknown"


# Cheap keyword-based intent classifier. Swap for a small trained classifier
# or an LLM call once you have labeled query logs — this is a starting heuristic.
INTENT_KEYWORDS = {
    QueryIntent.PROCEDURE: ["how do i", "how to", "steps", "recalibrate", "troubleshoot", "fix"],
    QueryIntent.TEXT_TABLE: ["range", "allowed", "value", "limit", "minimum", "maximum"],
    QueryIntent.TEXT_FIGURE: ["figure", "diagram", "schematic", "shown in", "layout"],
    QueryIntent.CROSS_REFERENCE: ["section", "clause", "table", "refer", "see "],
    QueryIntent.VERSION_SENSITIVE: ["revision", "version", "changed", "updated in"],
    QueryIntent.DEFINITION: ["what is", "what does", "mean", "definition"],
}


@dataclass
class QueryAnalysis:
    raw_query: str
    identifiers: set[str]
    intent: QueryIntent


def analyze_query(query: str) -> QueryAnalysis:
    identifiers = extract_identifiers(query)
    intent = _classify_intent(query)
    return QueryAnalysis(raw_query=query, identifiers=identifiers, intent=intent)


def _classify_intent(query: str) -> QueryIntent:
    lowered = query.lower()
    for intent, keywords in INTENT_KEYWORDS.items():
        if any(kw in lowered for kw in keywords):
            return intent
    return QueryIntent.UNKNOWN
