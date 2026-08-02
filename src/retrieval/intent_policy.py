"""
Intent-specific relation expansion policy Omega(z_q) — mirrors Table 1 of
TechDocRAG. Each intent determines which edge types to traverse and how far,
before summary-level reranking.
"""
from __future__ import annotations

from dataclasses import dataclass

from src.graph.schema import RelationType
from src.retrieval.query_analysis import QueryIntent


@dataclass
class ExpansionPolicy:
    relations: list[RelationType]
    max_hops: int


POLICY_TABLE: dict[QueryIntent, ExpansionPolicy] = {
    QueryIntent.DEFINITION: ExpansionPolicy(
        relations=[RelationType.CONTAINS, RelationType.SAME_IDENTIFIER, RelationType.CLAUSE_REF],
        max_hops=2,
    ),
    QueryIntent.PROCEDURE: ExpansionPolicy(
        relations=[RelationType.STEP_NEXT, RelationType.CONTAINS, RelationType.SAME_SECTION],
        max_hops=2,
    ),
    QueryIntent.TEXT_TABLE: ExpansionPolicy(
        relations=[RelationType.TABLE_REF, RelationType.CAPTION_OF, RelationType.SAME_IDENTIFIER],
        max_hops=2,
    ),
    QueryIntent.TEXT_FIGURE: ExpansionPolicy(
        relations=[RelationType.FIGURE_REF, RelationType.CAPTION_OF, RelationType.SAME_SECTION],
        max_hops=2,
    ),
    QueryIntent.CROSS_REFERENCE: ExpansionPolicy(
        relations=[RelationType.CLAUSE_REF, RelationType.TABLE_REF, RelationType.FIGURE_REF],
        max_hops=2,
    ),
    QueryIntent.VERSION_SENSITIVE: ExpansionPolicy(
        relations=[RelationType.VERSION_OF, RelationType.SUPERSEDES, RelationType.SAME_IDENTIFIER],
        max_hops=1,
    ),
    QueryIntent.UNKNOWN: ExpansionPolicy(
        relations=[RelationType.CONTAINS, RelationType.SAME_SECTION],
        max_hops=1,
    ),
}


def get_policy(intent: QueryIntent) -> ExpansionPolicy:
    return POLICY_TABLE.get(intent, POLICY_TABLE[QueryIntent.UNKNOWN])
