"""
Identifier index I_id: sparse lexical evidence — clause numbers, section
paths, parameter names, command tokens, figure/table labels. This is the
Level-1 "identifier-aware recall" stage (Eq. 9 in TechDocRAG): score =
lambda1*BM25 + lambda2*IdMatch + lambda3*MetaMatch.
"""
from __future__ import annotations

from dataclasses import dataclass

from rank_bm25 import BM25Okapi

from src.graph.schema import Element


@dataclass
class ScoredElement:
    element: Element
    score: float


class IdentifierIndex:
    def __init__(self, lambda_bm25: float = 0.5, lambda_id_match: float = 0.35, lambda_meta: float = 0.15):
        self.lambda_bm25 = lambda_bm25
        self.lambda_id_match = lambda_id_match
        self.lambda_meta = lambda_meta
        self._elements: list[Element] = []
        self._bm25: BM25Okapi | None = None
        self._identifier_to_element_ids: dict[str, list[str]] = {}

    def build(self, elements: list[Element]) -> None:
        self._elements = elements
        tokenized = [self._tokenize(e) for e in elements]
        self._bm25 = BM25Okapi(tokenized)

        self._identifier_to_element_ids = {}
        for element in elements:
            for identifier in element.identifiers:
                self._identifier_to_element_ids.setdefault(identifier, []).append(element.id)

    def search(self, query: str, query_identifiers: set[str], top_k: int = 10) -> list[ScoredElement]:
        if self._bm25 is None:
            raise RuntimeError("Call build() before search()")

        bm25_scores = self._bm25.get_scores(query.lower().split())
        scored: list[ScoredElement] = []

        for element, bm25_score in zip(self._elements, bm25_scores):
            id_match = 1.0 if element.identifiers & query_identifiers else 0.0
            meta_match = self._meta_match_score(query, element)
            total = (
                self.lambda_bm25 * bm25_score
                + self.lambda_id_match * id_match
                + self.lambda_meta * meta_match
            )
            scored.append(ScoredElement(element=element, score=total))

        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]

    def lookup_by_identifier(self, identifier: str) -> list[str]:
        """Exact reverse lookup, used by CrossReferenceResolver."""
        return self._identifier_to_element_ids.get(identifier, [])

    def _tokenize(self, element: Element) -> list[str]:
        text = element.raw if isinstance(element.raw, str) else element.summary
        return (text or "").lower().split()

    def _meta_match_score(self, query: str, element: Element) -> float:
        # TODO: real implementation should check doc_type / version / section
        # hints extracted from the query against element.metadata.
        return 0.0
