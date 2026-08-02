"""
Summary index I_sum: compact semantic summaries for elements + local
neighborhood context (Eq. 5: s_v = Summarize(r_v, N(v))). Used for Level-3
reranking after identifier recall + graph expansion (Eq. 11).

Backed by a vector DB — Qdrant used here by default; swap the client for
Weaviate/Chroma/pgvector as needed, the interface stays the same.
"""
from __future__ import annotations

from dataclasses import dataclass

from sentence_transformers import SentenceTransformer

from src.graph.schema import Element


@dataclass
class RerankResult:
    element: Element
    score: float


class SummaryIndex:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", collection_name: str = "techdoc_summaries"):
        self.model = SentenceTransformer(model_name)
        self.collection_name = collection_name
        self._elements: dict[str, Element] = {}
        # TODO: replace this in-memory store with a real qdrant_client.QdrantClient
        # collection (create_collection + upsert) once you move past prototyping.
        self._vectors: dict[str, list[float]] = {}

    def summarize(self, element: Element, neighborhood_context: str = "") -> str:
        """
        Generate a compact semantic summary for one element, optionally
        conditioned on its local graph neighborhood (N(v) in the paper).
        TODO: call an LLM (e.g. Claude Haiku) here for real summaries; a
        naive truncation is used as a placeholder so the pipeline runs end-to-end.
        """
        text = element.raw if isinstance(element.raw, str) else str(element.raw)
        base_summary = text[:300]
        if neighborhood_context:
            base_summary += f" [context: {neighborhood_context[:100]}]"
        return base_summary

    def add(self, element: Element) -> None:
        if not element.summary:
            element.summary = self.summarize(element)
        vector = self.model.encode(element.summary).tolist()
        self._elements[element.id] = element
        self._vectors[element.id] = vector

    def rerank(self, query_embedding: list[float], candidate_ids: list[str], top_l: int = 5,
               alpha: float = 0.7, beta: float = 0.2, gamma: float = 0.1) -> list[RerankResult]:
        """
        Score = alpha*cos_sim(query, element) + beta*RelScore + gamma*TypePrior
        (Eq. 11). RelScore/TypePrior are stubbed — wire them to the graph
        expansion path and intent policy once those are in place.
        """
        import numpy as np

        q = np.array(query_embedding)
        results = []
        for element_id in candidate_ids:
            if element_id not in self._vectors:
                continue
            v = np.array(self._vectors[element_id])
            cos_sim = float(np.dot(q, v) / (np.linalg.norm(q) * np.linalg.norm(v) + 1e-9))
            rel_score = 0.0   # TODO: fraction of candidate's neighbors also in candidate_ids
            type_prior = 0.0  # TODO: from configs/retrieval.yaml intent -> type priors
            score = alpha * cos_sim + beta * rel_score + gamma * type_prior
            results.append(RerankResult(element=self._elements[element_id], score=score))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_l]

    def embed_query(self, query: str) -> list[float]:
        return self.model.encode(query).tolist()
