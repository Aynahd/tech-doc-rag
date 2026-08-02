"""
End-to-end retrieval pipeline — implements Algorithm 1 from TechDocRAG:
  Level 1: identifier-aware recall
  Level 2: intent-aware graph expansion
  Level 3: summary-level reranking
  Level 4: raw evidence bundling
  -> Pack(C_raw, budget) -> handed to generation/
"""
from __future__ import annotations

from dataclasses import dataclass

from src.graph.builder import DocumentGraph
from src.graph.schema import Element
from src.indexing.identifier_index import IdentifierIndex
from src.indexing.summary_index import SummaryIndex
from src.retrieval.intent_policy import get_policy
from src.retrieval.query_analysis import analyze_query


@dataclass
class RetrievalResult:
    elements: list[Element]
    query_analysis: object  # QueryAnalysis, avoiding circular import in the type hint


class RetrievalPipeline:
    def __init__(
        self,
        graph: DocumentGraph,
        identifier_index: IdentifierIndex,
        summary_index: SummaryIndex,
        identifier_recall_top_k: int = 10,
        summary_rerank_top_l: int = 5,
        context_token_budget: int = 2048,
    ):
        self.graph = graph
        self.identifier_index = identifier_index
        self.summary_index = summary_index
        self.identifier_recall_top_k = identifier_recall_top_k
        self.summary_rerank_top_l = summary_rerank_top_l
        self.context_token_budget = context_token_budget

    def retrieve(self, query: str) -> RetrievalResult:
        # --- Query analysis: (k_q, e_q, z_q) = Analyze(q) ---
        analysis = analyze_query(query)
        query_embedding = self.summary_index.embed_query(query)

        # --- Level 1: identifier-aware recall (Eq. 9) ---
        scored = self.identifier_index.search(
            query, analysis.identifiers, top_k=self.identifier_recall_top_k
        )
        candidate_ids = [s.element.id for s in scored]

        # --- Level 2: intent-aware graph expansion (Eq. 10) ---
        policy = get_policy(analysis.intent)
        expanded_ids = set(candidate_ids)
        for element_id in candidate_ids:
            for neighbor in self.graph.traverse(element_id, policy.relations, policy.max_hops):
                expanded_ids.add(neighbor.id)

        # --- Level 3: summary-level reranking (Eq. 11) ---
        reranked = self.summary_index.rerank(
            query_embedding, list(expanded_ids), top_l=self.summary_rerank_top_l
        )

        # --- Level 4: raw evidence bundling (Eq. 12) ---
        bundled: list[Element] = []
        seen_ids: set[str] = set()
        for result in reranked:
            for element in self.graph.bundle(result.element.id):
                if element.id not in seen_ids:
                    seen_ids.add(element.id)
                    bundled.append(element)

        # --- Pack under context budget (Eq. 13) ---
        packed = self._pack(bundled, self.context_token_budget)

        return RetrievalResult(elements=packed, query_analysis=analysis)

    def _pack(self, elements: list[Element], budget: int) -> list[Element]:
        """
        Greedy token-budget packing. TODO: replace naive char/4 token
        estimate with a real tokenizer count, and consider prioritizing by
        rerank score rather than insertion order when trimming.
        """
        packed, running_tokens = [], 0
        for element in elements:
            text = element.raw if isinstance(element.raw, str) else str(element.raw)
            approx_tokens = len(text) // 4
            if running_tokens + approx_tokens > budget:
                break
            packed.append(element)
            running_tokens += approx_tokens
        return packed
