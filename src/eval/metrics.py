"""
Relation-aware grounding metrics from TechDocRAG (Eqs. 16-21). Build a small
gold-annotated QA set (even ~50 examples) with annotated gold evidence
node/edge sets before wiring this up — the metrics are meaningless without
ground truth to compare against.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GoldQAExample:
    query: str
    gold_element_ids: set[str]     # V_q*
    gold_edge_ids: set[tuple]      # E_q* as (source, target, relation) tuples
    gold_procedure_order: list[str] | None = None  # for POA
    gold_version: str | None = None                # for VCS


@dataclass
class PredictedResult:
    query: str
    retrieved_summary_ids: set[str]   # S_hat_q
    retrieved_raw_ids: set[str]       # V_hat_q
    retrieved_edge_ids: set[tuple]    # E_hat_q
    claims: list[dict]                # [{"claim": str, "evidence_ids": [...]}]


def raw_evidence_hit_rate(golds: list[GoldQAExample], preds: list[PredictedResult]) -> float:
    """REHR@K (Eq. 16): fraction of queries where retrieved raw nodes intersect gold nodes."""
    hits = 0
    for gold, pred in zip(golds, preds):
        if gold.gold_element_ids & pred.retrieved_raw_ids:
            hits += 1
    return hits / len(golds) if golds else 0.0


def summary_to_raw_trace_accuracy(golds: list[GoldQAExample], preds: list[PredictedResult]) -> float:
    """
    SRTA (Eq. 17): of the summary-level nodes retrieved, what fraction
    correctly trace to a gold raw-evidence node. TODO: implement the actual
    Align(s) function mapping a summary node to its raw evidence node(s) —
    here we assume summary_id == raw_id (true if you don't split summary and
    raw storage by different IDs).
    """
    total_summary_nodes, correctly_traced = 0, 0
    for gold, pred in zip(golds, preds):
        for summary_id in pred.retrieved_summary_ids:
            total_summary_nodes += 1
            if summary_id in gold.gold_element_ids:  # placeholder for Align(s)
                correctly_traced += 1
    return correctly_traced / total_summary_nodes if total_summary_nodes else 0.0


def evidence_connectivity_recall(golds: list[GoldQAExample], preds: list[PredictedResult]) -> float:
    """ECR (Eq. 18): recall over gold relation edges."""
    scores = []
    for gold, pred in zip(golds, preds):
        if not gold.gold_edge_ids:
            continue
        overlap = len(pred.retrieved_edge_ids & gold.gold_edge_ids)
        scores.append(overlap / len(gold.gold_edge_ids))
    return sum(scores) / len(scores) if scores else 0.0


def claim_support_rate(preds: list[PredictedResult]) -> float:
    """CSR (Eq. 21): fraction of generated claims backed by at least one evidence id."""
    total_claims, supported = 0, 0
    for pred in preds:
        for claim in pred.claims:
            total_claims += 1
            if claim.get("evidence_ids"):
                supported += 1
    return supported / total_claims if total_claims else 0.0
