"""
Run the eval harness against a gold-annotated QA set.

Usage:
    python scripts/evaluate.py --qa-set data/processed/gold_qa.json

Expected gold_qa.json shape (build this by hand for ~50 examples first):
[
  {
    "query": "...",
    "gold_element_ids": ["id1", "id2"],
    "gold_edge_ids": [["id1", "id2", "table_ref"]]
  }
]
"""
from __future__ import annotations

import argparse
import json

from src.eval.metrics import (
    GoldQAExample,
    PredictedResult,
    claim_support_rate,
    evidence_connectivity_recall,
    raw_evidence_hit_rate,
    summary_to_raw_trace_accuracy,
)


def load_gold_set(path: str) -> list[GoldQAExample]:
    with open(path) as f:
        raw = json.load(f)
    return [
        GoldQAExample(
            query=item["query"],
            gold_element_ids=set(item["gold_element_ids"]),
            gold_edge_ids={tuple(e) for e in item.get("gold_edge_ids", [])},
        )
        for item in raw
    ]


def run_predictions(golds: list[GoldQAExample]) -> list[PredictedResult]:
    # TODO: replace with real calls into RetrievalPipeline + Generator for
    # each gold.query, collecting retrieved ids and generated claims.
    raise NotImplementedError("Wire this up to your retrieval pipeline once ingestion is live")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-set", required=True)
    args = parser.parse_args()

    golds = load_gold_set(args.qa_set)
    preds = run_predictions(golds)

    print(f"REHR: {raw_evidence_hit_rate(golds, preds):.3f}")
    print(f"SRTA: {summary_to_raw_trace_accuracy(golds, preds):.3f}")
    print(f"ECR:  {evidence_connectivity_recall(golds, preds):.3f}")
    print(f"CSR:  {claim_support_rate(preds):.3f}")
