"""
Ask a question against an already-ingested document.

Usage:
    python scripts/run_query.py --query "What temperature range is allowed for mode A?"

NOTE: this boilerplate re-ingests nothing — wire it up to load a persisted
graph/index from scripts/ingest.py once you've added persistence (see TODO
there). For now this is a template showing how the pieces plug together.
"""
from __future__ import annotations

import argparse

from dotenv import load_dotenv

from src.generation.generator import Generator
from src.retrieval.pipeline import RetrievalPipeline

load_dotenv()


def run_query(query: str, graph, identifier_index, summary_index) -> None:
    pipeline = RetrievalPipeline(
        graph=graph, identifier_index=identifier_index, summary_index=summary_index
    )
    result = pipeline.retrieve(query)
    print(f"Retrieved {len(result.elements)} evidence elements "
          f"(intent={result.query_analysis.intent.value})")

    generator = Generator()
    grounded = generator.generate(query, result.elements)

    print("\n--- ANSWER ---")
    print(grounded.answer)
    print("\n--- CLAIMS + EVIDENCE ---")
    for claim in grounded.claims:
        print(f"- {claim['claim']}  <- {claim['evidence_ids']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    args = parser.parse_args()
    print("This script needs a persisted graph/index to run against.")
    print("See scripts/ingest.py TODO for persistence, then wire this up.")
    # run_query(args.query, graph, identifier_index, summary_index)
