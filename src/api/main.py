"""
FastAPI service. Run with: uvicorn src.api.main:app --reload
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.generation.generator import Generator
from src.graph.builder import DocumentGraph
from src.indexing.identifier_index import IdentifierIndex
from src.indexing.summary_index import SummaryIndex
from src.retrieval.pipeline import RetrievalPipeline

app = FastAPI(title="TechDoc-RAG API")

# NOTE: in-memory singletons for boilerplate simplicity. Replace with a
# per-document-corpus registry (e.g. keyed by doc_id / tenant) and a real
# vector DB / graph DB connection pool before deploying.
_state: dict = {"graph": None, "identifier_index": None, "summary_index": None}
_generator = Generator()


class QueryRequest(BaseModel):
    query: str


class QueryResponse(BaseModel):
    answer: str
    claims: list[dict]
    evidence_ids: list[str]


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    if _state["graph"] is None:
        return QueryResponse(
            answer="No document has been ingested yet. Run scripts/ingest.py first.",
            claims=[],
            evidence_ids=[],
        )

    pipeline = RetrievalPipeline(
        graph=_state["graph"],
        identifier_index=_state["identifier_index"],
        summary_index=_state["summary_index"],
    )
    result = pipeline.retrieve(request.query)
    grounded = _generator.generate(request.query, result.elements)

    return QueryResponse(
        answer=grounded.answer,
        claims=grounded.claims,
        evidence_ids=[e.id for e in result.elements],
    )


# TODO: POST /ingest endpoint that accepts a file upload and runs the
# ingestion pipeline (scripts/ingest.py logic), populating _state.
