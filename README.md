# TechDoc-RAG

Relation-preserving Retrieval-Augmented Generation for technical documentation
(specs, manuals, engineering docs, standards) — robust to font changes,
tables, schematics/figures, and cross-references.

Architecture follows the element-graph approach described in
*TechDocRAG: Relation-Preserving RAG for Technical Documents* (Lee & Choi, AI 2026):
instead of flattening a document into independent text chunks, each document
is parsed into **typed elements** (clause, paragraph, table, figure, caption,
procedure step) connected by **structural edges** (contains, precedes,
step_next) and **referential edges** (clause_ref, table_ref, figure_ref,
caption_of). Retrieval proceeds identifier-recall -> graph expansion ->
summary rerank -> raw evidence bundling -> grounded generation with
claim-level provenance.

## Pipeline stages

```
PDF/DOCX ─▶ ingestion (layout parse, OCR fallback, table/figure extract)
         ─▶ identifier extraction & canonicalization
         ─▶ element graph construction (structural + referential edges)
         ─▶ indexing (identifier index, summary/embedding index, raw store)
         ─▶ query time: intent analysis ─▶ identifier recall ─▶ graph expand
            ─▶ summary rerank ─▶ raw evidence bundling ─▶ context packing
         ─▶ generation with claim-level provenance
```

## Repo structure

```
src/
  ingestion/     PDF/DOCX parsing, OCR fallback, table + figure extraction
  graph/         Element & edge schema, graph builder, cross-ref resolver
  indexing/      Identifier index (BM25), embedding index (vector DB), raw store
  retrieval/     Query analysis, hybrid recall, graph expansion, reranking, bundling
  generation/    Context packing, prompting, provenance tracking
  api/           FastAPI service
  eval/          Metrics: REHR, SRTA, ECR, CSR + harness
scripts/         CLI entry points (ingest, query, evaluate)
tests/           Unit tests
docker/          Containerization
configs/         YAML configs (models, thresholds, relation policies)
data/            raw/ (source docs) and processed/ (parsed artifacts) - gitignored
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # add your API keys / vector DB config

# 1. Ingest a document into the element graph + indices
python scripts/ingest.py --input data/raw/example_manual.pdf

# 2. Ask a question
python scripts/run_query.py --query "What temperature range is allowed for mode A?"

# 3. Run evaluation harness against your gold QA set
python scripts/evaluate.py --qa-set data/processed/gold_qa.json
```

## Status

This is boilerplate/scaffolding: interfaces and data structures are defined,
core methods raise `NotImplementedError` or use minimal working stubs where
noted. See inline TODOs. Build order suggestion:

1. `ingestion/pdf_parser.py` — get real elements + bounding boxes out of a PDF
2. `graph/schema.py` + `graph/builder.py` — build a real graph on a sample doc
3. `indexing/identifier_index.py` — BM25 + identifier matching
4. `retrieval/pipeline.py` — wire the 3-stage retrieval together
5. `eval/metrics.py` — hand-annotate ~50 QA pairs and start measuring REHR/ECR
6. `generation/generator.py` + `api/main.py` — grounded answers behind an API

## Design references

- TechDocRAG (this repo's architecture): https://www.mdpi.com/2673-2688/7/5/161
- VisRAG (visual layout retrieval): arXiv:2410.10594
- OCR Hinders RAG (parsing quality -> retrieval quality): arXiv:2412.02592
- RAPTOR (recursive summary trees): arXiv:2401... (see paper refs)
