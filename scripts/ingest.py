"""
Ingest a single document into the element graph + indices.

Usage:
    python scripts/ingest.py --input data/raw/example_manual.pdf
"""
from __future__ import annotations

import argparse
import uuid
from pathlib import Path

from dotenv import load_dotenv

from src.graph.builder import CrossReferenceResolver, DocumentGraph
from src.indexing.identifier_index import IdentifierIndex
from src.indexing.summary_index import SummaryIndex
from src.ingestion.figure_extractor import FigureExtractor
from src.ingestion.identifier_extractor import extract_identifiers
from src.ingestion.pdf_parser import PDFParser
from src.ingestion.table_extractor import TableExtractor

load_dotenv()


def ingest(input_path: str) -> DocumentGraph:
    doc_id = str(uuid.uuid4())
    path = Path(input_path)

    print(f"[1/6] Parsing text elements from {path.name} (doc_id={doc_id})")
    text_elements = PDFParser(doc_id=doc_id).parse(path)

    print("[2/6] Extracting tables")
    table_elements = TableExtractor(doc_id=doc_id).extract(path)

    print("[3/6] Extracting figures + captions")
    figure_elements = FigureExtractor(doc_id=doc_id).extract(path)

    all_elements = text_elements + table_elements + figure_elements
    print(f"[4/6] Extracting identifiers across {len(all_elements)} elements")
    for element in all_elements:
        if isinstance(element.raw, str):
            element.identifiers = extract_identifiers(element.raw)

    print("[5/6] Building element graph + resolving cross-references")
    graph = DocumentGraph(doc_id=doc_id)
    for element in all_elements:
        graph.add_element(element)
    # TODO: add structural edges here (contains/precedes/step_next) based on
    # reading order + section hierarchy, before cross-reference resolution.

    identifier_lookup = {
        identifier: element.id for element in all_elements for identifier in element.identifiers
    }
    resolver = CrossReferenceResolver(identifier_lookup)
    for element in all_elements:
        for edge in resolver.resolve(element):
            graph.add_edge(edge)

    print("[6/6] Building identifier + summary indices")
    identifier_index = IdentifierIndex()
    identifier_index.build(all_elements)

    summary_index = SummaryIndex()
    for element in all_elements:
        summary_index.add(element)

    print(f"Done. {len(all_elements)} elements indexed for doc_id={doc_id}.")
    # TODO: persist graph/indices to disk or a shared store instead of
    # returning in-memory objects, so scripts/run_query.py can load them
    # without re-ingesting.
    return graph


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to a PDF to ingest")
    args = parser.parse_args()
    ingest(args.input)
