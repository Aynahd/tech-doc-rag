"""
Table extraction: technical docs frequently put the actual constraint
(e.g. a valid numeric range) inside a table while the clause only refers to
it. Losing table structure is one of the clearest ways flat-chunk RAG fails
text-table reasoning queries (see TechDocRAG Table 7 breakdown).

Two extraction strategies, in increasing cost order:
  1. camelot "lattice" mode — for tables with visible ruling lines
  2. camelot "stream" mode / pdfplumber — for whitespace-delimited tables
Fall back to vision-based extraction (TODO) for schematics containing
embedded tabular data that doesn't parse as a standard PDF table at all.
"""
from __future__ import annotations

from pathlib import Path

from src.graph.schema import Element, ElementMetadata, ElementType


class TableExtractor:
    def __init__(self, doc_id: str):
        self.doc_id = doc_id

    def extract(self, path: str | Path, page_numbers: list[int] | None = None) -> list[Element]:
        elements: list[Element] = []
        elements.extend(self._try_lattice(path, page_numbers))
        if not elements:
            elements.extend(self._try_stream(path, page_numbers))
        return elements

    def _try_lattice(self, path: str | Path, page_numbers: list[int] | None) -> list[Element]:
        import camelot

        pages = ",".join(str(p) for p in page_numbers) if page_numbers else "all"
        tables = camelot.read_pdf(str(path), pages=pages, flavor="lattice")
        return [self._table_to_element(t, page_numbers) for t in tables if t.parsing_report["accuracy"] > 80]

    def _try_stream(self, path: str | Path, page_numbers: list[int] | None) -> list[Element]:
        import camelot

        pages = ",".join(str(p) for p in page_numbers) if page_numbers else "all"
        tables = camelot.read_pdf(str(path), pages=pages, flavor="stream")
        return [self._table_to_element(t, page_numbers) for t in tables]

    def _table_to_element(self, table, page_numbers) -> Element:
        # table.df is a pandas DataFrame; keep it as the raw object so
        # downstream code can do row/header lookups instead of re-parsing text.
        return Element(
            type=ElementType.TABLE,
            raw=table.df.to_dict(orient="split"),  # {"index", "columns", "data"}
            metadata=ElementMetadata(
                page_index=int(table.page) - 1,
                doc_id=self.doc_id,
            ),
        )
