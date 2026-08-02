"""
Layout-aware PDF -> Element extraction.

Design principle (from TechDocRAG robustness analysis): don't rely on raw
text-stream order, since font/column changes scramble it. Use bounding boxes
to reconstruct reading order, and fall back to OCR only on low-confidence
pages to keep parsing cost-aware (cascaded parsing strategy).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import fitz  # pymupdf

from src.graph.schema import BoundingBox, Element, ElementMetadata, ElementType


@dataclass
class ParsedPage:
    page_index: int
    blocks: list[dict]      # raw block dicts from PyMuPDF, sorted into reading order
    ocr_confidence: float | None = None


class PDFParser:
    def __init__(self, doc_id: str, ocr_confidence_threshold: float = 0.75):
        self.doc_id = doc_id
        self.ocr_confidence_threshold = ocr_confidence_threshold

    def parse(self, path: str | Path) -> list[Element]:
        doc = fitz.open(str(path))
        elements: list[Element] = []

        for page_index, page in enumerate(doc):
            blocks = self._extract_blocks_in_reading_order(page)
            confidence = self._native_text_confidence(page)

            if confidence < self.ocr_confidence_threshold:
                # TODO: route to OCR fallback (pytesseract) for this page only —
                # cost-aware parsing per TechDocRAG discussion sec 7.3.
                blocks = self._ocr_fallback(page)

            for block in blocks:
                elements.append(self._block_to_element(block, page_index, confidence))

        return elements

    def _extract_blocks_in_reading_order(self, page: "fitz.Page") -> list[dict]:
        """
        Pull text blocks with bounding boxes and sort top-to-bottom,
        left-to-right per column — robust to font/size changes since we key
        off geometry, not stream order.
        """
        raw_blocks = page.get_text("dict")["blocks"]
        text_blocks = [b for b in raw_blocks if b.get("type") == 0]
        # Simple reading-order heuristic: sort by (column via x0 bucket, y0).
        # TODO: replace with a real column-detection algorithm (e.g. XY-cut)
        # for multi-column technical docs / datasheets.
        text_blocks.sort(key=lambda b: (round(b["bbox"][0] / 50), b["bbox"][1]))
        return text_blocks

    def _native_text_confidence(self, page: "fitz.Page") -> float:
        """
        Heuristic proxy for "did native text extraction work" — e.g. ratio of
        extractable characters to page area, or presence of a text layer at
        all. Returns 1.0 for a normal born-digital page.
        TODO: replace with a real signal (e.g. character density anomalies).
        """
        text = page.get_text()
        return 1.0 if len(text.strip()) > 20 else 0.0

    def _ocr_fallback(self, page: "fitz.Page") -> list[dict]:
        # TODO: render page to image (page.get_pixmap), run pytesseract,
        # convert word boxes back into block dicts of the same shape as
        # _extract_blocks_in_reading_order returns, tagging ocr_confidence.
        raise NotImplementedError("Wire up pytesseract OCR fallback here")

    def _block_to_element(self, block: dict, page_index: int, confidence: float) -> Element:
        text = "".join(
            span["text"] for line in block.get("lines", []) for span in line.get("spans", [])
        ).strip()
        bbox = BoundingBox(page=page_index, x0=block["bbox"][0], y0=block["bbox"][1],
                            x1=block["bbox"][2], y1=block["bbox"][3])

        return Element(
            type=ElementType.PARAGRAPH,  # TODO: classify into CLAUSE/PROCEDURE_STEP/etc.
            raw=text,
            metadata=ElementMetadata(
                page_index=page_index,
                bbox=bbox,
                doc_id=self.doc_id,
                ocr_confidence=confidence,
            ),
        )
