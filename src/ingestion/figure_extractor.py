"""
Figure/schematic extraction + caption pairing.

Schematics (block diagrams, wiring diagrams, flowcharts) are stored as raw
image crops — we deliberately do NOT try to fully parse schematic contents
into text at ingestion time (unreliable). Instead we:
  1. extract the image region as a raw evidence object
  2. pair it with its caption via proximity heuristics
  3. optionally attach a VLM-generated textual description for semantic
     search (kept separate from the raw object per the paper's three-view
     design: identifiers / summary / raw).
"""
from __future__ import annotations

from pathlib import Path

import fitz

from src.graph.schema import BoundingBox, Element, ElementMetadata, ElementType


class FigureExtractor:
    def __init__(self, doc_id: str, caption_proximity_px: float = 40.0):
        self.doc_id = doc_id
        self.caption_proximity_px = caption_proximity_px

    def extract(self, path: str | Path) -> list[Element]:
        doc = fitz.open(str(path))
        elements: list[Element] = []

        for page_index, page in enumerate(doc):
            images = page.get_images(full=True)
            text_blocks = page.get_text("dict")["blocks"]

            for img in images:
                xref = img[0]
                bbox_rects = page.get_image_rects(xref)
                if not bbox_rects:
                    continue
                rect = bbox_rects[0]
                bbox = BoundingBox(page=page_index, x0=rect.x0, y0=rect.y0, x1=rect.x1, y1=rect.y1)

                figure_element = Element(
                    type=ElementType.FIGURE,
                    raw={"xref": xref, "page": page_index},  # store ref; extract bytes on demand
                    metadata=ElementMetadata(page_index=page_index, bbox=bbox, doc_id=self.doc_id),
                )
                elements.append(figure_element)

                caption_text = self._find_nearby_caption(text_blocks, rect)
                if caption_text:
                    caption_element = Element(
                        type=ElementType.CAPTION,
                        raw=caption_text,
                        metadata=ElementMetadata(page_index=page_index, doc_id=self.doc_id),
                    )
                    elements.append(caption_element)
                    # TODO: emit a CAPTION_OF edge (figure_element.id -> caption_element.id)
                    # once this runs inside the graph-building pass (needs edge list return).

        return elements

    def _find_nearby_caption(self, text_blocks: list[dict], image_rect) -> str | None:
        """Heuristic: caption = nearest text block below the image, within threshold."""
        best_block, best_distance = None, float("inf")
        for block in text_blocks:
            if block.get("type") != 0:
                continue
            bx0, by0, bx1, by1 = block["bbox"]
            if by0 < image_rect.y1:
                continue  # only look below the image
            distance = by0 - image_rect.y1
            if distance < best_distance and distance < self.caption_proximity_px * 3:
                best_distance = distance
                best_block = block

        if not best_block:
            return None
        text = "".join(
            span["text"] for line in best_block.get("lines", []) for span in line.get("spans", [])
        ).strip()
        return text if text.lower().startswith(("figure", "fig.", "fig ")) else None
