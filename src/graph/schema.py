"""
Core data structures: every parsed piece of a document becomes a typed
`Element` node. Nodes are connected by structural edges (contains, precedes,
same_section, step_next) and referential edges (clause_ref, table_ref,
figure_ref, caption_of, same_identifier, version_of, supersedes).

This mirrors the element-graph formulation: v = (type, raw_object,
identifiers, summary, metadata).
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class ElementType(str, Enum):
    SECTION = "section"
    CLAUSE = "clause"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    FIGURE = "figure"
    CAPTION = "caption"
    PROCEDURE_STEP = "procedure_step"
    LIST_ITEM = "list_item"


class RelationType(str, Enum):
    # structural
    CONTAINS = "contains"
    PRECEDES = "precedes"
    SAME_SECTION = "same_section"
    STEP_NEXT = "step_next"
    # referential
    CLAUSE_REF = "clause_ref"
    TABLE_REF = "table_ref"
    FIGURE_REF = "figure_ref"
    CAPTION_OF = "caption_of"
    SAME_IDENTIFIER = "same_identifier"
    VERSION_OF = "version_of"
    SUPERSEDES = "supersedes"


@dataclass
class BoundingBox:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float


@dataclass
class ElementMetadata:
    page_index: int
    bbox: Optional[BoundingBox] = None
    section_path: str = ""          # e.g. "4.2.1"
    doc_id: str = ""
    doc_type: str = ""              # manual | spec | standard | drawing
    version: str = ""
    normative_label: Optional[str] = None  # "shall" / "should" / "may" style tags
    ocr_confidence: Optional[float] = None  # None if native text, else OCR score


@dataclass
class Element:
    """A single typed node in the document graph: v = (type, raw, ids, summary, meta)."""
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    type: ElementType = ElementType.PARAGRAPH
    raw: Any = None                 # verbatim text / table matrix / image ref / step text
    identifiers: set[str] = field(default_factory=set)   # clause numbers, param names, tags
    summary: str = ""               # semantic summary (LLM-generated, cached)
    embedding: Optional[list[float]] = None
    metadata: ElementMetadata = field(default_factory=lambda: ElementMetadata(page_index=0))

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "type": self.type.value,
            "raw": self.raw,
            "identifiers": sorted(self.identifiers),
            "summary": self.summary,
            "metadata": {
                "page_index": self.metadata.page_index,
                "section_path": self.metadata.section_path,
                "doc_id": self.metadata.doc_id,
                "doc_type": self.metadata.doc_type,
                "version": self.metadata.version,
                "normative_label": self.metadata.normative_label,
                "ocr_confidence": self.metadata.ocr_confidence,
            },
        }


@dataclass
class Edge:
    source_id: str
    target_id: str
    relation: RelationType
    confidence: float = 1.0  # < 1.0 for heuristically-inferred refs (e.g. fuzzy caption match)
