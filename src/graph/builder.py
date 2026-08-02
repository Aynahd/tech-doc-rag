"""
Builds and queries the per-document / corpus-level element graph.
Uses networkx as the in-memory backend; swap for Neo4j at scale (see
graph/neo4j_backend.py TODO once you outgrow single-machine networkx).
"""
from __future__ import annotations

import networkx as nx

from src.graph.schema import Edge, Element, RelationType


class DocumentGraph:
    def __init__(self, doc_id: str):
        self.doc_id = doc_id
        self.g = nx.MultiDiGraph()

    def add_element(self, element: Element) -> None:
        self.g.add_node(element.id, element=element)

    def add_edge(self, edge: Edge) -> None:
        self.g.add_edge(
            edge.source_id,
            edge.target_id,
            relation=edge.relation.value,
            confidence=edge.confidence,
        )

    def get_element(self, element_id: str) -> Element:
        return self.g.nodes[element_id]["element"]

    def neighbors(self, element_id: str, relations: list[RelationType] | None = None) -> list[Element]:
        """Direct neighbors, optionally filtered by relation type(s)."""
        out = []
        for _, target, data in self.g.out_edges(element_id, data=True):
            if relations is None or data["relation"] in {r.value for r in relations}:
                out.append(self.get_element(target))
        return out

    def traverse(
        self,
        start_id: str,
        relations: list[RelationType],
        max_hops: int = 2,
    ) -> list[Element]:
        """
        BFS expansion restricted to a set of relation types, up to max_hops.
        Mirrors Algorithm 1's TRAVERSE(G, v, Omega(z_q), hops) step: the
        relation set is intent-dependent (see retrieval/intent_policy.py).
        """
        visited = {start_id}
        frontier = [start_id]
        results: list[Element] = []

        for _ in range(max_hops):
            next_frontier = []
            for node_id in frontier:
                for _, target, data in self.g.out_edges(node_id, data=True):
                    if data["relation"] in {r.value for r in relations} and target not in visited:
                        visited.add(target)
                        next_frontier.append(target)
                        results.append(self.get_element(target))
            frontier = next_frontier
            if not frontier:
                break
        return results

    def bundle(self, element_id: str) -> list[Element]:
        """
        Assemble a relation-complete evidence bundle around one element:
        e.g. a clause + its referenced table, or a figure + its caption +
        the paragraph that refers to it. TODO: tune per ElementType.
        """
        related = self.neighbors(
            element_id,
            relations=[
                RelationType.CAPTION_OF,
                RelationType.TABLE_REF,
                RelationType.FIGURE_REF,
                RelationType.CLAUSE_REF,
            ],
        )
        return [self.get_element(element_id), *related]

    def to_networkx(self) -> nx.MultiDiGraph:
        return self.g


class CrossReferenceResolver:
    """
    Detects textual references like "see Section 4.2", "Table 7", "Figure 3"
    inside an element's raw text and resolves them to target element IDs,
    producing referential Edges (clause_ref / table_ref / figure_ref).

    This is the single highest-leverage component per TechDocRAG's robustness
    study: identifier corruption above ~10% causes sharp performance collapse,
    so invest test coverage here before anywhere else in the pipeline.
    """

    # TODO: replace with a more thorough grammar; these cover common patterns.
    import re
    PATTERNS = {
        RelationType.CLAUSE_REF: re.compile(r"(?:[Ss]ection|[Cc]lause)\s+(\d+(?:\.\d+)*)"),
        RelationType.TABLE_REF: re.compile(r"[Tt]able\s+(\d+)"),
        RelationType.FIGURE_REF: re.compile(r"[Ff]igure\s+(\d+)"),
    }

    def __init__(self, identifier_lookup: dict[str, str]):
        """identifier_lookup maps canonical identifier -> element_id."""
        self.identifier_lookup = identifier_lookup

    def resolve(self, element: Element) -> list[Edge]:
        edges: list[Edge] = []
        if not isinstance(element.raw, str):
            return edges

        for relation, pattern in self.PATTERNS.items():
            for match in pattern.finditer(element.raw):
                identifier = match.group(1)
                target_id = self.identifier_lookup.get(identifier)
                if target_id and target_id != element.id:
                    edges.append(
                        Edge(source_id=element.id, target_id=target_id, relation=relation, confidence=0.9)
                    )
        return edges
