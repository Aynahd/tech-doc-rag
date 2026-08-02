from src.graph.builder import DocumentGraph
from src.graph.schema import Edge, Element, ElementMetadata, ElementType, RelationType


def make_element(element_id: str, etype=ElementType.CLAUSE, text="sample text"):
    e = Element(type=etype, raw=text, metadata=ElementMetadata(page_index=0))
    e.id = element_id
    return e


def test_add_element_and_retrieve():
    graph = DocumentGraph(doc_id="doc1")
    e1 = make_element("a")
    graph.add_element(e1)
    assert graph.get_element("a").raw == "sample text"


def test_traverse_respects_relation_filter():
    graph = DocumentGraph(doc_id="doc1")
    a, b, c = make_element("a"), make_element("b"), make_element("c")
    for e in (a, b, c):
        graph.add_element(e)

    graph.add_edge(Edge(source_id="a", target_id="b", relation=RelationType.TABLE_REF))
    graph.add_edge(Edge(source_id="a", target_id="c", relation=RelationType.STEP_NEXT))

    table_only = graph.traverse("a", relations=[RelationType.TABLE_REF], max_hops=1)
    assert {e.id for e in table_only} == {"b"}

    both = graph.traverse("a", relations=[RelationType.TABLE_REF, RelationType.STEP_NEXT], max_hops=1)
    assert {e.id for e in both} == {"b", "c"}


def test_bundle_includes_source_element():
    graph = DocumentGraph(doc_id="doc1")
    a, b = make_element("a"), make_element("b", etype=ElementType.TABLE)
    graph.add_element(a)
    graph.add_element(b)
    graph.add_edge(Edge(source_id="a", target_id="b", relation=RelationType.TABLE_REF))

    bundle = graph.bundle("a")
    ids = {e.id for e in bundle}
    assert "a" in ids and "b" in ids
