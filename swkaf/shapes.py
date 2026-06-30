from rdflib import RDF, XSD, BNode, Graph, Literal, Namespace, URIRef
from pyshacl import validate

from .ontology import (
    MEM, C_FACT, C_PREFERENCE,
    P_SUBJECT, P_PREDICATE, P_OBJECT, P_CONFIDENCE,
    P_MEM_KEY, P_MEM_NS, P_MEM_VALUE, P_CREATED, P_UPDATED,
)

SH = Namespace("http://www.w3.org/ns/shacl#")

_SHAPES_GRAPH: Graph | None = None


def _build() -> Graph:
    g = Graph()
    g.bind("sh", SH)
    g.bind("mem", MEM)
    g.bind("xsd", XSD)
    g.bind("rdf", RDF)

    fact_shape = MEM.FactShape
    g.add((fact_shape, RDF.type, SH.NodeShape))
    g.add((fact_shape, SH.targetClass, C_FACT))

    for prop, dtype, minC, maxC in [
        (P_SUBJECT,   XSD.string, 1, 1),
        (P_PREDICATE, XSD.string, 1, 1),
        (P_OBJECT,    XSD.string, 1, 1),
        (P_CONFIDENCE, XSD.float,  0, 1),
    ]:
        blank = BNode()
        g.add((fact_shape, SH.property, blank))
        g.add((blank, SH.path, prop))
        g.add((blank, SH.datatype, dtype))
        g.add((blank, SH.minCount, Literal(minC)))
        g.add((blank, SH.maxCount, Literal(maxC)))

    pref_shape = MEM.PreferenceShape
    g.add((pref_shape, RDF.type, SH.NodeShape))
    g.add((pref_shape, SH.targetClass, C_PREFERENCE))

    for prop, dtype, minC, maxC in [
        (P_MEM_NS,    XSD.string, 1, 1),
        (P_MEM_KEY,   XSD.string, 1, 1),
        (P_MEM_VALUE, XSD.string, 1, 1),
    ]:
        blank = BNode()
        g.add((pref_shape, SH.property, blank))
        g.add((blank, SH.path, prop))
        g.add((blank, SH.datatype, dtype))
        g.add((blank, SH.minCount, Literal(minC)))
        g.add((blank, SH.maxCount, Literal(maxC)))

    return g


def shapes_graph() -> Graph:
    global _SHAPES_GRAPH
    if _SHAPES_GRAPH is None:
        _SHAPES_GRAPH = _build()
    return _SHAPES_GRAPH


def validate_fact(
    subject: str, predicate: str, obj: str, confidence: float,
) -> str | None:
    g = Graph()
    uri = MEM[f"tmp/fact/{id((subject, predicate, obj))}"]
    g.add((uri, RDF.type,     C_FACT))
    g.add((uri, P_SUBJECT,   Literal(subject)))
    g.add((uri, P_PREDICATE, Literal(predicate)))
    g.add((uri, P_OBJECT,    Literal(obj)))
    g.add((uri, P_CONFIDENCE, Literal(confidence, datatype=XSD.float)))
    g.add((uri, P_CREATED,   Literal("")))
    g.add((uri, P_UPDATED,   Literal("")))
    conforms, _, text = validate(g, shacl_graph=shapes_graph())
    return None if conforms else text


def validate_preference(namespace: str, key: str, value_json: str) -> str | None:
    g = Graph()
    uri = MEM[f"tmp/pref/{id((namespace, key))}"]
    g.add((uri, RDF.type,   C_PREFERENCE))
    g.add((uri, P_MEM_NS,   Literal(namespace)))
    g.add((uri, P_MEM_KEY,  Literal(key)))
    g.add((uri, P_MEM_VALUE, Literal(value_json, datatype=XSD.string)))
    g.add((uri, P_CREATED,  Literal("")))
    g.add((uri, P_UPDATED,  Literal("")))
    conforms, _, text = validate(g, shacl_graph=shapes_graph())
    return None if conforms else text
