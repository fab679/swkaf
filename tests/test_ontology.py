from __future__ import annotations

from rdflib import OWL, RDF, RDFS
from swkaf.ontology import (
    AGENT, MEM, PREFIXES,
    C_AGENT, C_THREAD, C_TURN, C_TOOL_CALL, C_MESSAGE,
    C_SHORT_MEM, C_LONG_MEM, C_FACT, C_PREFERENCE, C_ENTITY,
    bootstrap_triples,
)


def test_namespaces_defined():
    assert str(AGENT) == "https://swkaf.dev/ontology/agent#"
    assert str(MEM) == "https://swkaf.dev/ontology/memory#"


def test_prefixes_includes_standard():
    assert "agent" in PREFIXES
    assert "mem" in PREFIXES
    assert "owl" in PREFIXES
    assert "rdf" in PREFIXES
    assert "rdfs" in PREFIXES
    assert "xsd" in PREFIXES


def test_class_uris():
    assert str(C_AGENT).endswith("Agent")
    assert str(C_THREAD).endswith("Thread")
    assert str(C_TURN).endswith("Turn")
    assert str(C_TOOL_CALL).endswith("ToolCall")
    assert str(C_MESSAGE).endswith("Message")
    assert str(C_FACT).endswith("Fact")
    assert str(C_PREFERENCE).endswith("Preference")
    assert str(C_ENTITY).endswith("Entity")

def test_bootstrap_returns_all_classes():
    triples = bootstrap_triples()
    class_subjects = {s for s, p, o in triples if p == RDF.type and o == OWL.Class}
    expected_class_uris = {
        C_AGENT, C_THREAD, C_TURN, C_TOOL_CALL, C_MESSAGE,
        C_SHORT_MEM, C_LONG_MEM, C_FACT, C_PREFERENCE, C_ENTITY,
    }
    for cls in expected_class_uris:
        assert cls in class_subjects, f"Class {cls} not in bootstrap triples"


def test_bootstrap_returns_ontology_declarations():
    triples = bootstrap_triples()
    ontology_uris = {s for s, p, o in triples if p == RDF.type and o == OWL.Ontology}
    assert len(ontology_uris) == 2


def test_bootstrap_includes_subclass_relations():
    triples = bootstrap_triples()
    subclass_triples = {(s, o) for s, p, o in triples if p == RDFS.subClassOf}
    assert (C_FACT, C_SHORT_MEM) in subclass_triples
    assert (C_PREFERENCE, C_LONG_MEM) in subclass_triples
    assert (C_ENTITY, C_LONG_MEM) in subclass_triples
