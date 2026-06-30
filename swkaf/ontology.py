"""
swkaf.ontology
==============
All OWL / RDF vocabulary used by the Semantic Web Knowledge Agent Framework.

Two namespaces:
    AGENT  – agent, thread, turn, and tool-call concepts
    MEM    – memory (short- and long-term) concepts

Both are OWL-lite: classes, datatype properties, object properties.
The ontology is bootstrapped into every graph automatically.
"""

from rdflib import OWL, RDF, RDFS, XSD, Namespace, URIRef

# ── Namespaces ────────────────────────────────────────────────────────────────

AGENT = Namespace("https://swkaf.dev/ontology/agent#")
MEM   = Namespace("https://swkaf.dev/ontology/memory#")

PREFIXES: dict[str, Namespace] = {
    "agent": AGENT,
    "mem":   MEM,
    "owl":   OWL,
    "rdf":   RDF,
    "rdfs":  RDFS,
    "xsd":   XSD,
}

# ── Class URIs ────────────────────────────────────────────────────────────────

# Agent domain
C_AGENT       = AGENT.Agent
C_THREAD      = AGENT.Thread
C_TURN        = AGENT.Turn
C_TOOL_CALL   = AGENT.ToolCall
C_MESSAGE     = AGENT.Message

# Memory domain
C_SHORT_MEM   = MEM.ShortTermMemory
C_LONG_MEM    = MEM.LongTermMemory
C_FACT        = MEM.Fact
C_PREFERENCE  = MEM.Preference
C_ENTITY      = MEM.Entity

# ── Property URIs ─────────────────────────────────────────────────────────────

# Object properties
P_HAS_THREAD   = AGENT.hasThread
P_HAS_TURN     = AGENT.hasTurn
P_HAS_TOOL     = AGENT.hasToolCall
P_NEXT_TURN    = AGENT.nextTurn
P_REFERS_TO    = MEM.refersToEntity

# Datatype properties — agent
P_AGENT_ID     = AGENT.agentId
P_THREAD_ID    = AGENT.threadId
P_TURN_INDEX   = AGENT.turnIndex
P_ROLE         = AGENT.role          # "user" | "assistant" | "tool"
P_CONTENT      = AGENT.content
P_TOOL_NAME    = AGENT.toolName
P_TOOL_ARGS    = AGENT.toolArgs      # JSON string
P_TOOL_RESULT  = AGENT.toolResult
P_TIMESTAMP    = AGENT.timestamp

# Datatype properties — memory
P_MEM_KEY      = MEM.key
P_MEM_NS       = MEM.namespace
P_MEM_VALUE    = MEM.value           # JSON literal
P_MEM_SUMMARY  = MEM.summary        # human-readable sentence
P_SUBJECT      = MEM.subject
P_PREDICATE    = MEM.predicate
P_OBJECT       = MEM.object
P_CONFIDENCE   = MEM.confidence      # xsd:float  0.0-1.0
P_CREATED      = MEM.created
P_UPDATED      = MEM.updated
P_THREAD_REF   = MEM.fromThread      # back-link to thread URI

# ── Ontology bootstrap triples ────────────────────────────────────────────────

def bootstrap_triples():
    """
    Yield (s, p, o) triples that declare the ontology structure.
    Call once when initialising a new graph.
    """
    triples = []

    # Ontology declaration
    onto = AGENT["Ontology"]
    triples += [
        (onto,          RDF.type,  OWL.Ontology),
        (MEM.Ontology,  RDF.type,  OWL.Ontology),
    ]

    # Classes
    for cls in [C_AGENT, C_THREAD, C_TURN, C_TOOL_CALL, C_MESSAGE,
                C_SHORT_MEM, C_LONG_MEM, C_FACT, C_PREFERENCE, C_ENTITY]:
        triples += [(cls, RDF.type, OWL.Class)]

    # Subclass relationships
    triples += [
        (C_FACT,       RDFS.subClassOf, C_SHORT_MEM),
        (C_PREFERENCE, RDFS.subClassOf, C_LONG_MEM),
        (C_ENTITY,     RDFS.subClassOf, C_LONG_MEM),
    ]

    # Object properties
    for prop in [P_HAS_THREAD, P_HAS_TURN, P_HAS_TOOL, P_NEXT_TURN, P_REFERS_TO]:
        triples += [(prop, RDF.type, OWL.ObjectProperty)]

    # Datatype properties
    for prop in [P_AGENT_ID, P_THREAD_ID, P_TURN_INDEX, P_ROLE, P_CONTENT,
                 P_TOOL_NAME, P_TOOL_ARGS, P_TOOL_RESULT, P_TIMESTAMP,
                 P_MEM_KEY, P_MEM_NS, P_MEM_VALUE, P_MEM_SUMMARY,
                 P_SUBJECT, P_PREDICATE, P_OBJECT, P_CONFIDENCE,
                 P_CREATED, P_UPDATED, P_THREAD_REF]:
        triples += [(prop, RDF.type, OWL.DatatypeProperty)]

    # Functional (single-valued) properties
    for prop in [P_AGENT_ID, P_THREAD_ID, P_TURN_INDEX, P_ROLE,
                 P_MEM_KEY, P_MEM_NS, P_CONFIDENCE, P_SUBJECT, P_PREDICATE]:
        triples += [(prop, RDF.type, OWL.FunctionalProperty)]

    return triples
