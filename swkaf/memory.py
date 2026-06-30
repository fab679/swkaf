"""
swkaf.memory
============
Two-tier semantic memory for SWKAF agents.

SHORT-TERM  — one named graph per conversation thread.
              Holds the turn-by-turn message history as RDF.
              Lives in RAM; survives only for the session.

LONG-TERM   — a single persistent RDF graph backed by a Turtle file.
              Holds extracted facts, preferences, and named entities.
              Survives across threads and agent restarts.

Both tiers share the same OWL vocabulary (swkaf.ontology).

Public API
----------
MemoryManager(long_term_path)
    .start_thread(thread_id)            -> thread_uri
    .record_turn(thread_id, role, content, ...)
    .get_history(thread_id)             -> list[dict]
    .summarise_thread(thread_id)        -> str   (Turtle snapshot)

    .store_fact(subject, predicate, object, thread_id, confidence)
    .store_preference(key, value, namespace, thread_id)
    .get_facts(subject_filter)          -> list[dict]
    .get_preferences(namespace)         -> list[dict]

    .save_long_term()
    .dump_thread_turtle(thread_id)      -> str
    .dump_long_term_turtle()            -> str
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rdflib import RDF, RDFS, XSD, Dataset, Graph, Literal, URIRef

from .shapes import validate_fact, validate_preference

from .messages import (
    BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage,
    TextContent, content_block_from_dict,
)
from .ontology import (
    AGENT, MEM, PREFIXES,
    C_AGENT, C_THREAD, C_TURN, C_TOOL_CALL,
    C_FACT, C_PREFERENCE, C_ENTITY,
    P_HAS_THREAD, P_HAS_TURN, P_HAS_TOOL, P_NEXT_TURN,
    P_AGENT_ID, P_THREAD_ID, P_TURN_INDEX, P_ROLE, P_CONTENT,
    P_TOOL_NAME, P_TOOL_ARGS, P_TOOL_RESULT, P_TIMESTAMP,
    P_MEM_KEY, P_MEM_NS, P_MEM_VALUE, P_MEM_SUMMARY,
    P_SUBJECT, P_PREDICATE, P_OBJECT, P_CONFIDENCE,
    P_CREATED, P_UPDATED, P_THREAD_REF, P_REFERS_TO,
    bootstrap_triples,
)

logger = logging.getLogger(__name__)

_LT_GRAPH_URI = URIRef("https://swkaf.dev/graph/long-term")


# ── Utilities ─────────────────────────────────────────────────────────────────

def _now() -> Literal:
    return Literal(datetime.now(timezone.utc).isoformat(), datatype=XSD.dateTime)


def _safe(s: str) -> str:
    """Make a string safe for embedding in a URI fragment."""
    return re.sub(r"[^A-Za-z0-9_\-]", "_", s)


def _normalize_predicate(predicate: str) -> str:
    """Normalize a predicate string for fuzzy matching.

    Strips non-alphanumeric chars and lowercases so that
    ``"occupation"``, ``"Occupation"``, and ``"occupation!"`` all
    match the same fact.
    """
    return re.sub(r"[^a-z0-9]", "", predicate.lower())


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: 1 token ≈ 4 characters for English text."""
    return max(1, len(text) // 4)


def _thread_graph_uri(thread_id: str) -> URIRef:
    return URIRef(f"https://swkaf.dev/graph/thread/{_safe(thread_id)}")


def _thread_uri(thread_id: str) -> URIRef:
    return AGENT[f"thread/{_safe(thread_id)}"]


def _turn_uri(thread_id: str, index: int) -> URIRef:
    return AGENT[f"turn/{_safe(thread_id)}/{index}"]


def _fact_uri(subject: str, predicate: str, obj: str) -> URIRef:
    slug = _safe(f"{subject}__{predicate}__{obj}")
    return MEM[f"fact/{slug}"]


def _pref_uri(namespace: str, key: str) -> URIRef:
    return MEM[f"pref/{_safe(namespace)}/{_safe(key)}"]


def _bind_prefixes(graph: Graph) -> None:
    for prefix, ns in PREFIXES.items():
        graph.bind(prefix, ns)


# ── MemoryManager ─────────────────────────────────────────────────────────────

class MemoryManager:
    """
    Two-tier RDF memory manager.

    Parameters
    ----------
    long_term_path:
        Turtle file for long-term memory.  Created if absent.
    auto_save:
        Persist long-term graph to disk after every write.
    threads_dir:
        Directory for per-thread Turtle files.  When set, short-term
        thread graphs are persisted to ``{threads_dir}/{thread_id}.ttl``
        and automatically loaded when a thread is first accessed.
        Pass ``None`` (default) for ephemeral in-memory threads.
    """

    def __init__(
        self,
        long_term_path: str | Path = "long_term.ttl",
        *,
        auto_save: bool = True,
        threads_dir: str | Path | None = None,
    ) -> None:
        self.long_term_path = Path(long_term_path)
        self.auto_save = auto_save
        self.threads_dir = Path(threads_dir) if threads_dir else None

        # Dataset holds both the long-term named graph and all thread graphs
        self._ds: Dataset = Dataset()
        for prefix, ns in PREFIXES.items():
            self._ds.bind(prefix, ns)

        # Long-term named graph
        self._lt: Graph = self._ds.graph(_LT_GRAPH_URI)
        _bind_prefixes(self._lt)
        self._bootstrap(self._lt)

        if self.long_term_path.exists():
            self._lt.parse(str(self.long_term_path), format="turtle")
            logger.debug("Long-term memory loaded ← %s (%d triples)",
                         self.long_term_path, len(self._lt))

        # Per-thread graphs (short-term): thread_id -> Graph
        self._threads: dict[str, Graph] = {}
        # Reverse mapping: sanitized_id -> set of raw thread_ids (collision detection)
        self._sanitized_threads: dict[str, set[str]] = {}

        # Cache for reasoned view (invalidated on long-term writes)
        self._reasoned_cache: Graph | None = None

    # ── Bootstrap ─────────────────────────────────────────────────────────────

    def _bootstrap(self, g: Graph) -> None:
        for s, p, o in bootstrap_triples():
            g.add((s, p, o))

    # ── Thread (short-term) API ───────────────────────────────────────────────

    def start_thread(self, thread_id: str) -> URIRef:
        """
        Initialise a new short-term thread graph.
        If ``threads_dir`` is configured and a persisted file exists
        for this thread, it is loaded instead of starting fresh.
        Returns the thread URI.
        """
        if thread_id in self._threads:
            return _thread_uri(thread_id)

        # Collision detection: ensure no two raw IDs sanitize to the same string
        safe = _safe(thread_id)
        if safe in self._sanitized_threads:
            existing = self._sanitized_threads[safe]
            if thread_id not in existing:
                logger.warning(
                    "Thread ID collision: '%s' and %s both sanitize to '%s' — "
                    "they will share the same graph URI and persistence file.",
                    thread_id, existing, safe,
                )
        self._sanitized_threads.setdefault(safe, set()).add(thread_id)

        g = self._ds.graph(_thread_graph_uri(thread_id))
        _bind_prefixes(g)

        # Try to load an existing persisted thread file
        thread_path = self._thread_path(thread_id)
        if thread_path and thread_path.exists():
            g.parse(str(thread_path), format="turtle")
            self._threads[thread_id] = g
            logger.debug("Thread loaded from disk: %s", thread_path)
            return _thread_uri(thread_id)

        self._bootstrap(g)

        t_uri = _thread_uri(thread_id)
        now   = _now()
        g.add((t_uri, RDF.type,     C_THREAD))
        g.add((t_uri, P_THREAD_ID,  Literal(thread_id)))
        g.add((t_uri, P_CREATED,    now))
        g.add((t_uri, P_UPDATED,    now))

        self._threads[thread_id] = g
        logger.debug("Thread started: %s", thread_id)
        return t_uri

    def _thread_graph(self, thread_id: str) -> Graph:
        if thread_id not in self._threads:
            self.start_thread(thread_id)
        return self._threads[thread_id]

    def _thread_path(self, thread_id: str) -> Path | None:
        if self.threads_dir is None:
            return None
        return self.threads_dir / f"{_safe(thread_id)}.ttl"

    def save_thread(self, thread_id: str) -> None:
        """Persist the thread graph to ``threads_dir/{thread_id}.ttl``."""
        path = self._thread_path(thread_id)
        if path is None:
            return
        g = self._threads.get(thread_id)
        if g is None or len(g) == 0:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        g.serialize(destination=str(path), format="turtle")
        logger.debug("Thread saved → %s", path)

    def record_turn(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        tool_name: str | None = None,
        tool_args: dict | None = None,
        tool_result: str | None = None,
    ) -> URIRef:
        """
        Append one conversation turn to the thread graph.

        Roles: "user" | "assistant" | "tool"
        Returns the turn URI.
        """
        g        = self._thread_graph(thread_id)
        t_uri    = _thread_uri(thread_id)
        existing = list(g.objects(t_uri, P_HAS_TURN))
        index    = len(existing)
        turn_uri = _turn_uri(thread_id, index)
        now      = _now()

        g.add((turn_uri, RDF.type,      C_TURN))
        g.add((turn_uri, P_TURN_INDEX,  Literal(index, datatype=XSD.integer)))
        g.add((turn_uri, P_ROLE,        Literal(role)))
        g.add((turn_uri, P_CONTENT,     Literal(content)))
        g.add((turn_uri, P_TIMESTAMP,   now))
        g.add((t_uri,    P_HAS_TURN,    turn_uri))
        g.add((t_uri,    P_UPDATED,     now))

        if tool_name:
            g.add((turn_uri, P_TOOL_NAME, Literal(tool_name)))
        if tool_args:
            g.add((turn_uri, P_TOOL_ARGS, Literal(json.dumps(tool_args),
                                                   datatype=XSD.string)))
        if tool_result is not None:
            g.add((turn_uri, P_TOOL_RESULT, Literal(tool_result)))

        logger.debug("Recorded turn %d [%s] on thread %s", index, role, thread_id)
        self.save_thread(thread_id)
        return turn_uri

    def update_last_user_turn(self, thread_id: str, new_content: str) -> bool:
        """Update the content of the most recent user turn in the thread.

        Used during rerun to edit the user's message in-place instead of
        recording a duplicate turn.

        Returns True if a user turn was found and updated.
        """
        g = self._thread_graph(thread_id)
        t_uri = _thread_uri(thread_id)

        last_user_uri = None
        last_idx = -1
        for turn_uri in g.objects(t_uri, P_HAS_TURN):
            role = str(g.value(turn_uri, P_ROLE) or "")
            idx  = int(g.value(turn_uri, P_TURN_INDEX) or -1)
            if role == "user" and idx > last_idx:
                last_user_uri = turn_uri
                last_idx = idx

        if last_user_uri is None:
            return False

        g.set((last_user_uri, P_CONTENT, Literal(new_content)))
        g.set((t_uri, P_UPDATED, _now()))
        self.save_thread(thread_id)
        logger.debug("Updated user turn %d on thread %s → %s", last_idx, thread_id, new_content[:80])
        return True

    def get_history(self, thread_id: str) -> list[BaseMessage]:
        """
        Return the conversation history for a thread as a list of
        ``BaseMessage`` objects, sorted by turn index.

        Tool turns are filtered out — they lack the ``tool_calls``
        needed for re-injection on subsequent LLM invocations.
        """
        g = self._thread_graph(thread_id)
        t_uri = _thread_uri(thread_id)

        turns: list[tuple[int, BaseMessage]] = []
        for turn_uri in g.objects(t_uri, P_HAS_TURN):
            role    = str(g.value(turn_uri, P_ROLE) or "")
            if role == "tool":
                continue
            idx     = int(g.value(turn_uri, P_TURN_INDEX) or 0)
            raw     = str(g.value(turn_uri, P_CONTENT) or "")

            content: str | list[dict] = raw
            if raw.startswith("[") or raw.startswith('{"type"'):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        content = parsed
                except (json.JSONDecodeError, TypeError):
                    pass

            msg = self._message_from_role(role, content)
            turns.append((idx, msg))

        turns.sort(key=lambda x: x[0])
        return [t for _, t in turns]

    def get_full_history(self, thread_id: str) -> list[BaseMessage]:
        """
        Like ``get_history`` but includes tool turns with
        ``tool_name``, ``tool_args``, ``tool_result`` in ``metadata``.
        Used for display, not for LLM re-injection.
        """
        g = self._thread_graph(thread_id)
        t_uri = _thread_uri(thread_id)

        turns: list[tuple[int, BaseMessage]] = []
        for turn_uri in g.objects(t_uri, P_HAS_TURN):
            role    = str(g.value(turn_uri, P_ROLE) or "")
            idx     = int(g.value(turn_uri, P_TURN_INDEX) or 0)
            raw     = str(g.value(turn_uri, P_CONTENT) or "")

            content: str | list[dict] = raw
            if raw.startswith("[") or raw.startswith('{"type"'):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        content = parsed
                except (json.JSONDecodeError, TypeError):
                    pass

            msg = self._message_from_role(role, content)

            if role == "tool":
                t_name = str(g.value(turn_uri, P_TOOL_NAME) or "")
                t_args_raw = str(g.value(turn_uri, P_TOOL_ARGS) or "{}")
                t_result = str(g.value(turn_uri, P_TOOL_RESULT) or "")
                try:
                    msg.metadata["tool_name"] = t_name
                    msg.metadata["tool_args"] = json.loads(t_args_raw)
                    msg.metadata["tool_result"] = t_result
                except json.JSONDecodeError:
                    pass

            turns.append((idx, msg))

        turns.sort(key=lambda x: x[0])
        return [t for _, t in turns]

    # ── Serialisation helpers ─────────────────────────────────────────

    @staticmethod
    def _message_from_role(role: str, content: str | list[dict]) -> BaseMessage:
        if role == "system":
            return SystemMessage(content)
        elif role == "user":
            return HumanMessage(content)
        elif role == "assistant":
            return AIMessage(content)
        elif role == "tool":
            return ToolMessage(content, tool_call_id="")
        return BaseMessage(content, role=role)

    def record_message(
        self,
        thread_id: str,
        message: BaseMessage,
        *,
        tool_name: str | None = None,
        tool_args: dict | None = None,
        tool_result: str | None = None,
    ) -> URIRef:
        """
        Store a ``BaseMessage`` in the thread graph.

        The message's ``content`` (string or content-block list) is
        serialised as JSON when it is a list, or as plain text otherwise.
        """
        content = message.content
        raw = json.dumps(content, ensure_ascii=False) if isinstance(content, list) else content

        g        = self._thread_graph(thread_id)
        t_uri    = _thread_uri(thread_id)
        existing = list(g.objects(t_uri, P_HAS_TURN))
        index    = len(existing)
        turn_uri = _turn_uri(thread_id, index)
        now      = _now()

        g.add((turn_uri, RDF.type,      C_TURN))
        g.add((turn_uri, P_TURN_INDEX,  Literal(index, datatype=XSD.integer)))
        g.add((turn_uri, P_ROLE,        Literal(message.role)))
        g.add((turn_uri, P_CONTENT,     Literal(raw)))
        g.add((turn_uri, P_TIMESTAMP,   now))
        g.add((t_uri,    P_HAS_TURN,    turn_uri))
        g.add((t_uri,    P_UPDATED,     now))

        if tool_name:
            g.add((turn_uri, P_TOOL_NAME, Literal(tool_name)))
        if tool_args:
            g.add((turn_uri, P_TOOL_ARGS, Literal(json.dumps(tool_args),
                                                   datatype=XSD.string)))
        if tool_result is not None:
            g.add((turn_uri, P_TOOL_RESULT, Literal(tool_result)))

        # Link previous turn → this turn via P_NEXT_TURN
        if index > 0:
            prev_uri = _turn_uri(thread_id, index - 1)
            g.add((prev_uri, P_NEXT_TURN, turn_uri))

        logger.debug("Recorded turn %d [%s] on thread %s", index, message.role, thread_id)
        self.save_thread(thread_id)
        return turn_uri

    def trim_history(self, thread_id: str, max_tokens: int = 4000) -> None:
        """
        Remove the oldest turns until the estimated token count is at or
        below ``max_tokens``.  Protects the first turn (system).

        Token count is estimated as ``len(content) // 4`` per turn.
        """
        g     = self._thread_graph(thread_id)
        t_uri = _thread_uri(thread_id)

        turns: list[tuple[int, URIRef, int]] = []
        for turn_uri in g.objects(t_uri, P_HAS_TURN):
            idx  = int(g.value(turn_uri, P_TURN_INDEX) or 0)
            raw  = str(g.value(turn_uri, P_CONTENT) or "")
            toks = _estimate_tokens(raw)
            turns.append((idx, turn_uri, toks))

        turns.sort(key=lambda x: x[0])

        # Start from the end and count backwards; keep earliest turns
        total = sum(t for _, _, t in turns)
        if total <= max_tokens:
            return

        to_remove: list[tuple[int, URIRef]] = []
        # Keep the very first turn, then drop from the second-oldest onward
        for idx, turn_uri, toks in turns[1:]:
            to_remove.append((idx, turn_uri))
            total -= toks
            if total <= max_tokens:
                break

        for idx, turn_uri in to_remove:
            g.remove((turn_uri, None, None))
            g.remove((t_uri, P_HAS_TURN, turn_uri))
            logger.debug("Trimmed turn %d (%s) from thread %s", idx, turn_uri, thread_id)
        self.save_thread(thread_id)

    # ── Long-term API ─────────────────────────────────────────────────────────

    def store_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        *,
        thread_id: str | None = None,
        confidence: float = 1.0,
        summary: str | None = None,
    ) -> URIRef:
        """
        Assert a (subject, predicate, object) fact in long-term memory.

        When a fact with the same (subject, predicate) already exists the
        old object is replaced (updated), so changing your name from
        "Alice" to "Alice Kang" works correctly.

        Example:
            store_fact("user", "name", "Fabisch")
            store_fact("user", "timezone", "Africa/Nairobi")
        """
        error = validate_fact(subject, predicate, obj, confidence)
        if error is not None:
            raise ValueError(f"Fact failed SHACL validation: {error}")

        g   = self._lt
        now = _now()

        # Remove any existing fact with the same (subject, predicate)
        # so that old values are replaced, not accumulated.
        for old in list(g.subjects(P_SUBJECT, Literal(subject))):
            if (old, P_PREDICATE, Literal(predicate)) in g:
                g.remove((old, None, None))

        uri = _fact_uri(subject, predicate, obj)

        g.add((uri, RDF.type,      C_FACT))
        g.add((uri, P_SUBJECT,     Literal(subject)))
        g.add((uri, P_PREDICATE,   Literal(predicate)))
        g.add((uri, P_OBJECT,      Literal(obj)))
        g.add((uri, P_CONFIDENCE,  Literal(confidence, datatype=XSD.float)))
        g.add((uri, P_CREATED,     now))
        g.add((uri, P_UPDATED,     now))
        if summary:
            g.add((uri, P_MEM_SUMMARY, Literal(summary)))
        if thread_id:
            g.add((uri, P_THREAD_REF, _thread_uri(thread_id)))

        entity_uri = self._ensure_entity(subject)
        g.add((uri, P_REFERS_TO, entity_uri))

        self._invalidate_cache()
        logger.debug("Stored fact: (%s, %s, %s)", subject, predicate, obj)
        if self.auto_save:
            self.save_long_term()
        return uri

    def store_preference(
        self,
        key: str,
        value: Any,
        *,
        namespace: str = "default",
        thread_id: str | None = None,
    ) -> URIRef:
        """
        Store a user preference or application-level setting.
        Replaces any existing preference with the same (namespace, key).

        Example:
            store_preference("language", "Swahili", namespace="user_123")
        """
        value_json = json.dumps(value)
        error = validate_preference(namespace, key, value_json)
        if error is not None:
            raise ValueError(f"Preference failed SHACL validation: {error}")

        g   = self._lt
        now = _now()

        # Remove old preference with same (namespace, key) so values update
        for old in list(g.subjects(P_MEM_NS, Literal(namespace))):
            if (old, P_MEM_KEY, Literal(key)) in g:
                g.remove((old, None, None))

        uri = _pref_uri(namespace, key)

        g.add((uri, RDF.type,     C_PREFERENCE))
        g.add((uri, P_MEM_NS,     Literal(namespace)))
        g.add((uri, P_MEM_KEY,    Literal(key)))
        g.add((uri, P_MEM_VALUE,  Literal(value_json, datatype=XSD.string)))
        g.add((uri, P_CREATED,    now))
        g.add((uri, P_UPDATED,    now))
        if thread_id:
            g.add((uri, P_THREAD_REF, _thread_uri(thread_id)))

        self._invalidate_cache()
        logger.debug("Stored preference: [%s] %s = %r", namespace, key, value)
        if self.auto_save:
            self.save_long_term()
        return uri

    def get_facts(
        self,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve facts from long-term memory.
        Both filters are optional; omitting both returns everything.
        """
        g       = self._lt
        results = []

        for uri in g.subjects(RDF.type, C_FACT):
            s = str(g.value(uri, P_SUBJECT)   or "")
            p = str(g.value(uri, P_PREDICATE) or "")
            o = str(g.value(uri, P_OBJECT)    or "")
            c = float(g.value(uri, P_CONFIDENCE) or 1.0)

            if subject   and s != subject:   continue
            if predicate and p != predicate: continue

            results.append({
                "uri":        str(uri),
                "subject":    s,
                "predicate":  p,
                "object":     o,
                "confidence": c,
                "summary":    str(g.value(uri, P_MEM_SUMMARY) or ""),
            })

        return results

    def get_preferences(self, namespace: str = "default") -> dict[str, Any]:
        """
        Retrieve all preferences for a namespace as a plain dict.
        """
        g      = self._lt
        result = {}

        for uri in g.subjects(RDF.type, C_PREFERENCE):
            ns  = str(g.value(uri, P_MEM_NS)  or "")
            key = str(g.value(uri, P_MEM_KEY) or "")
            val = g.value(uri, P_MEM_VALUE)
            if ns == namespace and val is not None:
                try:
                    result[key] = json.loads(str(val))
                except json.JSONDecodeError:
                    result[key] = str(val)

        return result

    # ── Reasoned view (OWL 2 RL + RDFS closure) ──────────────────────────────

    def _invalidate_cache(self) -> None:
        self._reasoned_cache = None

    def _ensure_entity(self, name: str) -> URIRef:
        g = self._lt
        uri = MEM[f"entity/{_safe(name)}"]
        if (uri, RDF.type, C_ENTITY) not in g:
            g.add((uri, RDF.type, C_ENTITY))
            g.add((uri, RDFS.label, Literal(name)))
            g.add((uri, P_CREATED, _now()))
            self._invalidate_cache()
        return uri

    def _reasoned_view(self) -> Graph:
        if self._reasoned_cache is not None:
            return self._reasoned_cache
        from owlrl import DeductiveClosure, RDFS_OWLRL_Semantics

        g = Graph()
        _bind_prefixes(g)
        for t in self._lt:
            g.add(t)
        DeductiveClosure(RDFS_OWLRL_Semantics).expand(g)
        self._reasoned_cache = g
        return g

    def get_by_class(
        self, cls: URIRef, *, reasoned: bool = True, thread_id: str | None = None,
    ) -> list[dict[str, str]]:
        view = self._reasoned_view() if reasoned else self._lt
        if thread_id:
            view += self._thread_graph(thread_id)

        results: list[dict[str, str]] = []
        for s in view.subjects(RDF.type, cls):
            entity: dict[str, str] = {"id": str(s)}
            for p, o in view.predicate_objects(s):
                entity[str(p)] = str(o)
            results.append(entity)
        return results

    def query(
        self,
        query_str: str,
        *,
        init_bindings: dict[str, Any] | None = None,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        view = self._reasoned_view()
        if thread_id:
            view += self._thread_graph(thread_id)
        results = view.query(query_str, initBindings=init_bindings)
        return [
            {str(k): str(v) for k, v in row.asdict().items()}
            for row in results
        ]

    # ── SPARQL query layer ─────────────────────────────────────────────────────

    def sparql_query(
        self,
        query: str,
        *,
        init_bindings: dict[str, Any] | None = None,
        include_long_term: bool = True,
        thread_id: str | None = None,
    ) -> list[dict[str, Any]]:
        '''
        Execute a SPARQL query against long-term memory (and optionally a
        thread graph).  Returns results as a list of dicts mapping variable
        names to string values.

        Example::

            facts = mm.sparql_query(
                "SELECT ?s ?p ?o WHERE { ?s a mem:Fact . ?s mem:predicate ?p }"
            )
        '''
        from rdflib import Graph

        combined = Graph()
        if include_long_term:
            combined += self._lt
        if thread_id:
            combined += self._thread_graph(thread_id)

        results = combined.query(query, initBindings=init_bindings)
        return [
            {str(k): str(v) for k, v in row.asdict().items()}
            for row in results
        ]

    def get_facts_fuzzy(
        self,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Like ``get_facts`` but uses normalized predicate matching so that
        ``get_facts_fuzzy(predicate="job")`` also matches facts stored with
        predicate ``"occupation"``, ``"Job"``, or ``"job_title"``.

        *subject* is still matched exactly (not fuzzy).
        *predicate* is normalized for comparison.
        """
        norm_target = _normalize_predicate(predicate) if predicate else None
        results = []
        for f in self.get_facts(subject=subject):
            if norm_target:
                stored_pred = f.get("predicate", "")
                if _normalize_predicate(stored_pred) != norm_target:
                    continue
            results.append(f)
        return results

    def delete_thread(self, thread_id: str) -> None:
        """Remove a thread and delete its Turtle file from disk."""
        self._threads.pop(thread_id, None)
        if self.threads_dir is not None:
            path = self.threads_dir / f"{_safe(thread_id)}.ttl"
            path.unlink(missing_ok=True)
        logger.info("Deleted thread %s", thread_id)

    # ── Serialisation ─────────────────────────────────────────────────────────

    def save_long_term(self) -> None:
        self.long_term_path.parent.mkdir(parents=True, exist_ok=True)
        self._lt.serialize(destination=str(self.long_term_path), format="turtle")
        logger.debug("Long-term memory saved → %s", self.long_term_path)

    def dump_thread_turtle(self, thread_id: str) -> str:
        return self._thread_graph(thread_id).serialize(format="turtle")

    def dump_long_term_turtle(self) -> str:
        return self._lt.serialize(format="turtle")

    def dump_memory_triples(self, thread_id: str) -> list[dict]:
        """Return all triples from long-term + thread graphs as structured JSON."""
        from rdflib import Graph, URIRef
        triples: list[dict] = []
        for g in (self._lt, self._thread_graph(thread_id)):
            for s, p, o in g:
                triples.append({
                    "s": str(s),
                    "p": str(p),
                    "o": str(o),
                })
        return triples

    # ── Stats ─────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        lt_facts = sum(1 for _ in self._lt.subjects(RDF.type, C_FACT))
        lt_prefs = sum(1 for _ in self._lt.subjects(RDF.type, C_PREFERENCE))
        return {
            "long_term_triples": len(self._lt),
            "long_term_facts":   lt_facts,
            "long_term_prefs":   lt_prefs,
            "threads":           list(self._threads.keys()),
            "thread_turns": {
                tid: sum(1 for _ in g.subjects(RDF.type, C_TURN))
                for tid, g in self._threads.items()
            },
        }
