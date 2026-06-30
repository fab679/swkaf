# Memory (RDF/OWL Two-Tier)

SWKAF stores all agent memory as **RDF triples** in Turtle format, using an OWL
ontology defined in `swkaf/ontology.py`.

## Short-term memory

One **named graph** per conversation thread, held in an in-memory rdflib
`Dataset`.  When `threads_dir` is configured, each thread is persisted to
`{threads_dir}/{thread_id}.ttl`.

**Stores:**
- `agent:Turn` individuals (role, content, timestamp, turn index)
- Tool call metadata (`agent:toolName`, `agent:toolArgs`, `agent:toolResult`)
- `agent:nextTurn` links for turn ordering

**API:**
- `start_thread(thread_id)` — create or load a thread
- `record_message(thread_id, message)` — append a `BaseMessage`
- `get_history(thread_id)` — sorted list of `BaseMessage` objects (tool turns
  excluded; they are re-injected via the OpenAI tool-call protocol)
- `get_full_history(thread_id)` — like `get_history` but includes tool turns
- `trim_history(thread_id, max_tokens=4000)` — drops oldest turns to stay
  under a token budget (estimated as `len(content) // 4`)

## Long-term memory

A single persistent Turtle file shared across all threads.

**Stores:**
- `mem:Fact` individuals — structured as (subject, predicate, object) with
  confidence, timestamps, and entity links
- `mem:Preference` individuals — key/value settings with namespace scoping
- `mem:Entity` individuals — named entities with `rdfs:label`

**API:**
- `store_fact(subject, predicate, object, confidence=1.0)` — upsert a fact
- `store_preference(key, value, namespace="default")` — upsert a preference
- `get_facts(subject=None, predicate=None)` — retrieve facts (optional filters)
- `get_preferences(namespace="default")` — retrieve preferences as a dict
- `get_facts_fuzzy(subject=None, predicate=None)` — normalized (case-insensitive,
  non-alphanumeric stripped) predicate matching

## Entity resolution

Every `store_fact()` call automatically creates an entity URI via
`_ensure_entity(subject)`:
```
mem:entity/user  rdf:type    mem:Entity
mem:entity/user  rdfs:label  "user"
mem:entity/user  mem:created  "2026-06-30T09:42:24+00:00"
```

The fact is then linked to the entity:
```
mem:fact/user__name__Alice  mem:refersToEntity  mem:entity/user
```

## OWL-RL reasoned view

Before SPARQL queries, `_reasoned_view()` applies `RDFS_OWLRL_Semantics`
closure (RDFS + OWL 2 RL combined) so that subclass, domain/range, functional
property, and other inferences are materialized.  The reasoned graph is cached
and invalidated on every write (`store_fact` / `store_preference`).

## SPARQL queries

The `query(sparql, init_bindings, thread_id)` method runs SPARQL against the
reasoned view, with optional thread graph overlay.  Results are returned as
lists of dicts.

A built-in tool `query_memory_sparql` is registered on every agent, exposing
SPARQL querying directly to the LLM.

## SHACL validation

Every write to long-term memory is validated against SHACL shapes defined in
`swkaf/shapes.py`:

- **FactShape** — requires `mem:subject`, `mem:predicate`, `mem:object`
  (all exactly 1), and optional `mem:confidence` (0 or 1).
- **PreferenceShape** — requires `mem:namespace`, `mem:key`, `mem:value`
  (all exactly 1).

Violations raise `ValueError` with the pyshacl validation report.

## Fact extraction

When `extract_memory=True` (default), every user message is sent to a separate
cheap LLM call in a background thread to extract structured facts:

```
"my name is Alice"  →  [{"subject": "user", "predicate": "name", "object": "Alice"}]
```

A heuristic gate (`_should_extract`) skips messages under 10 characters or
without first-person/entity pronouns (`I/my/we/our/this/the`).

## File layout

```
memory/{workspace_id}/
  long_term.ttl         # persistent long-term RDF graph
  threads/
    {thread_id}.ttl     # per-thread short-term graphs
```
