# Architecture

SWKAF is a lightweight Python framework for building AI agents whose memory is
stored as **RDF/OWL** (Turtle) rather than plain JSON or SQL.

## Design philosophy

- **Semantic web by default** — every fact, preference, and conversation turn
  is stored as RDF triples, enabling SPARQL querying, OWL-RL reasoning, and
  SHACL validation across all agent memory.
- **Provider-agnostic LLM layer** — a single backend abstraction (see
  [LLM Backends](llm_backends.md)) supports OpenAI, Anthropic Claude, and
  Ollama local models via the same agent API.
- **Concurrent by design** — fact extraction runs in a background thread pool;
  tool calls within a single LLM turn execute in parallel.
- **Minimal dependencies** — no LangChain, no vector DB, no orchestration
  framework.  Just rdflib, your LLM SDK of choice, and a few small libraries.

## Core components

```
┌──────────────────────────────────────────────────────────────┐
│                         SWKAFAgent                            │
│                                                               │
│  ┌──────────────┐     ┌──────────────────────────────────┐   │
│  │ ToolRegistry  │     │         MemoryManager             │   │
│  │              │     │  ┌──────────────┬──────────────┐  │   │
│  │  @tool fn_a  │     │  │ Short-term   │ Long-term    │  │   │
│  │  @tool fn_b  │     │  │ (per-thread  │ (persistent  │  │   │
│  │              │     │  │  RDF graph)  │ Turtle file) │  │   │
│  └──────────────┘     │  └──────────────┴──────────────┘  │   │
│                       └──────────────────────────────────┘   │
│                                                               │
│  ┌───────────────────────────────────────────────────────┐   │
│  │ LLM Backend (OpenAI / Anthropic / Ollama)             │   │
│  └───────────────────────────────────────────────────────┘   │
└──────────────────────────────────────────────────────────────┘
```

## How `invoke()` works

1. **Fact extraction** (background thread) — the user message is sent to a
   separate cheap LLM call that returns JSON facts (`[{"subject": "user",
   "predicate": "name", "object": "Alice"}]`).  These are stored in long-term
   RDF memory concurrently with the main response generation.
2. **Record turn** — the user message is appended to the thread's short-term
   RDF graph (a named graph in an rdflib `Dataset`).
3. **Build context** — the system prompt is constructed.  Long-term facts
   and preferences are injected.
4. **LLM call** — the message history is sent to the configured LLM backend
   (OpenAI, Anthropic, or Ollama), along with public tool schemas.
5. **Tool loop** — if the LLM requests tool calls, they execute concurrently.
   Results are fed back as tool messages; the LLM may make further calls.
   Error retries happen automatically (configurable via `tool_retry_limit`).
6. **Record reply** — the assistant's final reply is appended to the thread
   graph.
7. **Trim** — if configured, the short-term history is trimmed to stay within
   a token budget (estimated as `len(content) // 4`).

## Key files

| File | Purpose |
|------|---------|
| `swkaf/__init__.py` | Public API surface, re-exports all user-facing classes |
| `swkaf/agent.py` | `SWKAFAgent` — the central agent class |
| `swkaf/memory.py` | `MemoryManager` — two-tier RDF memory |
| `swkaf/llm.py` | `LLMBackend` ABC + `OpenAIBackend`, `AnthropicBackend`, `OllamaBackend` |
| `swkaf/tools.py` | `@tool` decorator, `SWKAFTool`, `ToolRegistry` |
| `swkaf/ontology.py` | OWL vocabulary (classes, properties, bootstrap) |
| `swkaf/shapes.py` | SHACL shape definitions for facts and preferences |
| `swkaf/config.py` | `swkaf.json` loading and validation |
| `swkaf/messages.py` | Typed message classes (`HumanMessage`, `AIMessage`, etc.) |
| `swkaf/server.py` | FastAPI/SSE server for HTTP access |
