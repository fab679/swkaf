# Tools

Tools are Python functions decorated with `@tool` that an agent can call
during conversation.  They are exposed to the LLM as OpenAI-compatible
function schemas.

## Defining tools

```python
from swkaf import tool

@tool(description="Get weather for a city")
def get_weather(city: str) -> str:
    return f"25°C and sunny in {city}"
```

The function's signature is automatically converted to a JSON Schema.  Only
public parameters are included — a `memory` parameter is detected and
injected at call time but hidden from the LLM schema.

## Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `description` | `""` | LLM-facing description of what the tool does |
| `public` | `True` | When `False`, hidden from the LLM entirely |
| `stream` | `True` | When `False`, tool execution is not printed in chat |
| `parallel_strategies` | `None` | Optional list of alternate arg dicts to try in parallel |

## Parallel strategies

A tool can declare alternate argument configurations to try concurrently:

```python
@tool(description="Search the web", parallel_strategies=[
    {"query": "site:example.com {query}"},
    {"query": "{query} -site:example.com"},
])
def web_search(query: str) -> str:
    ...
```

All strategies run concurrently via `ThreadPoolExecutor`.  Results are scored:
errors are penalised; the longest non-error result wins.

## Memory-aware tools

Tools that declare `memory` in their signature receive the agent's
`MemoryManager` automatically:

```python
@tool(description="Remember user info")
def remember(subject: str, predicate: str, object: str, memory=None) -> str:
    if memory:
        memory.store_fact(subject, predicate, object)
    return f"Stored: {subject} {predicate} {object}"
```

## Tool registry

`ToolRegistry` holds all tools and dispatches calls by name:

- `register(*tools)` — add tools to the registry
- `schemas(public_only=True)` — return OpenAI-compatible schema dicts
- `call(name, args, memory)` — execute a tool by name
- `call_parallel(name, primary_args, memory)` — execute with parallel
  strategies

## Built-in tools

Every `SWKAFAgent` has two built-in tools registered automatically:

- **`query_memory(subject, predicate)`** — retrieves stored facts and
  preferences about the user
- **`query_memory_sparql(sparql)`** — executes a SPARQL query against the
  reasoned long-term memory view

Both are non-streaming (`stream=False`) and registered during
`SWKAFAgent.__init__`.
