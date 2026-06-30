# Agent (SWKAFAgent)

The central agent class that orchestrates tools, memory, and LLM calls.

## Constructor

```python
agent = SWKAFAgent(
    name="Wakili",
    workspace_id="alice",
    system_prompt="You are Wakili, a helpful assistant.",
    model="gpt-4o-mini",
    provider="openai",
    provider_base_url=None,
    tools=[get_weather],
    long_term_path="memory/{workspace_id}/long_term.ttl",
    api_key=None,
    backend=None,
    extract_memory=True,
    extract_model=None,
    extraction_prompt=None,
    trim_after=40,
    temperature=0.3,
    tool_retry_limit=1,
)
```

### Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `name` | `"SWKAFAgent"` | Human-readable name |
| `workspace_id` | `"default"` | Isolates memory per user/team/project. `"default"` uses a random ID and temp files (ephemeral). |
| `system_prompt` | `"You are a helpful assistant."` | Static system instruction |
| `model` | `"gpt-4o-mini"` | Model string (provider-specific) |
| `provider` | `"openai"` | `"openai"`, `"anthropic"`, or `"ollama"` |
| `provider_base_url` | `None` | Base URL override (e.g. `http://localhost:11434/v1` for Ollama) |
| `tools` | `None` | List of `SWKAFTool` instances created with `@tool` |
| `long_term_path` | `"memory/{workspace_id}/long_term.ttl"` | Template with `{workspace_id}` placeholder |
| `api_key` | `None` | Falls back to env var (`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`) |
| `backend` | `None` | Direct `LLMBackend` instance (bypasses provider selection) |
| `extract_memory` | `True` | Silently extract facts from user messages |
| `extract_model` | `None` | Model for extraction (defaults to main model) |
| `extraction_prompt` | `None` | Custom extraction prompt; auto-generated from system prompt if omitted |
| `trim_after` | `40` | Max tokens to keep in short-term history (0 = never trim) |
| `temperature` | `0.3` | LLM sampling temperature |
| `tool_retry_limit` | `1` | Number of retries on tool error |

## Invocation

### Synchronous

```python
reply = agent.invoke("thread-1", "What is the weather in Nairobi?")
```

### Streaming

```python
for token in agent.invoke_stream("thread-1", "What is the weather in Nairobi?"):
    print(token, end="")
```

### Callbacks

Both `invoke` and `invoke_stream` accept callbacks for tool execution:

```python
agent.invoke(
    "thread-1",
    "What's the weather?",
    on_tool_start=lambda name, args: print(f"⚡ {name}"),
    on_tool_end=lambda name, args, result: print(f"→ {result[:80]}"),
)
```

## Fact extraction

When `extract_memory=True`, every user message is sent to a cheap LLM call
in a background `ThreadPoolExecutor` thread.  The extraction prompt is
auto-tuned based on keywords in the system prompt (coding, research, personal,
business, devops).

A heuristic gate (`_should_extract`) skips messages under 10 characters or
without entity pronouns to avoid unnecessary API calls.

## Tool loop

The agent executes up to `_MAX_TOOL_ROUNDS` (10) rounds of LLM → tool →
LLM cycles.  Tool calls within a single round execute **concurrently** via
`ThreadPoolExecutor`.  On error, the agent rewinds and retries up to
`tool_retry_limit` times with an error message injected as user context.

## History trimming

`trim_history(thread_id, max_tokens=4000)` drops oldest turns (after the first)
to fit within the token budget.  Token count is estimated as
`len(content) // 4` (no tokenizer dependency).

## Inspection helpers

- `remember_fact(subject, predicate, object, confidence=1.0)` — manually
  assert a fact
- `remember_preference(key, value, namespace="user")` — manually assert
  a preference
- `dump_short_term(thread_id)` — Turtle serialization of a thread
- `dump_long_term()` — Turtle serialization of long-term memory
- `stats()` — agent and memory statistics
