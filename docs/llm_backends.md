# LLM Backends

SWKAF provides an **abstract LLM backend** (`LLMBackend` ABC) with three
concrete implementations:

| Backend | Provider | Default Model | Env Var |
|---------|----------|---------------|---------|
| `OpenAIBackend` | OpenAI | `gpt-4o-mini` | `OPENAI_API_KEY` |
| `AnthropicBackend` | Anthropic | `claude-sonnet-4-20250514` | `ANTHROPIC_API_KEY` |
| `OllamaBackend` | Ollama (local) | `llama3.2` | — (uses `ollama` as key) |

## Common API

All backends normalize I/O to an **OpenAI-style dict format**:

```python
# Non-streaming
response = backend.invoke(messages=[...], tools=[...], temperature=0.3)
# → {"choices": [{"message": {"role": "assistant", "content": "...", "tool_calls": [...]}}]}

# Streaming
for chunk in backend.invoke_stream(messages=[...], tools=[...]):
    # → {"choices": [{"delta": {"content": "...", "tool_calls": [...]}}]}
```

## Provider selection

Use the `create_backend()` factory:

```python
from swkaf import create_backend

backend = create_backend(provider="openai", model="gpt-4o-mini", api_key="sk-...")
agent = SWKAFAgent(backend=backend)

# Or pass provider directly to the agent:
agent = SWKAFAgent(provider="anthropic", model="claude-sonnet-4-20250514")
```

The factory filters constructor kwargs by `inspect.signature`, so `base_url`
is silently ignored by `AnthropicBackend` and used by `OpenAIBackend`/`OllamaBackend`.

## Anthropic specifics

The `AnthropicBackend` converts OpenAI-format messages to Anthropic's API:

- **System prompt** → separate `system` parameter
- **Tool calls** → `content` blocks with `type: "tool_use"`
- **Tool results** → `content` blocks with `type: "tool_result"` wrapped in
  `user` role
- **Streaming** — tool calls are yielded in a single delta (from
  `content_block_start`), not streamed piecewise.  The agent's `+=`
  accumulation handles this correctly.

## Ollama specifics

`OllamaBackend` extends `OpenAIBackend` with a default `base_url` of
`http://localhost:11434/v1` (the Ollama OpenAI-compatible endpoint).  It uses
`"ollama"` as the API key (required by the OpenAI SDK but not checked by
Ollama).

## Lazy client construction

All backends construct their SDK client lazily on the first network call,
not during `__init__`.  This enables agent construction without any API key
for offline inspection or testing.
