# Configuration (swkaf.json)

The `swkaf.json` file declares agents, models, and tool modules for the
FastAPI server.  It supports two styles that can be mixed.

## File structure

```json
{
  "agents": [
    {
      "agent_id": "helper",
      "model": "gpt-4o-mini",
      "provider": "openai",
      "system_prompt": "You are a helpful assistant.",
      "tools_module": "mytools",
      "extract_memory": true,
      "temperature": 0.3,
      "trim_after": 30,
      "long_term_path": "memory/{workspace_id}/long_term.ttl"
    }
  ],
  "graphs": {
    "wakili": "./agent.py:agent"
  },
  "dependencies": ["."]
}
```

## Inline agents

Each entry in `"agents"` creates a `SWKAFAgent` from configuration fields:

| Field | Required | Default | Description |
|-------|----------|---------|-------------|
| `agent_id` | Yes | — | Unique identifier (used in API routes) |
| `model` | No | `"gpt-4o-mini"` | Model string |
| `provider` | No | `"openai"` | `"openai"`, `"anthropic"`, or `"ollama"` |
| `provider_base_url` | No | `None` | Base URL override (e.g. for Ollama) |
| `system_prompt` | No | `"You are a helpful assistant."` | System instruction |
| `tools_module` | No | `None` | Python module path for `@tool` discovery |
| `extract_memory` | No | `true` | Enable silent fact extraction |
| `temperature` | No | `0.3` | LLM sampling temperature |
| `trim_after` | No | `30` | Max turns kept in short-term memory |
| `long_term_path` | No | `"memory/{workspace_id}/long_term.ttl"` | Memory file template |

## Module-referenced agents (graphs)

The `"graphs"` map points to Python files that export pre-built `SWKAFAgent`
instances:

```json
{
  "graphs": {
    "wakili": "./path/to/file.py:variable_name"
  }
}
```

Each entry is a module reference in the format `{file_path}:{variable_name}`.
The referenced Python file should define and export a `SWKAFAgent` instance:

```python
# agent.py
from swkaf import SWKAFAgent

agent = SWKAFAgent(
    name="wakili",
    system_prompt="You are Wakili.",
    model="gpt-4o-mini",
    provider="openai",
)
```

## Validation

All configuration is validated at load time via `AgentConfig.from_dict()`:

- Type errors (e.g. `temperature` as string) raise `ConfigValidationError`
- Missing `agent_id` raises `ConfigValidationError`
- Invalid `provider` values raise `ConfigValidationError` with the list of
  valid options
- Missing files raise `FileNotFoundError`

## Provider auto-detection

The root `agent.py` and `example.py` auto-detect the provider from
environment variables:

```python
if os.environ.get("ANTHROPIC_API_KEY"):
    provider = "anthropic"
elif os.environ.get("OPENAI_API_KEY"):
    provider = "openai"
else:
    provider = "ollama"
```
