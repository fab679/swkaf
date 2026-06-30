# SWKAF — Semantic Web Knowledge Agent Framework

Build AI agents whose memory is stored as **RDF/OWL** rather than plain
JSON or SQL.  Every fact, preference, and conversation turn lives in a
Turtle file, queryable with SPARQL, validated with SHACL, and reasoned
over with OWL 2 RL.

## Features

- **RDF/OWL two-tier memory** — short-term per-thread graphs + persistent
  long-term Turtle file, linked by a shared OWL ontology
- **Pluggable LLM backends** — OpenAI, Anthropic Claude, or Ollama local
  models through a single API (`swkaf.llm.create_backend`)
- **OWL-RL reasoned views** — `RDFS_OWLRL_Semantics` closure materialises
  subclass, domain/range, functional property, and other inferences before
  every SPARQL query
- **SHACL validation** — every fact and preference is validated against
  SHACL shapes on write
- **Entity resolution** — facts are automatically linked to named entities
  via `mem:refersToEntity`
- **Concurrent fact extraction** — background LLM calls extract structured
  facts from user messages without blocking the main response
- **Parallel tool execution** — all tool calls in one LLM turn run
  concurrently via `ThreadPoolExecutor`
- **Error retry loop** — automatic retry with tool error context
- **Streaming** — SSE server-sent events and generator-based token streaming
- **FastAPI server** — REST + SSE endpoints, `swkaf.json` config with inline
  and module-referenced agents
- **99 tests, all passing**

## Getting started

### Clone & install

```bash
git clone https://github.com/anomalyco/swkaf.git
cd swkaf
python -m venv .venv
source .venv/bin/activate
pip install -e ".[test]"
```

### Set up an LLM provider

```bash
# OpenAI
export OPENAI_API_KEY=sk-...

# or Anthropic
export ANTHROPIC_API_KEY=sk-ant-...

# or none (uses Ollama locally — no API key needed)
```

### Run the example

```bash
python example.py
```

### Or use it in code

```python
from swkaf import SWKAFAgent, tool

@tool(description="Get weather for a city")
def get_weather(city: str) -> str:
    return f"25°C and sunny in {city}"

agent = SWKAFAgent(
    name="Wakili",
    system_prompt="You are Wakili, a helpful assistant.",
    tools=[get_weather],
)

reply = agent.invoke("thread-1", "What is the weather in Nairobi?")
print(reply)
```

## Documentation

| Topic | File |
|-------|------|
| Architecture & design | [docs/architecture.md](docs/architecture.md) |
| Agent (`SWKAFAgent`) | [docs/agent.md](docs/agent.md) |
| Memory (RDF/OWL two-tier) | [docs/memory.md](docs/memory.md) |
| LLM backends | [docs/llm_backends.md](docs/llm_backends.md) |
| Tools (`@tool` decorator) | [docs/tools.md](docs/tools.md) |
| Messages & content blocks | [docs/messages.md](docs/messages.md) |
| FastAPI server | [docs/server.md](docs/server.md) |
| OWL ontology | [docs/ontology.md](docs/ontology.md) |
| Configuration (`swkaf.json`) | [docs/config.md](docs/config.md) |

## Provider support

```python
# OpenAI (default)
agent = SWKAFAgent(provider="openai", model="gpt-4o-mini")

# Anthropic Claude
agent = SWKAFAgent(provider="anthropic", model="claude-sonnet-4-20250514")

# Ollama (local)
agent = SWKAFAgent(provider="ollama", model="llama3.2",
                   provider_base_url="http://localhost:11434/v1")
```

## Non-streaming variant

```python
reply = agent.invoke("thread-1", "What is the weather in Nairobi?")
print(reply)
```

## Streaming variant

```python
for token in agent.invoke_stream("thread-1", "What is the weather in Nairobi?"):
    print(token, end="", flush=True)
```

## Chat CLI

```bash
python chat.py                          # ephemeral session
python chat.py --workspace alice        # persistent memory
python chat.py --provider anthropic     # Anthropic Claude
python chat.py --provider ollama        # Local Ollama
```

Type `/memory` to see stored facts, `/tools` to list tools, `/bye` to exit.

## Server

```bash
swkaf dev --port 8080
curl -X POST http://localhost:8080/agents/wakili/invoke \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "workspace_id": "alice", "thread_id": "t1"}'
```

## Tests

```bash
pip install ".[test]"
pytest
```

## Project status

Stable, actively used.  MIT license.
