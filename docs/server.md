# Server (FastAPI)

SWKAF includes a FastAPI server that exposes agents over HTTP REST and
Server-Sent Events (SSE).  Inspired by LangGraph's deployment model.

## Quick start

```bash
# 1. Create an agent.py that exports a SWKAFAgent instance
# 2. Create swkaf.json
# 3. Start the server
uvicorn swkaf.server:app --port 8080

# 4. Invoke
curl -X POST http://localhost:8080/agents/wakili/invoke \
  -H "Content-Type: application/json" \
  -d '{"message": "Hello!", "workspace_id": "alice", "thread_id": "t1"}'
```

## Configuration (`swkaf.json`)

Two styles are supported:

### Inline agents

```json
{
  "agents": [
    {
      "agent_id": "wakili",
      "model": "gpt-4o-mini",
      "provider": "openai",
      "system_prompt": "You are Wakili, a helpful assistant.",
      "tools_module": "mytools",
      "extract_memory": true,
      "temperature": 0.3
    }
  ]
}
```

### Module-referenced agents (LangGraph-style "graphs")

```json
{
  "graphs": {
    "wakili": "./agent.py:agent"
  }
}
```

Both styles can be combined.  Configuration is validated at load time via
`AgentConfig.from_dict()` — type errors and missing required fields raise
`ConfigValidationError` with clear messages.

## Endpoints

### `POST /agents/{agent_id}/invoke`

Synchronous invocation.  Request body:

```json
{
  "message": "What's the weather?",
  "workspace_id": "alice",
  "thread_id": "t1",
  "system_prompt": null,
  "model": null
}
```

Returns `{ "content": "...", "thread_id": "...", "workspace_id": "..." }`.

### `POST /agents/{agent_id}/stream`

Server-Sent Events streaming.  Same request body format.  Yields events:

- `event: token` — `data: {"content": "..."}` for each LLM token
- `event: tool` — `data: {"type": "tool_start", "name": "...", "args": {...}}`
  or `{"type": "tool_end", "name": "...", "args": {...}, "result": "..."}`

### `GET /agents/{agent_id}/memory`

Returns stored facts and preferences as JSON.

### `GET /agent/{agent_id}/memory/turtle`

Returns raw Turtle serialization of long-term and thread graphs.

### `GET /agents/{agent_id}/history`

Returns full conversation history including tool metadata.

### `POST /agents/{agent_id}/thread/delete`

Delete a thread and its Turtle file from disk.

### `POST /agents/{agent_id}/inject`

Inject an assistant turn into the thread graph without calling the LLM.

## CLI

```bash
# Start development server
swkaf dev

# With options
swkaf dev --config swkaf.json --host 0.0.0.0 --port 8080 --reload
```
