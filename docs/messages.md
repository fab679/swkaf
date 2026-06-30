# Messages

Typed message classes inspired by LangChain's message model, with support for
multimodal content blocks and round-trip serialization through the OpenAI
chat-completions dict format.

## Message types

| Class | Role | Purpose |
|-------|------|---------|
| `SystemMessage` | `system` | System prompt / instructions |
| `HumanMessage` | `user` | User input |
| `AIMessage` | `assistant` | Model-generated reply (may carry `tool_calls`) |
| `ToolMessage` | `tool` | Tool execution result (matching a tool call by `tool_call_id`) |

## Content blocks

Messages can carry either a plain string or a list of typed content blocks:

- **`TextContent`** — plain text
- **`ImageContent`** — image via URL, base64, or provider file ID
- **`AudioContent`** — audio via base64
- **`VideoContent`** — video via URL or file ID
- **`FileContent`** — generic file (PDF, document, etc.)

```python
from swkaf import HumanMessage, TextContent, ImageContent

msg = HumanMessage([
    TextContent("What's in this image?"),
    ImageContent(url="https://example.com/photo.jpg"),
])

# Serialize to OpenAI dict format
d = msg.to_openai_dict()
# → {"role": "user", "content": [{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "..."}}]}
```

## Serialization

- `to_openai_dict()` — convert to an OpenAI-compatible message dict
- `from_openai_dict(d)` — create a message from an OpenAI response dict (auto-detects
  subclass by role)

Serialization handles both plain strings and content-block lists transparently.
Content-block lists are serialised as JSON in the RDF graph; strings are stored
directly.
