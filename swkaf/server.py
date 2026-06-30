"""
swkaf.server
============
FastAPI server that exposes SWKAF agents over HTTP.

Inspired by LangGraph's deployment model — a ``swkaf.json`` config file
declares agents, tools, and models; the server spins up a REST / SSE API.

Quick start
-----------

.. code:: bash

    # 1. Create agent.py
    cat > agent.py <<EOF
    from swkaf import SWKAFAgent

    agent = SWKAFAgent(
        name="wakili",
        system_prompt="You are a helpful assistant.",
        model="gpt-4o-mini",
    )
    EOF

    # 2. Create swkaf.json
    cat > swkaf.json <<EOF
    {
      "graphs": {"wakili": "./agent.py:agent"}
    }
    EOF

    # 3. Start server
    uvicorn swkaf.server:app --port 8080

    # 4. Invoke
    curl -X POST http://localhost:8080/agents/wakili/invoke \\
      -H "Content-Type: application/json" \\
      -d '{"message": "Hello!", "workspace_id": "alice", "thread_id": "t1"}'
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, AsyncGenerator

import anyio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from .agent import SWKAFAgent
from .config import SWKAFConfig, AgentConfig
from .messages import AIMessage
from .tools import SWKAFTool, tool

logger = logging.getLogger(__name__)

# ── In-memory agent registry ───────────────────────────────────────────────
# Key: (agent_id, workspace_id) → SWKAFAgent

_registry: dict[tuple[str, str], SWKAFAgent] = {}
_config: SWKAFConfig | None = None


def _discover_tools(module_path: str) -> list[SWKAFTool]:
    """Import a Python module and return any ``@tool``-decorated functions."""
    import importlib
    import inspect

    try:
        mod = importlib.import_module(module_path)
    except ModuleNotFoundError:
        # Retry with CWD on sys.path (uvicorn child process may drop it)
        import sys
        cwd = os.getcwd()
        if cwd not in sys.path:
            sys.path.insert(0, cwd)
        try:
            mod = importlib.import_module(module_path)
        except ModuleNotFoundError:
            logger.warning("Tools module '%s' not found — continuing without it", module_path)
            return []

    found: list[SWKAFTool] = []
    for _name, obj in inspect.getmembers(mod, lambda o: isinstance(o, SWKAFTool)):
        found.append(obj)
    return found


def _import_agent_from_ref(ref: str) -> SWKAFAgent:
    """Import agent from a ``path/to/file.py:variable_name`` reference."""
    import importlib.util
    import inspect

    file_path, var_name = ref.rsplit(":", 1)
    spec = importlib.util.spec_from_file_location("_agent_module", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {file_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    obj = getattr(mod, var_name, None)
    if obj is None:
        raise ImportError(f"Variable '{var_name}' not found in {file_path}")
    if not isinstance(obj, SWKAFAgent):
        raise TypeError(f"'{var_name}' in {file_path} is not a SWKAFAgent (got {type(obj).__name__})")
    return obj


def _get_agent(
    agent_id: str,
    workspace_id: str,
    system_prompt: str | None = None,
    model: str | None = None,
) -> SWKAFAgent:
    """Return (or create) a cached agent instance.

    If ``system_prompt`` or ``model`` are provided they override the config
    values (inline agents only).  If the agent_id is not in config but these
    are supplied, a dynamic agent is created on the fly.
    """
    global _config
    if _config is None:
        raise HTTPException(500, "Config not loaded")

    cfg = _config.agents.get(agent_id)

    key = (agent_id, workspace_id)
    if key not in _registry:
        if cfg is not None and cfg.module:
            _registry[key] = _import_agent_from_ref(cfg.module)
            _registry[key].workspace_id = workspace_id
            if hasattr(_registry[key].memory, "workspace_id"):
                _registry[key].memory.workspace_id = workspace_id
        else:
            kwargs: dict[str, Any] = {
                "name": agent_id,
                "workspace_id": workspace_id,
                "system_prompt": (system_prompt or (cfg.system_prompt if cfg else "You are a helpful assistant.")),
                "model": model or (cfg.model if cfg else "gpt-4o-mini"),
                "extract_memory": True,
            }
            if cfg:
                kwargs["extract_memory"] = cfg.extract_memory
                kwargs["temperature"] = cfg.temperature
                kwargs["trim_after"] = cfg.trim_after
                if cfg.tools_module:
                    kwargs["tools"] = _discover_tools(cfg.tools_module) or None
                if cfg.provider:
                    kwargs["provider"] = cfg.provider
                if cfg.provider_base_url:
                    kwargs["provider_base_url"] = cfg.provider_base_url
            _registry[key] = SWKAFAgent(**kwargs)
    return _registry[key]


# ── Pydantic request / response models ─────────────────────────────────────


class InvokeRequest(BaseModel):
    message: str = Field("", description="User message text (or first message in a multi-turn)")
    messages: list[dict] | None = Field(None, description="Optional list of BaseMessage dicts to inject")
    workspace_id: str = Field("default", description="Workspace for memory isolation")
    thread_id: str = Field("default", description="Conversation thread ID")
    system_prompt: str | None = Field(None, description="Override system prompt (creates agent on the fly)")
    model: str | None = Field(None, description="Override model name")


class InvokeResponse(BaseModel):
    content: str
    thread_id: str
    workspace_id: str


class MemoryResponse(BaseModel):
    facts: list[dict]
    preferences: dict


# ── FastAPI app ─────────────────────────────────────────────────────────────

app = FastAPI(
    title="SWKAF Agent API",
    description="Semantic Web Knowledge Agent Framework — REST/SSE API",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ───────────────────────────────────────────────────────────────


@app.on_event("startup")
async def _load_config() -> None:
    global _config
    if _config is not None:
        return  # already loaded via CLI
    cfg_path = Path(os.environ.get("SWKAF_CONFIG", "swkaf.json"))
    if not cfg_path.exists():
        logger.warning("No %s found — running without agents", cfg_path)
        _config = SWKAFConfig([])
        return
    _config = SWKAFConfig.load(cfg_path)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


@app.get("/agents")
async def list_agents() -> list[dict]:
    if _config is None:
        raise HTTPException(500, "Config not loaded")
    return [
        {
            "agent_id": c.agent_id,
            "model": c.model,
            "tools_module": c.tools_module,
            "extract_memory": c.extract_memory,
        }
        for c in _config.agents.values()
    ]


# ── Invoke (synchronous) ────────────────────────────────────────────────────


@app.post("/agents/{agent_id}/invoke", response_model=InvokeResponse)
async def invoke_agent(agent_id: str, body: InvokeRequest) -> InvokeResponse:
    agent = _get_agent(agent_id, body.workspace_id, body.system_prompt, body.model)

    # If messages are provided, convert them to BaseMessage objects
    msg: str | list = body.message
    if body.messages:
        from .messages import BaseMessage
        msgs = [BaseMessage.from_openai_dict(m) for m in body.messages]
        msg = msgs

    content = agent.invoke(body.thread_id, msg)

    return InvokeResponse(
        content=content,
        thread_id=body.thread_id,
        workspace_id=body.workspace_id,
    )


# ── Stream (SSE) ────────────────────────────────────────────────────────────


class StreamRequest(BaseModel):
    message: str = Field("")
    messages: list[dict] | None = None
    workspace_id: str = Field("default")
    thread_id: str = Field("default")
    system_prompt: str | None = Field(None, description="Override system prompt (creates agent on the fly)")
    model: str | None = Field(None, description="Override model name")
    record_user: bool = Field(True, description="Record user message as a new turn; False for rerun (updates in-place)")


@app.post("/agents/{agent_id}/stream")
async def stream_agent(agent_id: str, body: StreamRequest):
    agent = _get_agent(agent_id, body.workspace_id, body.system_prompt, body.model)

    msg: str | list = body.message
    if body.messages:
        from .messages import BaseMessage
        msgs = [BaseMessage.from_openai_dict(m) for m in body.messages]
        msg = msgs

    async def event_generator() -> AsyncGenerator[dict, None]:
        queue: anyio.Event = anyio.Event()
        items: list[dict | None] = []
        done = False

        def on_tool_start(name: str, args: dict) -> None:
            items.append({"event": "tool", "data": json.dumps({"type": "tool_start", "name": name, "args": args})})
            queue.set()

        def on_tool_end(name: str, args: dict, result: str) -> None:
            items.append({"event": "tool", "data": json.dumps({"type": "tool_end", "name": name, "args": args, "result": result})})
            queue.set()

        def run() -> None:
            nonlocal done
            for token in agent.invoke_stream(
                body.thread_id,
                msg,
                on_tool_start=on_tool_start,
                on_tool_end=on_tool_end,
                record_user=body.record_user,
            ):
                items.append({"event": "token", "data": json.dumps({"content": token})})
                queue.set()
            done = True
            queue.set()

        # Start the blocking generator in a thread
        async with anyio.create_task_group() as tg:
            tg.start_soon(anyio.to_thread.run_sync, run)

            while not done or items:
                await queue.wait()
                queue = anyio.Event()  # reset for next round

                while items:
                    yield items.pop(0)

        # Final done event
        yield {"event": "done", "data": json.dumps({"content": ""})}

    return EventSourceResponse(event_generator())


# ── Memory ──────────────────────────────────────────────────────────────────


@app.get("/agents/{agent_id}/memory", response_model=MemoryResponse)
async def get_memory(agent_id: str, workspace_id: str = "default") -> MemoryResponse:
    agent = _get_agent(agent_id, workspace_id)
    return MemoryResponse(
        facts=agent.memory.get_facts(),
        preferences=agent.memory.get_preferences(namespace="user"),
    )


@app.get("/agents/{agent_id}/memory/turtle")
async def get_memory_turtle(
    agent_id: str,
    workspace_id: str = "default",
    thread_id: str = "default",
) -> dict:
    agent = _get_agent(agent_id, workspace_id)
    scoped = f"{agent.workspace_id}__{thread_id}"
    return {
        "long_term": agent.memory.dump_long_term_turtle(),
        "thread": agent.memory.dump_thread_turtle(scoped),
    }


@app.get("/agents/{agent_id}/memory/triples")
async def get_memory_triples(
    agent_id: str,
    workspace_id: str = "default",
    thread_id: str = "default",
) -> list[dict]:
    agent = _get_agent(agent_id, workspace_id)
    scoped = f"{agent.workspace_id}__{thread_id}"
    return agent.memory.dump_memory_triples(scoped)


class DeleteThreadRequest(BaseModel):
    workspace_id: str = Field("default")
    thread_id: str = Field("default")


@app.post("/agents/{agent_id}/thread/delete")
async def delete_thread(agent_id: str, body: DeleteThreadRequest) -> dict:
    agent = _get_agent(agent_id, body.workspace_id)
    agent.memory.delete_thread(f"{agent.workspace_id}__{body.thread_id}")
    return {"status": "ok"}


# ── History ─────────────────────────────────────────────────────────────────


@app.get("/agents/{agent_id}/history")
async def get_history(
    agent_id: str,
    workspace_id: str = "default",
    thread_id: str = "default",
) -> list[dict]:
    agent = _get_agent(agent_id, workspace_id)
    scoped_id = f"{agent.workspace_id}__{thread_id}"
    history = agent.memory.get_full_history(scoped_id)
    result = []
    for m in history:
        d = m.to_openai_dict()
        if m.metadata:
            d["tool_name"] = m.metadata.get("tool_name", "")
            d["tool_args"] = m.metadata.get("tool_args", {})
            d["tool_result"] = m.metadata.get("tool_result", "")
        result.append(d)
    return result


class InjectRequest(BaseModel):
    workspace_id: str = Field("default")
    thread_id: str = Field("default")
    content: str = Field(..., description="Assistant message text to inject")


@app.post("/agents/{agent_id}/inject")
async def inject_assistant(agent_id: str, body: InjectRequest) -> dict:
    """Inject an assistant turn into the thread graph (no LLM call)."""
    agent = _get_agent(agent_id, body.workspace_id)
    scoped_id = f"{agent.workspace_id}__{body.thread_id}"
    agent.memory.record_message(
        scoped_id,
        AIMessage(body.content),
    )
    return {"status": "ok"}


# ── CLI entry point ─────────────────────────────────────────────────────────


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="swkaf",
        description="SWKAF API server — start with ``swkaf dev``",
    )
    parser.add_argument("command", nargs="?", choices=["dev"], help="Start the development server")
    parser.add_argument("--config", default="swkaf.json", help="Path to swkaf.json")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--reload", action="store_true", help="Auto-reload on file changes")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    # Pre-load config so the server starts with it
    global _config
    _config = SWKAFConfig.load(args.config)
    os.environ["SWKAF_CONFIG"] = str(Path(args.config).resolve())

    import uvicorn
    uvicorn.run(
        "swkaf.server:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )


if __name__ == "__main__":
    main()
