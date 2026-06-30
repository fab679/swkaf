"""
swkaf.tools
===========
Lightweight tool decorator and registry.

Usage
-----

    from swkaf.tools import tool

    @tool(description="Get the current weather for a city")
    def get_weather(city: str) -> str:
        return f"Sunny, 28°C in {city}"

    # Tools expose an OpenAI-compatible schema automatically
    print(get_weather.schema)

Tools receive an optional `memory` kwarg (a MemoryManager) if they
declare it in their signature, allowing tools to read/write RDF memory.

    @tool(description="Remember the user's name")
    def remember_name(name: str, memory=None) -> str:
        if memory:
            memory.store_fact("user", "name", name)
        return f"Got it, I'll remember your name is {name}."
"""

from __future__ import annotations

import inspect
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable

logger = logging.getLogger(__name__)

_ERROR_INDICATORS = ("[tool error",)


# ── Type → JSON Schema mapping ────────────────────────────────────────────────

_PYTHON_TO_JSON: dict[str, str] = {
    "str":   "string",
    "int":   "integer",
    "float": "number",
    "bool":  "boolean",
    "list":  "array",
    "dict":  "object",
}


def _param_schema(annotation) -> dict:
    """Convert a Python type annotation to a JSON Schema fragment."""
    if annotation is inspect.Parameter.empty:
        return {"type": "string"}
    name = getattr(annotation, "__name__", str(annotation))
    return {"type": _PYTHON_TO_JSON.get(name, "string")}


# ── SWKAFTool ─────────────────────────────────────────────────────────────────

class SWKAFTool:
    """
    Wraps a callable as an agent-callable tool.

    Attributes
    ----------
    name:
        The function name (used by the LLM).
    description:
        Human/LLM-facing description.
    schema:
        OpenAI-compatible tool schema dict.
    fn:
        The underlying callable.
    needs_memory:
        True if the function signature has a `memory` parameter.
    """

    def __init__(
        self,
        fn: Callable,
        description: str,
        *,
        public: bool = True,
        stream: bool = True,
        parallel_strategies: list[dict[str, Any]] | None = None,
    ) -> None:
        self.fn           = fn
        self.name         = fn.__name__
        self.description  = description or (fn.__doc__ or "").strip()
        self.public       = public
        self.stream       = stream
        self.needs_memory = "memory" in inspect.signature(fn).parameters
        self.schema       = self._build_schema()
        self.parallel_strategies = parallel_strategies or []

    def _build_schema(self) -> dict:
        sig    = inspect.signature(self.fn)
        props  = {}
        req    = []
        for pname, param in sig.parameters.items():
            if pname == "memory":      # hide from LLM
                continue
            props[pname] = _param_schema(param.annotation)
            if param.default is inspect.Parameter.empty:
                req.append(pname)
        return {
            "type": "function",
            "function": {
                "name":        self.name,
                "description": self.description,
                "parameters": {
                    "type":       "object",
                    "properties": props,
                    "required":   req,
                },
            },
        }

    def __call__(self, memory=None, **kwargs) -> str:
        try:
            if self.needs_memory:
                result = self.fn(memory=memory, **kwargs)
            else:
                result = self.fn(**kwargs)
            return str(result)
        except Exception as exc:
            logger.error("Tool %s failed: %s", self.name, exc)
            return f"[Tool error: {exc}]"

    def __repr__(self) -> str:  # pragma: no cover
        return f"SWKAFTool(name={self.name!r})"


# ── Decorator ─────────────────────────────────────────────────────────────────

def tool(description: str = "", *, public: bool = True, stream: bool = True, parallel_strategies: list[dict[str, Any]] | None = None):
    """
    Decorator that registers a function as a SWKAF agent tool.

    Parameters
    ----------
    description:
        Human/LLM-facing description of what the tool does.
    public:
        When True (default), the tool is exposed to the LLM.
        Set to False to hide it from the LLM entirely.
    stream:
        When True (default), tool execution is printed to the terminal.
        Set to False for background tools (e.g. memory queries).
    parallel_strategies:
        Optional list of alternate argument dicts to try in parallel.
        Each dict is passed as kwargs to the tool. The best result
        (non-error, longest) is used.

    Examples
    --------
    @tool(description="Look up the weather for a city")
    def get_weather(city: str) -> str:
        ...

    @tool(description="Store the user's name in long-term memory")
    def remember_name(name: str, memory=None) -> str:
        if memory:
            memory.store_fact("user", "name", name)
        return f"Remembered: {name}"
    """
    def decorator(fn: Callable) -> SWKAFTool:
        return SWKAFTool(fn, description or fn.__name__, public=public, stream=stream, parallel_strategies=parallel_strategies)
    return decorator


# ── ToolRegistry ──────────────────────────────────────────────────────────────

class ToolRegistry:
    """Holds a collection of SWKAFTools and dispatches calls by name."""

    def __init__(self) -> None:
        self._tools: dict[str, SWKAFTool] = {}

    def register(self, *tools: SWKAFTool) -> None:
        for t in tools:
            self._tools[t.name] = t
            logger.debug("Tool registered: %s (public=%s)", t.name, t.public)

    def schemas(self, *, public_only: bool = False) -> list[dict]:
        """
        Return OpenAI-compatible tool schemas.

        Parameters
        ----------
        public_only:
            When True, only return schemas for public tools.
        """
        tools = self._tools.values()
        if public_only:
            tools = (t for t in tools if t.public)
        return [t.schema for t in tools]

    def get(self, name: str) -> SWKAFTool | None:
        """Look up a tool by name."""
        return self._tools.get(name)

    def call(self, name: str, args: dict, memory=None) -> str:
        """Dispatch a tool call by name and return its string output."""
        t = self._tools.get(name)
        if t is None:
            return f"[Unknown tool: {name}]"
        logger.debug("Calling tool %s with args %s", name, args)
        return t(memory=memory, **args)

    def call_parallel(self, name: str, primary_args: dict, memory=None) -> str:
        """Run a tool with all parallel strategies concurrently and return the best result."""
        t = self._tools.get(name)
        if t is None:
            return f"[Unknown tool: {name}]"
        if not t.parallel_strategies:
            return t(memory=memory, **primary_args)

        strategies = [primary_args, *t.parallel_strategies]
        with ThreadPoolExecutor(max_workers=len(strategies)) as pool:
            future_map = {
                pool.submit(t, memory=memory, **s): (i, s)
                for i, s in enumerate(strategies)
            }
            results: list[tuple[int, str]] = []
            for future in as_completed(future_map):
                i, s = future_map[future]
                try:
                    result = future.result()
                    results.append((i, result))
                except Exception as exc:
                    results.append((i, f"[Tool error: {exc}]"))

        results.sort(key=lambda x: x[0])  # stable order
        scored = [(self._score_result(r), r) for _, r in results]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    @staticmethod
    def _score_result(result: str) -> float:
        """Score a tool result: penalise errors, prefer longer useful output."""
        lower = result.lower()
        for indicator in _ERROR_INDICATORS:
            if indicator in lower:
                return -len(result)
        return float(len(result))

    def __contains__(self, name: str) -> bool:
        return name in self._tools

    def __repr__(self) -> str:  # pragma: no cover
        return f"ToolRegistry({list(self._tools.keys())})"
