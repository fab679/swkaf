"""
swkaf.config
============
Config models and loader for ``swkaf.json``.

Supports two agent-definition styles:

**Inline** — full config in JSON (model, prompt, tools):

.. code:: json

    {
      "agents": [
        {
          "agent_id": "wakili",
          "model": "gpt-4o-mini",
          "system_prompt": "You are Wakili..."
        }
      ]
    }

**Module reference** (LangGraph-style ``graphs``) — points to a Python
file that exports a pre-built ``SWKAFAgent`` instance:

.. code:: json

    {
      "graphs": {
        "wakili": "./src/agent.py:agent"
      }
    }
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ConfigValidationError(ValueError):
    """Raised when ``swkaf.json`` has invalid structure or types."""


class AgentConfig:
    """
    Configuration for a single SWKAF agent.

    Attributes
    ----------
    agent_id:
        Unique identifier used in API routes.
    module:
        Python module reference (``"path/to/file.py:variable_name"``).
        When set, the agent is imported rather than constructed from
        the other fields.
    model:
        Model string, e.g. ``"gpt-4o-mini"``, ``"claude-sonnet-4-20250514"``
        (inline only).
    provider:
        LLM provider: ``"openai"``, ``"anthropic"``, or ``"ollama"``
        (inline only, default ``"openai"``).
    provider_base_url:
        Base URL override (e.g. for Ollama at ``"http://localhost:11434/v1"``).
    system_prompt:
        Static system instruction (inline only).
    tools_module:
        Python module path for ``@tool`` discovery (inline only).
    extract_memory:
        Whether to silently extract facts (inline only, default True).
    temperature:
        LLM sampling temperature (inline only, default 0.3).
    trim_after:
        Max turns kept in short-term memory (inline only, default 30).
    long_term_path:
        Memory file template (inline only).
    """

    def __init__(
        self,
        agent_id: str,
        module: str | None = None,
        model: str = "gpt-4o-mini",
        provider: str = "openai",
        provider_base_url: str | None = None,
        system_prompt: str = "You are a helpful assistant.",
        tools_module: str | None = None,
        extract_memory: bool = True,
        temperature: float = 0.3,
        trim_after: int = 30,
        long_term_path: str = "memory/{workspace_id}/long_term.ttl",
        tool_retry_limit: int = 1,
    ) -> None:
        self.agent_id = agent_id
        self.module = module
        self.model = model
        self.provider = provider
        self.provider_base_url = provider_base_url
        self.system_prompt = system_prompt
        self.tools_module = tools_module
        self.extract_memory = extract_memory
        self.temperature = temperature
        self.trim_after = trim_after
        self.long_term_path = long_term_path
        self.tool_retry_limit = tool_retry_limit

    @classmethod
    def from_dict(cls, d: dict) -> AgentConfig:
        if not isinstance(d, dict):
            raise ConfigValidationError("Agent config must be a dict")
        if "agent_id" not in d:
            raise ConfigValidationError("Each agent entry must have an 'agent_id' field")
        agent_id = d["agent_id"]
        if not isinstance(agent_id, str):
            raise ConfigValidationError(f"'agent_id' must be a string, got {type(agent_id).__name__}")

        module = d.get("module")
        if module is not None and not isinstance(module, str):
            raise ConfigValidationError(f"'module' for agent '{agent_id}' must be a string")

        model = d.get("model", "gpt-4o-mini")
        if not isinstance(model, str):
            raise ConfigValidationError(f"'model' for agent '{agent_id}' must be a string")

        system_prompt = d.get("system_prompt", "You are a helpful assistant.")
        if not isinstance(system_prompt, str):
            raise ConfigValidationError(f"'system_prompt' for agent '{agent_id}' must be a string")

        tools_module = d.get("tools_module")
        if tools_module is not None and not isinstance(tools_module, str):
            raise ConfigValidationError(f"'tools_module' for agent '{agent_id}' must be a string")

        extract_memory = d.get("extract_memory", True)
        if not isinstance(extract_memory, bool):
            raise ConfigValidationError(f"'extract_memory' for agent '{agent_id}' must be a boolean")

        temperature = d.get("temperature", 0.3)
        if not isinstance(temperature, (int, float)):
            raise ConfigValidationError(f"'temperature' for agent '{agent_id}' must be a number")

        provider = d.get("provider", "openai")
        if not isinstance(provider, str):
            raise ConfigValidationError(f"'provider' for agent '{agent_id}' must be a string")
        if provider not in ("openai", "anthropic", "ollama"):
            raise ConfigValidationError(f"'provider' for agent '{agent_id}' must be 'openai', 'anthropic', or 'ollama'")

        provider_base_url = d.get("provider_base_url")
        if provider_base_url is not None and not isinstance(provider_base_url, str):
            raise ConfigValidationError(f"'provider_base_url' for agent '{agent_id}' must be a string or omitted")

        return cls(
            agent_id=agent_id,
            module=module,
            model=model,
            provider=provider,
            provider_base_url=provider_base_url,
            system_prompt=system_prompt,
            tools_module=tools_module,
            extract_memory=extract_memory,
            temperature=temperature,
            trim_after=d.get("trim_after", 30),
            long_term_path=d.get("long_term_path", "memory/{workspace_id}/long_term.ttl"),
        )


class SWKAFConfig:
    """
    Top-level configuration loaded from ``swkaf.json``.

    Attributes
    ----------
    agents:
        Dict of ``agent_id → AgentConfig``.
    """

    def __init__(self, agents: dict[str, AgentConfig]) -> None:
        self.agents = agents

    @classmethod
    def load(cls, path: str | Path = "swkaf.json") -> SWKAFConfig:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Config file not found: {p}")
        raw: dict[str, Any] = json.loads(p.read_text())

        if not isinstance(raw, dict):
            raise ConfigValidationError("Top-level config must be a JSON object")

        agents: dict[str, AgentConfig] = {}

        # Inline agents list
        agents_raw = raw.get("agents", [])
        if not isinstance(agents_raw, list):
            raise ConfigValidationError("'agents' must be a list")
        for a in agents_raw:
            cfg = AgentConfig.from_dict(a)
            agents[cfg.agent_id] = cfg

        # Module-referenced graphs (LangGraph-style)
        graphs = raw.get("graphs", {})
        if not isinstance(graphs, dict):
            raise ConfigValidationError("'graphs' must be a dict mapping agent_id to module references")
        for agent_id, ref in graphs.items():
            if not isinstance(agent_id, str):
                raise ConfigValidationError("Graph keys (agent IDs) must be strings")
            if not isinstance(ref, str):
                raise ConfigValidationError(f"'graphs.{agent_id}' must be a string (module reference)")
            agents[agent_id] = AgentConfig(agent_id=agent_id, module=ref)

        logger.info("Loaded %d agent(s) from %s", len(agents), p)
        return cls(agents)
