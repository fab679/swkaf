from __future__ import annotations

import json
import pytest
from pathlib import Path
from swkaf.config import AgentConfig, SWKAFConfig


class TestAgentConfig:
    def test_default_construction(self):
        cfg = AgentConfig(agent_id="test")
        assert cfg.agent_id == "test"
        assert cfg.model == "gpt-4o-mini"
        assert cfg.system_prompt == "You are a helpful assistant."
        assert cfg.tools_module is None
        assert cfg.extract_memory is True
        assert cfg.temperature == 0.3
        assert cfg.trim_after == 30
        assert cfg.tool_retry_limit == 1

    def test_module_reference(self):
        cfg = AgentConfig(agent_id="test", module="./agent.py:agent")
        assert cfg.module == "./agent.py:agent"

    def test_custom_temperature(self):
        cfg = AgentConfig(agent_id="test", temperature=0.7)
        assert cfg.temperature == 0.7

    def test_from_dict_full(self):
        d = {
            "agent_id": "wakili",
            "model": "gpt-4o",
            "system_prompt": "You are Wakili",
            "tools_module": "mytools.py",
            "extract_memory": False,
            "temperature": 0.5,
            "trim_after": 50,
            "long_term_path": "custom/{workspace_id}.ttl",
        }
        cfg = AgentConfig.from_dict(d)
        assert cfg.agent_id == "wakili"
        assert cfg.model == "gpt-4o"
        assert cfg.system_prompt == "You are Wakili"
        assert cfg.tools_module == "mytools.py"
        assert cfg.extract_memory is False
        assert cfg.temperature == 0.5
        assert cfg.trim_after == 50
        assert cfg.long_term_path == "custom/{workspace_id}.ttl"

    def test_from_dict_minimal(self):
        d = {"agent_id": "minimal"}
        cfg = AgentConfig.from_dict(d)
        assert cfg.agent_id == "minimal"
        assert cfg.model == "gpt-4o-mini"


class TestSWKAFConfig:
    def test_load_inline_agents(self, tmp_path):
        cfg_file = tmp_path / "swkaf.json"
        cfg_file.write_text(json.dumps({
            "agents": [
                {"agent_id": "a1", "model": "gpt-4o-mini", "system_prompt": "You are A1"},
                {"agent_id": "a2"},
            ]
        }))
        config = SWKAFConfig.load(str(cfg_file))
        assert len(config.agents) == 2
        assert "a1" in config.agents
        assert config.agents["a1"].model == "gpt-4o-mini"
        assert config.agents["a2"].agent_id == "a2"

    def test_load_graphs(self, tmp_path):
        cfg_file = tmp_path / "swkaf.json"
        cfg_file.write_text(json.dumps({
            "graphs": {
                "wakili": "./agent.py:agent",
                "juma": "./juma.py:agent",
            }
        }))
        config = SWKAFConfig.load(str(cfg_file))
        assert len(config.agents) == 2
        assert config.agents["wakili"].module == "./agent.py:agent"
        assert config.agents["juma"].module == "./juma.py:agent"

    def test_load_combined(self, tmp_path):
        cfg_file = tmp_path / "swkaf.json"
        cfg_file.write_text(json.dumps({
            "agents": [{"agent_id": "inline1", "model": "gpt-4o"}],
            "graphs": {"graph1": "./g.py:agent"},
        }))
        config = SWKAFConfig.load(str(cfg_file))
        assert len(config.agents) == 2

    def test_load_file_not_found(self):
        with pytest.raises(FileNotFoundError):
            SWKAFConfig.load("/nonexistent/path/swkaf.json")
