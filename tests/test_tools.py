from __future__ import annotations

import pytest
from swkaf.tools import SWKAFTool, ToolRegistry, tool


class TestSWKAFTool:
    def test_basic_construction(self, sample_tool):
        assert sample_tool.name == "get_weather"
        assert sample_tool.description == "Get weather for a city"
        assert sample_tool.public is True
        assert sample_tool.stream is True
        assert sample_tool.needs_memory is False

    def test_schema_generation(self, sample_tool):
        schema = sample_tool.schema
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "get_weather"
        assert "city" in schema["function"]["parameters"]["properties"]
        assert schema["function"]["parameters"]["required"] == ["city"]

    def test_schema_skips_memory_param(self):
        def tool_fn(name: str, memory=None) -> str:
            return f"hello {name}"
        t = SWKAFTool(tool_fn, "test")
        schema = t.schema
        assert "memory" not in schema["function"]["parameters"]["properties"]
        assert t.needs_memory is True

    def test_schema_optional_param_is_not_required(self):
        def tool_fn(name: str, age: int = 0) -> str:
            return f"{name} is {age}"
        t = SWKAFTool(tool_fn, "test")
        assert "name" in t.schema["function"]["parameters"]["required"]
        assert "age" not in t.schema["function"]["parameters"]["required"]

    def test_call_returns_string(self, sample_tool):
        result = sample_tool(city="Nairobi")
        assert result == "Sunny, 25°C in Nairobi"

    def test_call_with_memory_injection(self):
        def remember(name: str, memory=None) -> str:
            if memory:
                return f"stored {name}"
            return f"no memory {name}"
        t = SWKAFTool(remember, "test")
        result = t(name="Alice")
        assert result == "no memory Alice"

    def test_call_error_returns_error_string(self):
        def broken() -> str:
            raise ValueError("kaboom")
        t = SWKAFTool(broken, "broken")
        result = t()
        assert "Tool error" in result
        assert "kaboom" in result

    def test_parallel_strategies_are_stored(self):
        strategies = [{"city": "Nairobi"}, {"city": "Mombasa"}]
        t = SWKAFTool(lambda city: f"Weather in {city}", "test", parallel_strategies=strategies)
        assert t.parallel_strategies == strategies


class TestToolDecorator:
    def test_decorator_basic(self):
        @tool(description="greet someone")
        def greet(name: str) -> str:
            return f"Hello {name}"
        assert isinstance(greet, SWKAFTool)
        assert greet.name == "greet"
        assert greet.description == "greet someone"

    def test_decorator_defaults(self):
        @tool()
        def greet(name: str) -> str:
            return f"Hello {name}"
        assert greet.public is True
        assert greet.stream is True

    def test_decorator_non_public(self):
        @tool(description="hidden", public=False)
        def hidden_fn() -> str:
            return "secret"
        assert hidden_fn.public is False


class TestToolRegistry:
    def test_register_and_get(self, sample_tool):
        reg = ToolRegistry()
        reg.register(sample_tool)
        assert reg.get("get_weather") is sample_tool

    def test_get_unknown(self):
        reg = ToolRegistry()
        assert reg.get("nope") is None

    def test_call_returns_result(self, sample_tool):
        reg = ToolRegistry()
        reg.register(sample_tool)
        result = reg.call("get_weather", {"city": "Nairobi"})
        assert result == "Sunny, 25°C in Nairobi"

    def test_call_unknown_tool(self):
        reg = ToolRegistry()
        result = reg.call("nope", {})
        assert "[Unknown tool: nope]" in result

    def test_schemas_public_only(self, sample_tool):
        @tool(description="hidden", public=False)
        def hidden_fn() -> str:
            return "secret"

        reg = ToolRegistry()
        reg.register(sample_tool, hidden_fn)
        all_schemas = reg.schemas(public_only=False)
        public_schemas = reg.schemas(public_only=True)
        assert len(all_schemas) == 2
        assert len(public_schemas) == 1

    def test_contains(self, sample_tool):
        reg = ToolRegistry()
        reg.register(sample_tool)
        assert "get_weather" in reg
        assert "nope" not in reg

    def test_call_parallel_no_strategies(self, sample_tool):
        reg = ToolRegistry()
        reg.register(sample_tool)
        result = reg.call_parallel("get_weather", {"city": "Nairobi"})
        assert result == "Sunny, 25°C in Nairobi"

    def test_call_parallel_with_strategies(self):
        def get_temp(city: str) -> str:
            temps = {"Nairobi": "25", "Mombasa": "30", "Lagos": "32"}
            return f"{temps.get(city, '?')}°C in {city}"
        t = SWKAFTool(get_temp, "temp", parallel_strategies=[{"city": "Mombasa"}, {"city": "Lagos"}])
        reg = ToolRegistry()
        reg.register(t)
        result = reg.call_parallel("get_temp", {"city": "Nairobi"})
        # Should return one of the results, the best scoring one
        assert "°C" in result
        assert "in" in result

    def test_score_result(self):
        assert ToolRegistry._score_result("good result") > 0
        assert ToolRegistry._score_result("[Tool error: timeout]") < 0
        assert ToolRegistry._score_result("[tool error: something]") < 0
        assert ToolRegistry._score_result("Error occurred") > 0  # no longer penalised
        assert ToolRegistry._score_result("Everything is fine") > 0
