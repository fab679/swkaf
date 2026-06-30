"""
SWKAF — Semantic Web Knowledge Agent Framework
==============================================

A lightweight Python framework for building AI agents whose memory
is stored as RDF/OWL rather than plain JSON or SQL.

Quick start
-----------

    from swkaf import SWKAFAgent, tool

    @tool(description="Get weather for a city")
    def get_weather(city: str) -> str:
        return f"Sunny and 28°C in {city}"

    agent = SWKAFAgent(
        name="Wakili",
        system_prompt="You are a helpful assistant.",
        tools=[get_weather],
        workspace_id="default",
    )

    reply = agent.invoke("thread-1", "What's the weather in Nairobi?")
    print(reply)

For persistent memory across sessions pass ``workspace_id="alice"``.
Memory is stored in ``memory/{workspace_id}/long_term.ttl``.
"""

from dotenv import load_dotenv

load_dotenv()

from .agent import SWKAFAgent
from .llm import create_backend
from .memory import MemoryManager
from .tools import SWKAFTool, ToolRegistry, tool
from .ontology import AGENT, MEM, PREFIXES
from .messages import (
    BaseMessage,
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    TextContent,
    ImageContent,
    AudioContent,
    VideoContent,
    FileContent,
)

__all__ = [
    "SWKAFAgent",
    "create_backend",
    "MemoryManager",
    "SWKAFTool",
    "ToolRegistry",
    "tool",
    "AGENT",
    "MEM",
    "PREFIXES",
    "BaseMessage",
    "SystemMessage",
    "HumanMessage",
    "AIMessage",
    "ToolMessage",
    "TextContent",
    "ImageContent",
    "AudioContent",
    "VideoContent",
    "FileContent",
]

__version__ = "0.1.0"
