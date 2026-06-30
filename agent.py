"""
agent.py
========
Pre-built SWKAFAgent instance used by swkaf.json "graphs" config.

Supports all providers via env var detection:
  OPENAI_API_KEY     → OpenAI
  ANTHROPIC_API_KEY  → Anthropic Claude
  (neither)          → Ollama (local)
"""

import os

from swkaf import SWKAFAgent

if os.environ.get("ANTHROPIC_API_KEY"):
    _provider = "anthropic"
    _model = "claude-sonnet-4-20250514"
elif os.environ.get("OPENAI_API_KEY"):
    _provider = "openai"
    _model = "gpt-4o-mini"
else:
    _provider = "ollama"
    _model = "llama3.2"

agent = SWKAFAgent(
    name="wakili",
    system_prompt="You are Wakili.",
    model=_model,
    provider=_provider,
)
