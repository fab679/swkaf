"""
example.py
==========
Minimal SWKAF agent creation and usage.

Run
---
    python example.py

The agent auto-detects the provider based on available env vars:
  OPENAI_API_KEY=sk-...          → OpenAI (default)
  ANTHROPIC_API_KEY=sk-ant-...   → Anthropic

Pass --provider or set provider= explicitly to override.

Examples
--------
    # Default (OpenAI)
    export OPENAI_API_KEY=sk-... && python example.py

    # Anthropic Claude
    export ANTHROPIC_API_KEY=sk-ant-... && python example.py --provider anthropic

    # Local Ollama (no API key needed)
    python example.py --provider ollama
"""

import argparse
import logging
import os

from swkaf import SWKAFAgent, create_backend, tool

logging.basicConfig(level=logging.INFO)

parser = argparse.ArgumentParser(description="SWKAF Agent Example")
parser.add_argument("--provider", default=None, choices=["openai", "anthropic", "ollama"],
                    help="LLM provider (auto-detected from env if omitted)")
parser.add_argument("--model", default=None,
                    help="Model name (default: provider-specific)")
parser.add_argument("--base-url", default=None,
                    help="Base URL override (e.g. for Ollama: http://localhost:11434/v1)")
args = parser.parse_args()

# ── Auto-detect provider if not specified ─────────────────────────────────────
provider = args.provider
if provider is None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        provider = "anthropic"
    elif os.environ.get("OPENAI_API_KEY"):
        provider = "openai"
    else:
        provider = "ollama"

model_defaults = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
    "ollama": "llama3.2",
}
model = args.model or model_defaults.get(provider, "gpt-4o-mini")
base_url = args.base_url or ("http://localhost:11434/v1" if provider == "ollama" else None)

# ── 1. Define a tool ──────────────────────────────────────────────────────────

@tool(description="Get weather for a city")
def get_weather(city: str) -> str:
    data = {"nairobi": "25°C", "london": "12°C", "tokyo": "22°C"}
    return data.get(city.lower(), f"20°C in {city}")


# ── 2. Create agent (same API regardless of provider) ─────────────────────────

agent = SWKAFAgent(
    name="Wakili",
    system_prompt="You are Wakili, a helpful assistant.",
    tools=[get_weather],
    model=model,
    provider=provider,
    provider_base_url=base_url,
    workspace_id="default",
)

print(f"  Provider: {provider}  |  Model: {model}")

# ── 3. Chat ───────────────────────────────────────────────────────────────────
print(agent.invoke("thread-1", "What is the weather in Nairobi?"))
print(agent.invoke("thread-1", "What about Tokyo?"))
