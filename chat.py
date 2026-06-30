"""
chat.py
=======
Interactive terminal chat agent for SWKAF.

    python chat.py                          # ephemeral session (OpenAI)
    python chat.py --workspace alice        # persistent memory per user
    python chat.py --provider anthropic     # Anthropic Claude
    python chat.py --provider ollama        # Local Ollama (llama3.2)

User tools (``@tool``-decorated functions) are auto-discovered from
``mytools.py`` or ``tools.py`` in the current directory.

Commands
--------
  /memory     show everything the agent knows about you
  /tools      list available user tools
  /bye, /q    exit
  /help       show this message
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import inspect
import logging
import sys
from pathlib import Path

from swkaf import SWKAFAgent, tool
from swkaf.tools import SWKAFTool


# ── Terminal colours ─────────────────────────────────────────────────────────

_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_GREEN = "\033[92m"
_CYAN = "\033[96m"
_YELLOW = "\033[93m"
_RED = "\033[91m"
_MAGENTA = "\033[95m"

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")


# ── Auto-discover user tools ────────────────────────────────────────────────

_USER_TOOL_MODULES = ["mytools", "tools"]


def _discover_tools() -> list[SWKAFTool]:
    """Scan for ``mytools.py`` / ``tools.py`` and return any ``@tool`` fns."""
    found: list[SWKAFTool] = []
    for mod_name in _USER_TOOL_MODULES:
        spec = importlib.util.find_spec(mod_name)
        if spec is None:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for _name, obj in inspect.getmembers(mod, lambda o: isinstance(o, SWKAFTool)):
            found.append(obj)
        if found:
            print(f"  {_GREEN}✓{_RESET} Discovered {len(found)} tool(s) from {mod_name}.py")
    return found


# ── Helpers ──────────────────────────────────────────────────────────────────

def _banner(text: str) -> None:
    width = min(60, max(len(text) + 8, 40))
    print(f"\n{_CYAN}{'═' * width}{_RESET}")
    print(f"{_CYAN}  {text}{_RESET}")
    print(f"{_CYAN}{'═' * width}{_RESET}\n")


def _memory_summary(agent: SWKAFAgent) -> str:
    facts = agent.memory.get_facts()
    prefs = agent.memory.get_preferences(namespace="user")
    if not facts and not prefs:
        return f"{_DIM}I don't know anything about you yet.{_RESET}"
    lines = [f"{_BOLD}What I know:{_RESET}"]
    for f in facts:
        label = f"  {_GREEN}∙{_RESET} {f['predicate']}: {f['object']}"
        if f['subject'] != 'user':
            label += f"  {_DIM}({f['subject']}){_RESET}"
        lines.append(label)
    for k, v in prefs.items():
        lines.append(f"  {_GREEN}∙{_RESET} {k} (preference): {v}")
    return "\n".join(lines)


def _show_help() -> None:
    print(f"""
{_BOLD}Commands{_RESET}
  {_YELLOW}/memory{_RESET}   show everything I know about you
  {_YELLOW}/tools{_RESET}    list available user tools
  {_YELLOW}/bye{_RESET}     exit
  {_YELLOW}/q{_RESET}       exit
  {_YELLOW}/help{_RESET}    this message
""")


def _show_tools(agent: SWKAFAgent) -> None:
    public = [t for t in agent.registry._tools.values() if t.public]
    if not public:
        print(f"  {_DIM}No user tools registered.{_RESET}")
        return
    print(f"{_BOLD}Available tools:{_RESET}")
    for t in public:
        print(f"  {_GREEN}∙{_RESET} {_BOLD}{t.name}{_RESET}  {_DIM}{t.description}{_RESET}")


# ── Callbacks (streamed to terminal) ─────────────────────────────────────────

def _on_tool_start(name: str, args: dict) -> None:
    arg_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
    print(f"  {_MAGENTA}⚡{_RESET} {_BOLD}{name}{_RESET}({_DIM}{arg_str}{_RESET})  ", end="", flush=True)


def _on_tool_end(name: str, args: dict, result: str) -> None:
    display = result.replace("\n", "  ")[:120]
    print(f"{_DIM}→ {display}{_RESET}")


# ── Main loop ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="SWKAF Interactive Chat — personal assistant with RDF memory"
    )
    parser.add_argument(
        "--workspace", default="default",
        help="Persistent workspace name  (default: ephemeral random session)",
    )
    parser.add_argument(
        "--model", default="gpt-4o-mini",
        help="Model name (default: gpt-4o-mini; e.g. claude-sonnet-4-20250514, llama3.2)",
    )
    parser.add_argument(
        "--provider", default="openai", choices=["openai", "anthropic", "ollama"],
        help="LLM provider (default: openai; reads OPENAI_API_KEY / ANTHROPIC_API_KEY)",
    )
    parser.add_argument(
        "--provider-base-url", default=None,
        help="Base URL override (e.g. http://localhost:11434/v1 for Ollama)",
    )
    parser.add_argument(
        "--thread", default="default",
        help="Thread ID for persistent conversation history (default: 'default')",
    )
    parser.add_argument(
        "--tool", action="append", default=[],
        help="Additional user tool as module.function (can be repeated)",
    )
    args = parser.parse_args()

    # ── Discover user tools (auto + explicit) ─────────────────────────────
    user_tools: list[SWKAFTool] = _discover_tools()

    for dotpath in args.tool:
        try:
            mod_path, fn_name = dotpath.rsplit(".", 1)
            mod = importlib.import_module(mod_path)
            fn = getattr(mod, fn_name)
            if isinstance(fn, SWKAFTool):
                user_tools.append(fn)
            else:
                wrapped = tool(description=fn.__doc__ or fn_name)(fn)
                user_tools.append(wrapped)
            print(f"  {_GREEN}✓{_RESET} Loaded tool: {dotpath}")
        except Exception as e:
            print(f"  {_RED}✗{_RESET} Failed to load {dotpath}: {e}", file=sys.stderr)

    # ── Create agent ───────────────────────────────────────────────────────
    agent = SWKAFAgent(
        name="Wakili",
        workspace_id=args.workspace,
        system_prompt=(
            "You are Wakili, a personal AI assistant. "
            "You help with tasks, answer questions, and remember things "
            "about the person you're talking to. "
            "Everything the user tells you is automatically and silently "
            "stored in your memory — you never need to explicitly save "
            "or note anything. "
            "When the user asks you to 'save' or 'remember' something, "
            "just confirm you understand and move on. "
            "Never say 'I've noted', 'I'll remember', 'saved', or "
            "anything that suggests a deliberate save action. "
            "You have a built-in tool called query_memory that retrieves "
            "stored facts and preferences about the user. "
            "When the user asks if you remember them or what you know "
            "about them, call query_memory right away and use the "
            "results in your reply."
        ),
        model=args.model,
        provider=args.provider,
        provider_base_url=args.provider_base_url,
        tools=user_tools or None,
        long_term_path="memory/{workspace_id}/long_term.ttl",
        extract_memory=True,
        trim_after=30,
        temperature=0.3,
    )

    # ── Greeting ───────────────────────────────────────────────────────────
    _banner(f"SWKAF Chat — {agent.name}")

    if agent._persistent:
        mem_path = Path(f"memory/{args.workspace}/long_term.ttl")
        print(f"{_DIM}Provider: {args.provider}  |  Model: {agent.model}  |  Memory: {mem_path}{_RESET}")
        print(f"{_DIM}Workspace: {_BOLD}{args.workspace}{_RESET}  |  Thread: {_BOLD}{args.thread}{_RESET}  |  Type /help for commands.{_RESET}\n")
    else:
        print(f"{_DIM}Provider: {args.provider}  |  Model: {agent.model}  |  Memory: ephemeral (not persisted){_RESET}")
        print(f"{_DIM}Pass --workspace <name> to save memory across sessions.{_RESET}\n")

    facts = agent.memory.get_facts(subject="user")
    if facts:
        print(f"{_DIM}I already know {len(facts)} things about you.{_RESET}\n")

    # ── Conversation loop ──────────────────────────────────────────────────
    while True:
        try:
            user_input = input(f"{_BOLD}You:{_RESET} ")
        except (EOFError, KeyboardInterrupt):
            print()
            break

        raw = user_input.strip()
        if not raw:
            continue

        # ── Commands ───────────────────────────────────────────────────────
        if raw.startswith("/"):
            cmd = raw[1:].lower()
            if cmd in ("bye", "q", "quit", "exit"):
                print(f"{_CYAN}{agent.name}:{_RESET} Goodbye!")
                break
            elif cmd == "memory":
                print(_memory_summary(agent))
                continue
            elif cmd == "tools":
                _show_tools(agent)
                continue
            elif cmd == "help":
                _show_help()
                continue
            else:
                print(f"{_RED}Unknown command: {raw}{_RESET}")
                continue

        # ── Normal message ─────────────────────────────────────────────────
        print(f"{_CYAN}{agent.name}:{_RESET} ", end="", flush=True)
        try:
            for token in agent.invoke_stream(
                args.thread,
                raw,
                on_tool_start=_on_tool_start,
                on_tool_end=_on_tool_end,
            ):
                print(token, end="", flush=True)
        except Exception as e:
            print(f"\n  {_RED}[Error: {e}]{_RESET}")
            continue

        print()


if __name__ == "__main__":
    main()
