"""
swkaf.agent
===========
The central Agent class in the Semantic Web Knowledge Agent Framework.

Architecture
------------

    ┌─────────────────────────────────────────────────────────┐
    │                      SWKAFAgent                         │
    │                                                         │
    │  ┌──────────────┐    ┌──────────────────────────────┐  │
    │  │  ToolRegistry│    │       MemoryManager          │  │
    │  │              │    │  ┌────────────┬────────────┐  │  │
    │  │  @tool fn_a  │    │  │Short-term  │Long-term   │  │  │
    │  │  @tool fn_b  │    │  │(per-thread │(persistent │  │  │
    │  │              │    │  │RDF graph)  │Turtle file)│  │  │
    │  └──────────────┘    │  └────────────┴────────────┘  │  │
    │                      └──────────────────────────────┘  │
    │                                                         │
    │  invoke(thread_id, user_message)                        │
    │    1. silently extract facts → long-term memory         │
    │    2. record user turn in short-term RDF graph          │
    │    3. build context from long-term facts/prefs          │
    │    4. call LLM (OpenAI / Anthropic / Ollama) with       │
    │       full history + public tools                       │
    │    5. handle tool calls → write results back to RDF     │
    │    6. record assistant reply in short-term RDF graph    │
    │    7. return assistant reply                            │
    └─────────────────────────────────────────────────────────┘

Usage
-----

    from swkaf.agent import SWKAFAgent
    from swkaf.tools import tool

    @tool(description="Get weather for a city")
    def get_weather(city: str) -> str:
        return f"25°C and sunny in {city}"

    agent = SWKAFAgent(
        name="Wakili",
        system_prompt="You are Wakili, a helpful assistant.",
        model="gpt-4o-mini",
        tools=[get_weather],
        long_term_path="memory/wakili_lt.ttl",
    )

    reply = agent.invoke("thread-1", "What is the weather in Nairobi?")
    print(reply)
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import os
import re
import tempfile
import uuid
from pathlib import Path
from collections.abc import Generator
from typing import Any, Callable

from .llm import LLMBackend, create_backend
from .memory import MemoryManager
from .messages import BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage
from .tools import SWKAFTool, ToolRegistry


logger = logging.getLogger(__name__)

_MAX_TOOL_ROUNDS = 10

# ── Domain-agnostic extraction prompt builder ──────────────────────────────

def _build_extraction_prompt(system_prompt: str) -> str:
    """
    Generate a memory-extraction instruction tuned to the agent's role.
    The prompt adapts based on keywords in the system prompt so that
    e.g. a coding agent extracts file paths and dependencies, while a
    personal assistant extracts user preferences and life details.
    """
    sp_lower = system_prompt.lower()

    domain_hints: list[str] = []

    if any(kw in sp_lower for kw in ("code", "coding", "programming", "developer", "software", "engineer", "repo", "pull request", "pr", "issue", "debug")):
        domain_hints.append(
            "- **Software / coding context** — extract project names, file paths, "
            "language / framework / dependency choices, build commands, "
            "coding preferences (linter, testing, style), bug descriptions, "
            "PR / issue numbers, architectural decisions, and command output patterns."
        )

    if any(kw in sp_lower for kw in ("research", "researcher", "paper", "literature", "study", "experiment")):
        domain_hints.append(
            "- **Research context** — extract paper titles, authors, sources, "
            "research topics, hypotheses, findings, experimental setups, "
            "datasets, and references."
        )

    if any(kw in sp_lower for kw in ("personal", "assistant", "friend", "life", "coach", "health", "fitness", "wellness")):
        domain_hints.append(
            "- **Personal context** — extract name, location, job, hobbies, "
            "interests, goals, preferences, relationships, habits, "
            "health / fitness stats, and schedule details."
        )

    if any(kw in sp_lower for kw in ("business", "enterprise", "customer", "client", "sales", "marketing", "analytics")):
        domain_hints.append(
            "- **Business context** — extract company names, roles, metrics, "
            "customer details, deal stages, product feedback, and "
            "strategic goals."
        )

    if any(kw in sp_lower for kw in ("devops", "deploy", "infra", "infrastructure", "kubernetes", "docker", "cloud", "ci/cd", "pipeline")):
        domain_hints.append(
            "- **DevOps / infrastructure context** — extract service names, "
            "deployment targets, environment variables, config changes, "
            "incident details, and monitoring/alerting patterns."
        )

    # Generic fallback that slots into any domain
    hints = "\n".join(domain_hints) if domain_hints else (
        "- Extract any information the user shares that seems important "
        "to remember in this context — personal details, project info, "
        "preferences, goals, constraints, or domain-specific entities."
    )

    return f"""You are a memory extraction system for SWKAF agents.  Given a user message, extract
any facts, details, or entities worth remembering and return them as a JSON array of objects with
the keys "subject", "predicate", and "object".

Rules:
- "subject" is the entity the fact is about (e.g. "user", "workspace", "project", "repo")
- "predicate" is a short lower_snake_case label (e.g. "name", "location", "job", "framework", "command")
- "object" is the value as a plain string (keep it concise but descriptive)
- Extract only information that is **useful to remember** — skip greetings, small talk, yes/no confirmations
- Omit purely procedural instructions ("do X", "fix Y") — those are tasks, not memory

Domain-specific hints for this agent's role:
{hints}

Examples (mix across domains):
  "My name is Alice"                        → [{{"subject": "user", "predicate": "name", "object": "Alice"}}]
  "I live in Berlin"                        → [{{"subject": "user", "predicate": "location", "object": "Berlin"}}]
  "I prefer pytest over unittest"           → [{{"subject": "user", "predicate": "test_framework", "object": "pytest"}}]
  "We use React and FastAPI"                → [{{"subject": "workspace", "predicate": "stack", "object": "React + FastAPI"}}]
  "The bug is in src/api/routes.py"         → [{{"subject": "workspace", "predicate": "bug_location", "object": "src/api/routes.py"}}]
  "I'm reading Attention is All You Need"   → [{{"subject": "user", "predicate": "reading", "object": "Attention is All You Need"}}]
  "Deploy to prod on k8s cluster us-east"   → [{{"subject": "workspace", "predicate": "deploy_target", "object": "prod k8s us-east"}}]
  "What's the weather?"                     → []

Return ONLY the JSON array, no other text."""


def query_memory_sparql(sparql: str, memory=None) -> str:
    """
    Execute a SPARQL query against long-term memory.
    Supports SELECT, CONSTRUCT, ASK, and DESCRIBE queries.
    The query runs over a reasoned view (RDFS closure) so subclass and
    domain/range inferences are available.
    """
    if not memory:
        return "No memory available."
    try:
        results = memory.query(sparql)
        if not results:
            return "No results."
        import json
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"[Tool error: {e}]"


# ── Built-in memory-query tool ─────────────────────────────────────────────

def query_memory(subject: str = "user", predicate: str = "", memory=None) -> str:
    """
    Query long-term memory for stored facts and preferences.
    Call this when you need to recall personal information about the user.
    """
    if not memory:
        return "No memory available."
    if predicate:
        facts = memory.get_facts(subject=subject, predicate=predicate)
    else:
        facts = memory.get_facts(subject=subject)
    prefs = memory.get_preferences(namespace="user")

    parts: list[str] = []
    if facts:
        parts.append("Facts:")
        for f in facts:
            parts.append(f"  {f['predicate']}: {f['object']}")
    if prefs:
        parts.append("Preferences:")
        for k, v in prefs.items():
            parts.append(f"  {k}: {v}")
    return "\n".join(parts) if parts else "Nothing found."


class SWKAFAgent:
    """
    An AI agent with two-tier semantic web memory and pluggable LLM backends.

    Parameters
    ----------
    name:
        A human-readable agent name (used in logs and prompts).
    workspace_id:
        Isolates memory and conversation state per user / team / project.
        When ``"default"`` (the default), a random workspace ID is
        generated and long-term persistence is **disabled** (ephemeral
        temp file).  Pass an explicit ID (e.g. ``"alice"``) to enable
        persistent long-term memory.
    system_prompt:
        The static system instruction for the agent.
    model:
        Model string, e.g. ``"gpt-4o-mini"``, ``"claude-sonnet-4-20250514"``,
        or ``"llama3.2"`` (Ollama).
    tools:
        List of SWKAFTool instances (created with the @tool decorator).
        Only tools with ``public=True`` are exposed to the LLM.
    long_term_path:
        Path to the persistent Turtle file for long-term memory.
        May contain ``{workspace_id}`` — it will be replaced with the
        actual workspace ID at construction time.  When workspace_id is
        ``"default"`` a temporary path is used instead.
    api_key:
        OpenAI API key.  Falls back to ``OPENAI_API_KEY`` env var.
    extract_memory:
        When True (default), silently extract personal facts from every
        user message and store them in long-term RDF memory.  The
        extraction happens via a separate cheap LLM call and is **not**
        visible to the user.
    extract_model:
        Model used for silent memory extraction (defaults to gpt-4o-mini).
    extraction_prompt:
        Custom extraction prompt.  If None (default), one is generated
        automatically from the system_prompt to match the agent's domain.
    trim_after:
        Trim short-term history to this many recent turns after each
        invocation (0 = never trim).
    temperature:
        Sampling temperature passed to OpenAI.
    """

    _ERROR_INDICATORS = ("[tool error",)

    def __init__(
        self,
        name: str = "SWKAFAgent",
        workspace_id: str = "default",
        system_prompt: str = "You are a helpful assistant.",
        model: str = "gpt-4o-mini",
        tools: list[SWKAFTool] | None = None,
        long_term_path: str | Path = "memory/{workspace_id}/long_term.ttl",
        api_key: str | None = None,
        *,
        backend: LLMBackend | None = None,
        provider: str = "openai",
        provider_base_url: str | None = None,
        extract_memory: bool = True,
        extract_model: str | None = None,
        extraction_prompt: str | None = None,
        trim_after: int = 40,
        temperature: float = 0.3,
        tool_retry_limit: int = 1,
    ) -> None:
        self.name                     = name
        self.base_system_prompt       = system_prompt
        self.model                    = model
        self.extract_memory           = extract_memory
        self.extract_model            = extract_model or model
        self._extraction_prompt       = extraction_prompt or _build_extraction_prompt(system_prompt)
        self.trim_after               = trim_after
        self.temperature              = temperature
        self.tool_retry_limit         = tool_retry_limit
        self.registry                 = ToolRegistry()

        # — workspace / long-term persistence ——————————————————————
        # "default" → random workspace, ephemeral temp file
        # explicit    → persistent file per workspace
        if workspace_id == "default":
            self.workspace_id = uuid.uuid4().hex[:12]
            tmp = tempfile.NamedTemporaryFile(suffix=".ttl", delete=False)
            lt_path = tmp.name
            self._persistent = False
        else:
            self.workspace_id = workspace_id
            lt_path = str(long_term_path).replace("{workspace_id}", workspace_id)
            self._persistent = True

        self._threads_dir = Path(lt_path).parent / "threads" if self._persistent else None
        self.memory = MemoryManager(lt_path, auto_save=self._persistent, threads_dir=self._threads_dir)

        # Built-in memory query tools (visible to LLM but not streamed to user)
        _query_tool = SWKAFTool(query_memory, "Query long-term memory for facts about the user", stream=False)
        self.registry.register(_query_tool)
        _sparql_tool = SWKAFTool(query_memory_sparql, "Query long-term memory with SPARQL", stream=False)
        self.registry.register(_sparql_tool)
        if tools:
            self.registry.register(*tools)

        if backend is not None:
            self._backend = backend
        else:
            self._backend = create_backend(
                provider=provider,
                model=model,
                api_key=api_key,
                base_url=provider_base_url,
            )
        self._thread_pool = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    @property
    def _thread_prefix(self) -> str:
        return f"{self.workspace_id}__"

    def _is_tool_error(self, result: str) -> bool:
        lower = result.lower()
        for ind in self._ERROR_INDICATORS:
            if ind in lower:
                return True
        return False

    # ── Silent background memory extraction ──────────────────────────────────

    _EXTRACTION_MIN_LENGTH = 10
    _EXTRACTION_HINT_RE = re.compile(
        r"\b(I|my|we|our|he|she|they|you|the|this)\b",
        re.IGNORECASE,
    )

    def _should_extract(self, text: str) -> bool:
        """Cheap heuristic: skip messages unlikely to contain extractable facts."""
        stripped = text.strip()
        if len(stripped) < self._EXTRACTION_MIN_LENGTH:
            return False
        return bool(self._EXTRACTION_HINT_RE.search(stripped))

    def extract_facts_from_message(self, user_message: str) -> list[dict]:
        """
        Silently extract personal facts from *user_message* using the LLM
        and store them in long-term RDF memory.

        Returns the list of extracted fact dicts so callers can inspect them
        (e.g. for logging).  This is called automatically during ``invoke``
        when ``extract_memory=True``.
        """
        if not self._should_extract(user_message):
            return []

        try:
            resp = self._backend.invoke(
                messages=[
                    {"role": "system", "content": self._extraction_prompt},
                    {"role": "user",   "content": user_message},
                ],
                temperature=0.0,
                model=self.extract_model,
            )
            raw = resp["choices"][0]["message"].get("content") or "[]"
            # Strip markdown fences if present
            if raw.startswith("```"):
                raw = raw.strip("`").strip()
                if raw.startswith("json"):
                    raw = raw[4:].strip()
            facts = json.loads(raw)
            if not isinstance(facts, list):
                return []
        except json.JSONDecodeError:
            logger.warning("Fact extraction: JSON parse failed for: %s", user_message[:80])
            return []
        except Exception:
            logger.warning("Fact extraction: LLM call failed for: %s", user_message[:80])
            return []

        stored = []
        for f in facts:
            sub = f.get("subject", "user")
            pred = f.get("predicate", "")
            obj = f.get("object", "")
            if not pred or not obj:
                continue
            self.memory.store_fact(sub, pred, obj, confidence=0.8)
            stored.append(f)

        if stored:
            logger.info(
                "Extracted %d fact(s) from message: %s",
                len(stored),
                [f"{f['predicate']}={f['object']}" for f in stored],
            )
        return stored

    # ── System prompt ──────────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        return self.base_system_prompt

    # ── Message normalisation ────────────────────────────────────────────────

    @staticmethod
    def _normalize_input(
        user_message: str | BaseMessage | list[BaseMessage],
    ) -> list[BaseMessage]:
        """Convert flexible input to a list of ``BaseMessage``."""
        if isinstance(user_message, str):
            return [HumanMessage(user_message)]
        if isinstance(user_message, BaseMessage):
            return [user_message]
        return user_message

    @staticmethod
    def _extract_text_for_extraction(
        messages: list[BaseMessage],
    ) -> str:
        """Return plain text from the first user message (for fact extraction)."""
        for m in messages:
            if m.role == "user":
                c = m.content
                if isinstance(c, str):
                    return c
                # content-block list: join text parts
                parts: list[str] = []
                for block in c:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(block.get("text", ""))
                    elif hasattr(block, "type") and getattr(block, "type") == "text":
                        parts.append(getattr(block, "text", ""))
                if parts:
                    return " ".join(parts)
                return "[multimodal message]"
        return ""

    # ── Main entry point ──────────────────────────────────────────────────────

    _DEFAULT_MAX_TOKENS = 4000

    def invoke(
        self,
        thread_id: str,
        user_message: str | BaseMessage | list[BaseMessage],
        *,
        extra_context: dict[str, Any] | None = None,
        on_tool_start: Callable[[str, dict], None] | None = None,
        on_tool_end: Callable[[str, dict, str], None] | None = None,
    ) -> str:
        """
        Send a user message in a thread and return the assistant's reply.

        Parameters
        ----------
        thread_id:
            Identifies the conversation thread (short-term memory bucket).
        user_message:
            The human's message text.  Accepts a plain ``str``, a
            ``BaseMessage`` (e.g. ``HumanMessage``, ``AIMessage``), or a
            ``list[BaseMessage]`` for multi-turn injection.
        extra_context:
            Optional dict of additional facts to pass to memory tools.
        on_tool_start:
            Optional callback fired when a **public** tool begins execution.
            Receives ``(tool_name, args_dict)``.
        on_tool_end:
            Optional callback fired when a **public** tool finishes.
            Receives ``(tool_name, args_dict, result_string)``.

        Returns
        -------
        str
            The assistant's final text reply.
        """
        scoped_id = f"{self._thread_prefix}{thread_id}"

        user_messages = self._normalize_input(user_message)

        # 1. Silently extract facts from the first user message (concurrent)
        _extraction_future: concurrent.futures.Future | None = None
        if self.extract_memory:
            text = self._extract_text_for_extraction(user_messages)
            if text and self._should_extract(text):
                _extraction_future = self._thread_pool.submit(
                    self.extract_facts_from_message, text,
                )

        # 2. Ensure thread exists and record user turns
        self.memory.start_thread(scoped_id)
        for msg in user_messages:
            self.memory.record_message(scoped_id, msg)

        # 3. Build messages for LLM
        system_prompt = self._build_system_prompt()
        history       = self.memory.get_history(scoped_id)

        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        messages.extend(m.to_openai_dict() for m in history)

        # 4. Tool-call loop — only public tools are exposed to the LLM
        tool_schemas = self.registry.schemas(public_only=True)

        final_reply = ""
        for round_num in range(_MAX_TOOL_ROUNDS):
            logger.debug("LLM call round %d, thread=%s", round_num, scoped_id)

            response = self._backend.invoke(
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=self.temperature,
            )

            msg = response["choices"][0]["message"]

            # --- No tool calls: we have a final reply ---
            if not msg.get("tool_calls"):
                final_reply = msg.get("content") or ""
                break

            # --- Handle tool calls ---
            # Append the assistant message (with tool_calls) to history
            messages.append(msg)

            tool_call_list = list(msg["tool_calls"])

            # Execute all tool calls concurrently
            def _exec_tool(tc: dict) -> tuple[dict, str, dict, str]:
                fn_name = tc["function"]["name"]
                try:
                    fn_args = json.loads(tc["function"]["arguments"])
                except json.JSONDecodeError:
                    fn_args = {}
                tool_obj = self.registry.get(fn_name)
                logger.info("Tool call: %s(%s)", fn_name, fn_args)
                if tool_obj and tool_obj.parallel_strategies:
                    result = self.registry.call_parallel(fn_name, fn_args, memory=self.memory)
                else:
                    result = self.registry.call(fn_name, fn_args, memory=self.memory)
                return tc, fn_name, fn_args, result

            tool_results: list[tuple[dict, str, dict, str]] = []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(len(tool_call_list), 1),
            ) as pool:
                futures = {pool.submit(_exec_tool, tc): id(tc) for tc in tool_call_list}
                for future in concurrent.futures.as_completed(futures):
                    tool_results.append(future.result())
            # Restore original order
            tool_results.sort(key=lambda x: tool_call_list.index(x[0]))

            for tc, fn_name, fn_args, result in tool_results:
                tool_obj = self.registry.get(fn_name)
                should_stream = tool_obj is not None and tool_obj.stream

                # ── Retry on error ─────────────────────────────────────
                if not (tool_obj and tool_obj.parallel_strategies) and self._is_tool_error(result):
                    if should_stream and on_tool_start:
                        on_tool_start(fn_name, fn_args)
                    for attempt in range(self.tool_retry_limit + 1):
                        if attempt > 0:
                            result = self.registry.call(fn_name, fn_args, memory=self.memory)

                        if not self._is_tool_error(result) or attempt >= self.tool_retry_limit:
                            if should_stream and on_tool_end:
                                on_tool_end(fn_name, fn_args, result)
                            break

                        # Rewind: remove the assistant tool_calls message
                        messages.pop()
                        error_msg = (
                            f"The tool '{fn_name}' was called with args {fn_args} "
                            f"but returned an error. Please try a different approach.\n\n"
                            f"Error: {result}"
                        )
                        messages.append({"role": "user", "content": error_msg})

                        # Re-call LLM to get a corrected response
                        response = self._backend.invoke(
                            messages=messages,
                            tools=tool_schemas if tool_schemas else None,
                            temperature=self.temperature,
                        )
                        new_msg = response["choices"][0]["message"]
                        if new_msg.get("tool_calls"):
                            tc = new_msg["tool_calls"][0]
                            fn_name = tc["function"]["name"]
                            try:
                                fn_args = json.loads(tc["function"]["arguments"])
                            except json.JSONDecodeError:
                                fn_args = {}
                            tool_obj = self.registry.get(fn_name)
                            should_stream = tool_obj is not None and tool_obj.stream
                            messages.append(new_msg)
                        else:
                            remaining = len(tool_call_list) - (tool_call_list.index(tc) + 1)
                            if remaining:
                                logger.warning(
                                    "Retry resolved via direct answer — dropping %d remaining tool "
                                    "call(s) in the same LLM turn (tool_calls index %d+)",
                                    remaining, tool_call_list.index(tc) + 1,
                                )
                            final_reply = new_msg.get("content") or ""
                            break

                if final_reply:
                    break  # retry resolved, skip tool recording and exit outer loop

                # Record the tool result in the RDF thread graph
                self.memory.record_message(
                    scoped_id,
                    ToolMessage(result, tool_call_id=tc["id"]),
                    tool_name=fn_name,
                    tool_args=fn_args,
                    tool_result=result,
                )

                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc["id"],
                    "content":      result,
                })

            if final_reply:
                break
        else:
            final_reply = "[Max tool rounds reached]"

        # 5. Record assistant reply in short-term RDF graph
        if final_reply:
            self.memory.record_message(scoped_id, AIMessage(final_reply))

        # 6. Optionally trim short-term history
        if self.trim_after > 0:
            self.memory.trim_history(scoped_id, max_tokens=self.trim_after)

        return final_reply

    # ── Streaming variant ────────────────────────────────────────────────────

    def invoke_stream(
        self,
        thread_id: str,
        user_message: str | BaseMessage | list[BaseMessage],
        *,
        extra_context: dict[str, Any] | None = None,
        on_tool_start: Callable[[str, dict], None] | None = None,
        on_tool_end: Callable[[str, dict, str], None] | None = None,
        record_user: bool = True,
    ) -> Generator[str, None, None]:
        """
        Like ``invoke`` but yields response tokens one by one as a generator.

        Tool call execution still blocks while the tool runs, but the text
        content between tool calls is streamed in real time.

        Parameters
        ----------
        thread_id:
            Identifies the conversation thread (short-term memory bucket).
        user_message:
            The human's message text.  Accepts a plain ``str``, a
            ``BaseMessage``, or a list of ``BaseMessage``.
        extra_context:
            Optional dict of additional facts to pass to memory tools.
        on_tool_start:
            Optional callback fired when a **public** tool begins execution.
        on_tool_end:
            Optional callback fired when a **public** tool finishes.
        record_user:
            If True (default), record the user message as a new turn.
            If False (rerun), update the last user turn's content in-place
            instead of appending a new turn.

        Yields
        ------
        str
            Content tokens as they arrive from the LLM.
        """
        scoped_id = f"{self._thread_prefix}{thread_id}"

        user_messages = self._normalize_input(user_message)

        _extraction_future: concurrent.futures.Future | None = None
        if self.extract_memory:
            text = self._extract_text_for_extraction(user_messages)
            if text and self._should_extract(text):
                _extraction_future = self._thread_pool.submit(
                    self.extract_facts_from_message, text,
                )

        self.memory.start_thread(scoped_id)
        if record_user:
            for msg in user_messages:
                self.memory.record_message(scoped_id, msg)
        else:
            # Rerun: update the last user turn's content in-place instead
            # of recording a duplicate turn
            first_text = user_messages[0].content if user_messages else ""
            self.memory.update_last_user_turn(scoped_id, first_text)

        system_prompt = self._build_system_prompt()
        history       = self.memory.get_history(scoped_id)
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        messages.extend(m.to_openai_dict() for m in history)

        tool_schemas = self.registry.schemas(public_only=True)
        tool_call_kwargs: dict = (
            {"tools": tool_schemas, "tool_choice": "auto"} if tool_schemas else {}
        )

        content_parts: list[str] = []
        for round_num in range(_MAX_TOOL_ROUNDS):
            logger.debug("LLM stream round %d, thread=%s", round_num, scoped_id)

            stream = self._backend.invoke_stream(
                messages=messages,
                tools=tool_schemas if tool_schemas else None,
                temperature=self.temperature,
            )

            # Accumulate tool calls from stream deltas
            tool_calls: dict[int, dict[str, Any]] = {}
            round_content: list[str] = []

            for chunk in stream:
                choices = chunk.get("choices", [])
                delta = choices[0].get("delta", {}) if choices else {}

                content = delta.get("content")
                if content:
                    round_content.append(content)
                    yield content

                tool_call_deltas = delta.get("tool_calls")
                if tool_call_deltas:
                    for tc in tool_call_deltas:
                        idx = tc.get("index", 0)
                        if idx not in tool_calls:
                            tool_calls[idx] = {
                                "id": "",
                                "function": {"name": "", "arguments": ""},
                            }
                        tid = tc.get("id")
                        if tid:
                            tool_calls[idx]["id"] = tid
                        fn = tc.get("function", {})
                        if fn.get("name"):
                            tool_calls[idx]["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            tool_calls[idx]["function"]["arguments"] += fn["arguments"]

            content_parts.extend(round_content)

            # --- No tool calls: this is the final reply ---
            if not tool_calls:
                break

            # --- Reconstruct the assistant message from accumulated data ---
            assistant_msg = {
                "role": "assistant",
                "content": "".join(round_content) or None,
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": tc["function"]["arguments"],
                        },
                        "type": "function",
                    }
                    for tc in tool_calls.values()
                ],
            }
            messages.append(assistant_msg)

            tool_call_list = list(tool_calls.values())

            # Execute all tool calls concurrently
            def _exec_tool_stream(tc_data: dict) -> tuple[dict, str, dict, str]:
                fn_name = tc_data["function"]["name"]
                try:
                    fn_args = json.loads(tc_data["function"]["arguments"])
                except json.JSONDecodeError:
                    fn_args = {}
                tool_obj = self.registry.get(fn_name)
                logger.info("Tool call: %s(%s)", fn_name, fn_args)
                if tool_obj and tool_obj.parallel_strategies:
                    result = self.registry.call_parallel(fn_name, fn_args, memory=self.memory)
                else:
                    result = self.registry.call(fn_name, fn_args, memory=self.memory)
                return tc_data, fn_name, fn_args, result

            stream_results: list[tuple[dict, str, dict, str]] = []
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max(len(tool_call_list), 1),
            ) as pool:
                futures = {pool.submit(_exec_tool_stream, tc): id(tc) for tc in tool_call_list}
                for future in concurrent.futures.as_completed(futures):
                    stream_results.append(future.result())
            stream_results.sort(key=lambda x: tool_call_list.index(x[0]))

            for tc_data, fn_name, fn_args, result in stream_results:
                tool_obj = self.registry.get(fn_name)
                should_stream = tool_obj is not None and tool_obj.stream

                # ── Retry on error ─────────────────────────────────────
                if not (tool_obj and tool_obj.parallel_strategies) and self._is_tool_error(result):
                    if should_stream and on_tool_start:
                        on_tool_start(fn_name, fn_args)
                    for attempt in range(self.tool_retry_limit + 1):
                        if attempt > 0:
                            result = self.registry.call(fn_name, fn_args, memory=self.memory)

                        if not self._is_tool_error(result) or attempt >= self.tool_retry_limit:
                            if should_stream and on_tool_end:
                                on_tool_end(fn_name, fn_args, result)
                            break

                        # Rewind & inject error as user message
                        messages.pop()  # remove assistant msg with tool_calls
                        error_msg = (
                            f"The tool '{fn_name}' was called with args {fn_args} "
                            f"but returned an error. Please try a different approach.\n\n"
                            f"Error: {result}"
                        )
                        messages.append({"role": "user", "content": error_msg})

                        # Re-call LLM (non-streaming for simplicity during retry)
                        retry_resp = self._backend.invoke(
                            messages=messages,
                            tools=tool_schemas if tool_schemas else None,
                            temperature=self.temperature,
                        )
                        new_msg = retry_resp["choices"][0]["message"]
                        if new_msg.get("tool_calls"):
                            tc_data = new_msg["tool_calls"][0]
                            fn_name = tc_data["function"]["name"]
                            try:
                                fn_args = json.loads(tc_data["function"]["arguments"])
                            except json.JSONDecodeError:
                                fn_args = {}
                            tool_obj = self.registry.get(fn_name)
                            should_stream = tool_obj is not None and tool_obj.stream
                            messages.append(new_msg)
                        else:
                            # LLM answered directly instead of retrying a tool
                            remaining = len(tool_call_list) - (tool_call_list.index(tc_data) + 1)
                            if remaining:
                                logger.warning(
                                    "Retry resolved via direct answer — dropping %d remaining tool "
                                    "call(s) in the same LLM turn (tool_calls index %d+)",
                                    remaining, tool_call_list.index(tc_data) + 1,
                                )
                            text = new_msg.get("content") or ""
                            for char in text:
                                yield char
                            content_parts.append(text)
                            self.memory.record_message(scoped_id, AIMessage(text))
                            if self.trim_after > 0:
                                self.memory.trim_history(scoped_id, max_tokens=self.trim_after)
                            return  # exit generator — retry resolved the conversation

                self.memory.record_message(
                    scoped_id,
                    ToolMessage(result, tool_call_id=tc_data["id"]),
                    tool_name=fn_name,
                    tool_args=fn_args,
                    tool_result=result,
                )

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_data["id"],
                    "content": result,
                })
        else:
            content_parts.append("[Max tool rounds reached]")

        final_reply = "".join(content_parts)
        if final_reply:
            self.memory.record_message(scoped_id, AIMessage(final_reply))
        if self.trim_after > 0:
            self.memory.trim_history(scoped_id, max_tokens=self.trim_after)

    # ── Inspection helpers ────────────────────────────────────────────────────

    def remember_fact(
        self,
        subject: str,
        predicate: str,
        obj: str,
        confidence: float = 1.0,
    ) -> None:
        """Manually assert a fact into long-term memory."""
        self.memory.store_fact(subject, predicate, obj, confidence=confidence)

    def remember_preference(
        self, key: str, value: Any, namespace: str = "user"
    ) -> None:
        """Manually assert a preference into long-term memory."""
        self.memory.store_preference(key, value, namespace=namespace)

    def dump_short_term(self, thread_id: str) -> str:
        """Return the Turtle serialisation of a thread's short-term graph."""
        scoped_id = f"{self._thread_prefix}{thread_id}"
        return self.memory.dump_thread_turtle(scoped_id)

    def dump_long_term(self) -> str:
        """Return the Turtle serialisation of the long-term graph."""
        return self.memory.dump_long_term_turtle()

    def stats(self) -> dict:
        return {
            "agent": self.name,
            "workspace": self.workspace_id,
            "model": self.model,
            **self.memory.stats(),
        }

    def __repr__(self) -> str:  # pragma: no cover
        return f"SWKAFAgent(name={self.name!r}, workspace={self.workspace_id!r})"
