from __future__ import annotations

import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Generator

logger = logging.getLogger(__name__)

OpenAIStyleDelta = dict[str, Any]
OpenAIStyleChunk = dict[str, Any]
OpenAIStyleResponse = dict[str, Any]


def _oai_usage(completion: Any) -> dict:
    try:
        return {"prompt_tokens": completion.usage.prompt_tokens, "completion_tokens": completion.usage.completion_tokens}
    except Exception:
        return {}


class LLMBackend(ABC):
    model: str
    api_key: str | None
    base_url: str | None

    @abstractmethod
    def invoke(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> OpenAIStyleResponse: ...

    @abstractmethod
    def invoke_stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Generator[OpenAIStyleChunk, None, OpenAIStyleResponse]: ...


class OpenAIBackend(LLMBackend):
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = base_url
        self._client: Any = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        from openai import OpenAI
        kwargs: dict = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        if self.base_url:
            kwargs["base_url"] = self.base_url
        self._client = OpenAI(**kwargs)
        return self._client

    def invoke(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> OpenAIStyleResponse:
        client = self._get_client()
        kwargs: dict[str, Any] = {"model": model or self.model, "messages": messages, "temperature": temperature}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        resp = client.chat.completions.create(**kwargs)
        msg = resp.choices[0].message
        result: OpenAIStyleResponse = {
            "choices": [{
                "message": msg.model_dump(exclude_none=True),
            }],
        }
        result.update(_oai_usage(resp))
        return result

    def invoke_stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Generator[OpenAIStyleChunk, None, OpenAIStyleResponse]:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        stream = client.chat.completions.create(**kwargs)

        content_parts: list[str] = []
        tool_calls_acc: dict[int, dict[str, Any]] = {}

        for chunk in stream:
            choices = chunk.choices if chunk.choices else []
            delta = choices[0].delta if choices else None
            if delta is None:
                continue

            oai_delta: OpenAIStyleDelta = {}
            if delta.content:
                oai_delta["content"] = delta.content
                content_parts.append(delta.content)
            if delta.tool_calls:
                oai_tcs: list[dict] = []
                for tc in delta.tool_calls:
                    idx = tc.index
                    if idx not in tool_calls_acc:
                        tool_calls_acc[idx] = {"id": "", "function": {"name": "", "arguments": ""}}
                    raw_tc: dict = {"index": idx}
                    if tc.id:
                        tool_calls_acc[idx]["id"] = tc.id
                        raw_tc["id"] = tc.id
                    if tc.function:
                        raw_fn: dict = {}
                        if tc.function.name:
                            tool_calls_acc[idx]["function"]["name"] += tc.function.name
                            raw_fn["name"] = tc.function.name
                        if tc.function.arguments:
                            tool_calls_acc[idx]["function"]["arguments"] += tc.function.arguments
                            raw_fn["arguments"] = tc.function.arguments
                        if raw_fn:
                            raw_tc["function"] = raw_fn
                    oai_tcs.append(raw_tc)
                oai_delta["tool_calls"] = oai_tcs

            if oai_delta:
                yield {"choices": [{"delta": oai_delta}]}

        final_content = "".join(content_parts) or None
        final_tool_calls = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                },
            }
            for tc in tool_calls_acc.values()
        ] or None

        assistant_msg: dict = {"role": "assistant", "content": final_content}
        if final_tool_calls:
            assistant_msg["tool_calls"] = final_tool_calls

        return {"choices": [{"message": assistant_msg}]}


class AnthropicBackend(LLMBackend):
    def __init__(
        self,
        model: str = "claude-sonnet-4-20250514",
        api_key: str | None = None,
        base_url: str | None = None,
    ):
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.base_url = base_url
        self._client: Any = None

    def _get_client(self):
        if self._client is not None:
            return self._client
        from anthropic import Anthropic
        kwargs: dict = {}
        if self.api_key:
            kwargs["api_key"] = self.api_key
        self._client = Anthropic(**kwargs)
        return self._client

    @staticmethod
    def _oai_to_anthropic_messages(messages: list[dict]) -> tuple[str | None, list[dict]]:
        system = None
        out: list[dict] = []
        for m in messages:
            if m["role"] == "system":
                system = m["content"]
                continue
            if m["role"] == "user":
                blocks = [{"type": "text", "text": m["content"]}]
                out.append({"role": "user", "content": blocks})
            elif m["role"] == "assistant":
                blocks: list[dict] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in (m.get("tool_calls") or []):
                    try:
                        inp = json.loads(tc["function"]["arguments"])
                    except (json.JSONDecodeError, KeyError):
                        inp = {}
                    blocks.append({
                        "type": "tool_use",
                        "id": tc["id"],
                        "name": tc["function"]["name"],
                        "input": inp,
                    })
                out.append({"role": "assistant", "content": blocks})
            elif m["role"] == "tool":
                blocks = [{"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}]
                out.append({"role": "user", "content": blocks})
        return system, out

    @staticmethod
    def _anthropic_tools_to_oai(tools: list[dict] | None) -> list[dict] | None:
        if not tools:
            return None
        result: list[dict] = []
        for t in tools:
            fn = t.get("function", t)
            result.append({
                "name": fn.get("name", ""),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        return result

    def invoke(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> OpenAIStyleResponse:
        client = self._get_client()
        system, anthro_messages = self._oai_to_anthropic_messages(messages)
        anthro_tools = self._anthropic_tools_to_oai(tools)

        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": anthro_messages,
            "temperature": temperature,
            "max_tokens": 4096,
        }
        if system:
            kwargs["system"] = system
        if anthro_tools:
            kwargs["tools"] = anthro_tools

        resp = client.messages.create(**kwargs)

        oai_content: str | None = None
        oai_tool_calls: list[dict] = []

        for block in resp.content:
            if block.type == "text":
                oai_content = (oai_content or "") + block.text
            elif block.type == "tool_use":
                oai_tool_calls.append({
                    "id": block.id,
                    "type": "function",
                    "function": {
                        "name": block.name,
                        "arguments": json.dumps(block.input),
                    },
                })

        assistant_msg: dict = {"role": "assistant", "content": oai_content}
        if oai_tool_calls:
            assistant_msg["tool_calls"] = oai_tool_calls

        result: OpenAIStyleResponse = {"choices": [{"message": assistant_msg}]}
        try:
            result["usage"] = {"prompt_tokens": resp.usage.input_tokens, "completion_tokens": resp.usage.output_tokens}
        except Exception:
            pass
        return result

    def invoke_stream(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.3,
        model: str | None = None,
    ) -> Generator[OpenAIStyleChunk, None, OpenAIStyleResponse]:
        client = self._get_client()
        system, anthro_messages = self._oai_to_anthropic_messages(messages)
        anthro_tools = self._anthropic_tools_to_oai(tools)

        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "messages": anthro_messages,
            "temperature": temperature,
            "max_tokens": 4096,
            "stream": True,
        }
        if system:
            kwargs["system"] = system
        if anthro_tools:
            kwargs["tools"] = anthro_tools

        stream = client.messages.create(**kwargs)

        content_parts: list[str] = []
        tool_calls_acc: dict[str, dict[str, Any]] = {}
        current_tool_index = 0
        tool_names_yielded: set[str] = set()

        for event in stream:
            if event.type == "content_block_start":
                block = event.content_block
                if block.type == "text":
                    pass
                elif block.type == "tool_use":
                    idx = current_tool_index
                    current_tool_index += 1
                    tc_id = block.id
                    tool_calls_acc[tc_id] = {
                        "index": idx,
                        "id": tc_id,
                        "function": {"name": block.name, "arguments": json.dumps(block.input)},
                    }
                    if tc_id not in tool_names_yielded:
                        tool_names_yielded.add(tc_id)
                        yield {
                            "choices": [{
                                "delta": {
                                    "tool_calls": [{
                                        "index": idx,
                                        "id": tc_id,
                                        "function": {"name": block.name, "arguments": json.dumps(block.input)},
                                    }],
                                },
                            }],
                        }
            elif event.type == "content_block_delta":
                delta = event.delta
                if delta.type == "text_delta":
                    content_parts.append(delta.text)
                    yield {"choices": [{"delta": {"content": delta.text}}]}

        final_content = "".join(content_parts) or None
        final_tool_calls = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                },
            }
            for tc in sorted(tool_calls_acc.values(), key=lambda x: x["index"])
        ] or None

        assistant_msg: dict = {"role": "assistant", "content": final_content}
        if final_tool_calls:
            assistant_msg["tool_calls"] = final_tool_calls

        return {"choices": [{"message": assistant_msg}]}


class OllamaBackend(OpenAIBackend):
    def __init__(
        self,
        model: str = "llama3.2",
        api_key: str | None = None,
        base_url: str | None = "http://localhost:11434/v1",
    ):
        super().__init__(model=model, api_key=api_key or "ollama", base_url=base_url)


BACKENDS: dict[str, type[LLMBackend]] = {
    "openai": OpenAIBackend,
    "anthropic": AnthropicBackend,
    "ollama": OllamaBackend,
}


def create_backend(provider: str = "openai", **kwargs: Any) -> LLMBackend:
    cls = BACKENDS.get(provider)
    if cls is None:
        raise ValueError(
            f"Unknown provider: {provider!r}.  "
            f"Available: {', '.join(sorted(BACKENDS))}"
        )
    import inspect
    sig = inspect.signature(cls.__init__)
    filtered = {k: v for k, v in kwargs.items() if k in sig.parameters}
    return cls(**filtered)
