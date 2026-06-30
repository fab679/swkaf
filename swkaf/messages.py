"""
swkaf.messages
==============
Typed message classes inspired by LangChain's message model.

Provides ``SystemMessage``, ``HumanMessage``, ``AIMessage``, and
``ToolMessage``, each carrying typed content blocks (text, image,
audio, video, file) and metadata such as tool-call info, token
usage, and response metadata.

All messages round-trip through the OpenAI chat-completions dict
format via ``.to_openai_dict()``.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any


# ── Content block types ────────────────────────────────────────────────────


@dataclass
class TextContent:
    """Plain-text content block."""
    text: str = ""
    type: str = "text"


@dataclass
class ImageContent:
    """Image content block (URL, base64, or provider-managed file ID)."""
    type: str = "image"
    url: str | None = None
    base64: str | None = None
    mime_type: str | None = None
    file_id: str | None = None


@dataclass
class AudioContent:
    """Audio content block (base64 or provider-managed file ID)."""
    type: str = "audio"
    url: str | None = None
    base64: str | None = None
    mime_type: str | None = None
    file_id: str | None = None


@dataclass
class VideoContent:
    """Video content block (base64 or provider-managed file ID)."""
    type: str = "video"
    url: str | None = None
    base64: str | None = None
    mime_type: str | None = None
    file_id: str | None = None


@dataclass
class FileContent:
    """Generic file content block (PDF, document, etc.)."""
    type: str = "file"
    url: str | None = None
    base64: str | None = None
    mime_type: str | None = None
    file_id: str | None = None


ContentBlock = TextContent | ImageContent | AudioContent | VideoContent | FileContent


# ── Content block helpers ──────────────────────────────────────────────────


def content_block_from_dict(d: dict) -> ContentBlock:
    """Rehydrate a content block from its dict representation."""
    t = d.get("type", "")
    kwargs = {k: v for k, v in d.items() if k != "type"}
    if t == "text":
        return TextContent(**kwargs)
    elif t == "image":
        return ImageContent(**kwargs)
    elif t == "audio":
        return AudioContent(**kwargs)
    elif t == "video":
        return VideoContent(**kwargs)
    elif t == "file":
        return FileContent(**kwargs)
    return TextContent(text=str(d))


def content_block_to_openai(block: ContentBlock | dict) -> dict:
    """Convert a content block to an OpenAI API content-part dict."""
    if isinstance(block, dict):
        return _openai_dict_from_dict(block)
    if isinstance(block, TextContent):
        return {"type": "text", "text": block.text}
    if isinstance(block, ImageContent):
        return _image_to_openai(block)
    if isinstance(block, AudioContent):
        return _audio_to_openai(block)
    if isinstance(block, (VideoContent, FileContent)):
        return _file_to_openai(block)
    return {"type": "text", "text": str(block)}


def _openai_dict_from_dict(d: dict) -> dict:
    """Convert a dict-form content block to OpenAI format."""
    t = d.get("type", "")
    if t == "image":
        url = d.get("url") or d.get("file_id", "")
        b64 = d.get("base64")
        mt  = d.get("mime_type", "image/jpeg")
        if b64:
            return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{b64}"}}
        return {"type": "image_url", "image_url": {"url": url}}
    if t == "audio":
        b64 = d.get("base64")
        mt  = d.get("mime_type", "audio/wav")
        fmt = mt.split("/")[-1] if "/" in mt else "wav"
        return {"type": "input_audio", "input_audio": {"data": b64 or "", "format": fmt}}
    return {"type": "text", "text": str(d.get("text", str(d)))}


def _image_to_openai(block: ImageContent) -> dict:
    if block.base64:
        return {"type": "image_url", "image_url": {"url": f"data:{block.mime_type or 'image/jpeg'};base64,{block.base64}"}}
    if block.url:
        return {"type": "image_url", "image_url": {"url": block.url}}
    if block.file_id:
        return {"type": "image_url", "image_url": {"url": block.file_id}}
    return {"type": "text", "text": "[image]"}


def _audio_to_openai(block: AudioContent) -> dict:
    fmt = (block.mime_type or "audio/wav").split("/")[-1]
    return {"type": "input_audio", "input_audio": {"data": block.base64 or "", "format": fmt}}


def _file_to_openai(block: VideoContent | FileContent) -> dict:
    if block.file_id:
        return {"type": "file", "file_id": block.file_id}
    if block.url:
        return {"type": "text", "text": f"[file: {block.url}]"}
    return {"type": "text", "text": f"[{block.type}]"}


# ── Message classes ────────────────────────────────────────────────────────


def _new_id() -> str:
    return uuid.uuid4().hex[:12]


class BaseMessage:
    """
    A single message in a conversation.

    Parameters
    ----------
    content:
        Text string, a list of content-block dicts (OpenAI-native format),
        or a list of ``ContentBlock`` dataclass instances.
    role:
        Message role (``"system"``, ``"user"``, ``"assistant"``, ``"tool"``).
    id:
        Optional unique identifier.  Auto-generated if omitted.
    name:
        Optional participant name (e.g. ``"alice"``).
    metadata:
        Optional dict of extra metadata.
    """

    role: str = ""

    def __init__(
        self,
        content: str | list[ContentBlock | dict] | None = None,
        *,
        role: str = "",
        id: str | None = None,
        name: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._content = content if content is not None else ""
        self.id = id or _new_id()
        self.name = name
        self.metadata = metadata or {}
        if role:
            self.role = role

    # ── content property (normalises to str | list[dict]) ──────────────

    @property
    def content(self) -> str | list[dict]:
        c = self._content
        if isinstance(c, list):
            return [b if isinstance(b, dict) else _content_block_to_dict(b) for b in c]
        return c

    @content.setter
    def content(self, value: str | list[ContentBlock | dict] | None) -> None:
        self._content = value if value is not None else ""

    # ── Serialisation ──────────────────────────────────────────────────

    def to_openai_dict(self) -> dict:
        """
        Convert to an OpenAI chat-completions message dict.

        Text strings and content-block lists are both handled.
        """
        d: dict[str, Any] = {"role": self.role}
        c = self.content

        if isinstance(c, str):
            d["content"] = c
        else:
            d["content"] = [content_block_to_openai(b) for b in c]

        if self.name:
            d["name"] = self.name

        return d

    @classmethod
    def from_openai_dict(cls, d: dict) -> BaseMessage:
        """Create a message from an OpenAI chat-completions response dict."""
        role = d.get("role", "")
        content = d.get("content", "")

        # Determine the message subclass based on role
        kwargs: dict[str, Any] = {"content": content, "id": d.get("id")}
        if role == "system":
            return SystemMessage(**kwargs)
        elif role == "user":
            return HumanMessage(**kwargs)
        elif role == "assistant":
            msg = AIMessage(**kwargs)
            msg.tool_calls = d.get("tool_calls")
            return msg
        elif role == "tool":
            msg = ToolMessage(**kwargs)
            msg.tool_call_id = d.get("tool_call_id", "")
            return msg
        return BaseMessage(content=content, role=role)

    def __repr__(self) -> str:
        c = self.content
        preview = c[:60] + "..." if isinstance(c, str) and len(c) > 60 else str(c)
        return f"<{type(self).__name__} id={self.id!r} content={preview!r}>"


def _content_block_to_dict(block: ContentBlock) -> dict:
    """Convert a ContentBlock dataclass to a plain dict."""
    if isinstance(block, TextContent):
        return {"type": "text", "text": block.text}
    d: dict[str, Any] = {"type": block.type}
    for attr in ("url", "base64", "mime_type", "file_id", "text"):
        val = getattr(block, attr, None)
        if val is not None:
            d[attr] = val
    return d


class SystemMessage(BaseMessage):
    """System prompt / instruction message."""
    role: str = "system"


class HumanMessage(BaseMessage):
    """User / human input message."""
    role: str = "user"


class AIMessage(BaseMessage):
    """
    Model-generated response message.

    Attributes
    ----------
    tool_calls:
        List of tool-call dicts (OpenAI format) when the model invokes tools.
    usage_metadata:
        Token-usage info from the provider response.
    response_metadata:
        Full provider response metadata.
    """

    role: str = "assistant"

    def __init__(
        self,
        content: str | list[ContentBlock | dict] | None = None,
        *,
        id: str | None = None,
        name: str | None = None,
        metadata: dict | None = None,
        tool_calls: list[dict] | None = None,
        usage_metadata: dict | None = None,
        response_metadata: dict | None = None,
    ) -> None:
        super().__init__(content, role="assistant", id=id, name=name, metadata=metadata)
        self.tool_calls = tool_calls
        self.usage_metadata = usage_metadata
        self.response_metadata = response_metadata

    def to_openai_dict(self) -> dict:
        d = super().to_openai_dict()
        if self.tool_calls:
            d["tool_calls"] = self.tool_calls
        return d


class ToolMessage(BaseMessage):
    """
    Tool-execution result message.

    Attributes
    ----------
    tool_call_id:
        Must match the ``id`` of the tool call in the corresponding
        ``AIMessage``.
    """

    role: str = "tool"

    def __init__(
        self,
        content: str | None = None,
        *,
        tool_call_id: str = "",
        id: str | None = None,
        name: str | None = None,
        metadata: dict | None = None,
    ) -> None:
        super().__init__(content or "", role="tool", id=id, name=name, metadata=metadata)
        self.tool_call_id = tool_call_id

    def to_openai_dict(self) -> dict:
        d = super().to_openai_dict()
        d["tool_call_id"] = self.tool_call_id
        return d
