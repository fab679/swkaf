from __future__ import annotations

import json
import pytest
from swkaf.messages import (
    TextContent, ImageContent, AudioContent, VideoContent, FileContent,
    content_block_from_dict, content_block_to_openai,
    BaseMessage, SystemMessage, HumanMessage, AIMessage, ToolMessage,
)


class TestContentBlocks:
    def test_text_content_defaults(self):
        t = TextContent()
        assert t.text == ""
        assert t.type == "text"

    def test_text_content_with_text(self):
        t = TextContent(text="hello")
        assert t.text == "hello"

    def test_image_content_defaults(self):
        img = ImageContent()
        assert img.type == "image"
        assert img.url is None

    def test_image_content_with_url(self):
        img = ImageContent(url="https://example.com/img.jpg")
        assert img.url == "https://example.com/img.jpg"

    def test_audio_content_defaults(self):
        a = AudioContent()
        assert a.type == "audio"

    def test_video_content_defaults(self):
        v = VideoContent()
        assert v.type == "video"

    def test_file_content_defaults(self):
        f = FileContent()
        assert f.type == "file"


class TestContentBlockFromDict:
    def test_text(self):
        result = content_block_from_dict({"type": "text", "text": "hi"})
        assert isinstance(result, TextContent)
        assert result.text == "hi"

    def test_image(self):
        result = content_block_from_dict({"type": "image", "url": "u"})
        assert isinstance(result, ImageContent)
        assert result.url == "u"

    def test_audio(self):
        result = content_block_from_dict({"type": "audio", "base64": "abc"})
        assert isinstance(result, AudioContent)
        assert result.base64 == "abc"

    def test_video(self):
        result = content_block_from_dict({"type": "video", "file_id": "f1"})
        assert isinstance(result, VideoContent)
        assert result.file_id == "f1"

    def test_file(self):
        result = content_block_from_dict({"type": "file", "mime_type": "pdf"})
        assert isinstance(result, FileContent)
        assert result.mime_type == "pdf"

    def test_unknown_type_falls_back_to_text(self):
        result = content_block_from_dict({"foo": "bar"})
        assert isinstance(result, TextContent)


class TestContentBlockToOpenAI:
    def test_dict_passthrough(self):
        result = content_block_to_openai({"type": "text", "text": "hi"})
        assert result == {"type": "text", "text": "hi"}

    def test_text_block(self):
        result = content_block_to_openai(TextContent("hello"))
        assert result == {"type": "text", "text": "hello"}

    def test_image_block_with_url(self):
        result = content_block_to_openai(ImageContent(url="http://img.jpg"))
        assert result == {"type": "image_url", "image_url": {"url": "http://img.jpg"}}

    def test_image_block_with_base64(self):
        result = content_block_to_openai(ImageContent(base64="abc", mime_type="image/png"))
        assert result == {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}}

    def test_audio_block(self):
        result = content_block_to_openai(AudioContent(base64="xyz"))
        assert result["type"] == "input_audio"
        assert result["input_audio"]["data"] == "xyz"

    def test_file_block_with_file_id(self):
        result = content_block_to_openai(FileContent(file_id="fid123"))
        assert result == {"type": "file", "file_id": "fid123"}


class TestBaseMessage:
    def test_default_construction(self):
        m = BaseMessage()
        assert m.content == ""
        assert m.role == ""
        assert m.id is not None
        assert m.name is None
        assert m.metadata == {}

    def test_content_as_string(self):
        m = BaseMessage("hello")
        assert m.content == "hello"

    def test_content_as_list_of_dicts(self):
        m = BaseMessage([{"type": "text", "text": "hi"}])
        assert m.content == [{"type": "text", "text": "hi"}]

    def test_content_as_list_of_blocks(self):
        m = BaseMessage([TextContent("multi"), ImageContent(url="u")])
        c = m.content
        assert isinstance(c, list)
        assert c[0] == {"type": "text", "text": "multi"}
        assert c[1] == {"type": "image", "url": "u"}

    def test_content_setter(self):
        m = BaseMessage("old")
        m.content = "new"
        assert m.content == "new"

    def test_content_setter_none_clears(self):
        m = BaseMessage("old")
        m.content = None
        assert m.content == ""

    def test_to_openai_dict_string(self):
        m = BaseMessage("hello", role="user")
        d = m.to_openai_dict()
        assert d == {"role": "user", "content": "hello"}

    def test_to_openai_dict_with_name(self):
        m = BaseMessage("hi", role="user", name="alice")
        d = m.to_openai_dict()
        assert d["name"] == "alice"

    def test_to_openai_dict_list_content(self):
        m = BaseMessage([TextContent("a"), TextContent("b")], role="user")
        d = m.to_openai_dict()
        assert d["role"] == "user"
        assert len(d["content"]) == 2

    def test_from_openai_dict_user(self):
        d = {"role": "user", "content": "hello"}
        m = BaseMessage.from_openai_dict(d)
        assert isinstance(m, HumanMessage)
        assert m.content == "hello"

    def test_from_openai_dict_assistant(self):
        d = {"role": "assistant", "content": "hi"}
        m = BaseMessage.from_openai_dict(d)
        assert isinstance(m, AIMessage)
        assert m.content == "hi"

    def test_from_openai_dict_assistant_with_tool_calls(self):
        tc = [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}, "type": "function"}]
        d = {"role": "assistant", "content": "", "tool_calls": tc}
        m = BaseMessage.from_openai_dict(d)
        assert isinstance(m, AIMessage)
        assert m.tool_calls == tc

    def test_from_openai_dict_tool(self):
        d = {"role": "tool", "content": "result", "tool_call_id": "c1"}
        m = BaseMessage.from_openai_dict(d)
        assert isinstance(m, ToolMessage)
        assert m.tool_call_id == "c1"

    def test_from_openai_dict_system(self):
        d = {"role": "system", "content": "be helpful"}
        m = BaseMessage.from_openai_dict(d)
        assert isinstance(m, SystemMessage)

    def test_repr_string(self):
        m = BaseMessage("hello", role="user")
        r = repr(m)
        assert "BaseMessage" in r
        assert "hello" in r


class TestAIMessage:
    def test_default_construction(self):
        m = AIMessage()
        assert m.role == "assistant"
        assert m.tool_calls is None
        assert m.usage_metadata is None
        assert m.response_metadata is None

    def test_to_openai_dict_with_tool_calls(self):
        tc = [{"id": "c1", "function": {"name": "f", "arguments": "{}"}, "type": "function"}]
        m = AIMessage("", tool_calls=tc)
        d = m.to_openai_dict()
        assert "tool_calls" in d
        assert d["tool_calls"] == tc

    def test_to_openai_dict_without_tool_calls(self):
        m = AIMessage("hi")
        d = m.to_openai_dict()
        assert "tool_calls" not in d


class TestToolMessage:
    def test_default_construction(self):
        m = ToolMessage()
        assert m.role == "tool"
        assert m.tool_call_id == ""

    def test_to_openai_dict(self):
        m = ToolMessage("result", tool_call_id="c1")
        d = m.to_openai_dict()
        assert d["tool_call_id"] == "c1"
        assert d["content"] == "result"


class TestSystemMessage:
    def test_role(self):
        m = SystemMessage("you are helpful")
        assert m.role == "system"
        assert m.content == "you are helpful"


class TestHumanMessage:
    def test_role(self):
        m = HumanMessage("hello")
        assert m.role == "user"
        assert m.content == "hello"
