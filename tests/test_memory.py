from __future__ import annotations

import pytest
from pathlib import Path
from swkaf.memory import MemoryManager, _safe
from swkaf.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage


class TestMemoryManagerInit:
    def test_default_construction(self, tmp_path):
        mm = MemoryManager(str(tmp_path / "lt.ttl"), auto_save=False, threads_dir=None)
        assert mm.auto_save is False
        assert mm.threads_dir is None

    def test_loads_existing_long_term(self, tmp_path):
        lt = tmp_path / "lt.ttl"
        mm1 = MemoryManager(str(lt), auto_save=True, threads_dir=None)
        mm1.store_fact("user", "name", "Alice")
        mm1.save_long_term()

        mm2 = MemoryManager(str(lt), auto_save=False, threads_dir=None)
        facts = mm2.get_facts(subject="user")
        assert len(facts) >= 1


class TestMemoryManagerThread:
    def test_start_thread(self, memory_manager):
        uri = memory_manager.start_thread("test-thread")
        assert uri is not None
        assert "test-thread" in str(uri)

    def test_start_thread_is_idempotent(self, memory_manager):
        uri1 = memory_manager.start_thread("t1")
        uri2 = memory_manager.start_thread("t1")
        assert uri1 == uri2

    def test_record_and_get_history(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.record_message("t1", AIMessage("hi there"))

        history = mm.get_history("t1")
        assert len(history) == 2
        assert history[0].content == "hello"
        assert history[0].role == "user"
        assert history[1].content == "hi there"
        assert history[1].role == "assistant"

    def test_get_history_filters_tool_turns(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.record_message("t1", AIMessage("let me check"))
        mm.record_message("t1", ToolMessage("result", tool_call_id="c1"), tool_name="get_weather")
        mm.record_message("t1", AIMessage("done"))

        history = mm.get_history("t1")
        assert len(history) == 3  # tool turn excluded
        assert all(m.role != "tool" for m in history)

    def test_get_full_history_includes_tools(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.record_message("t1", AIMessage("let me check"))
        mm.record_message("t1", ToolMessage("result", tool_call_id="c1"), tool_name="get_weather", tool_args={"city": "Nairobi"}, tool_result="25C")
        mm.record_message("t1", AIMessage("done"))

        full = mm.get_full_history("t1")
        assert len(full) == 4

        tool_msgs = [m for m in full if m.role == "tool"]
        assert len(tool_msgs) == 1
        tm = tool_msgs[0]
        assert tm.metadata.get("tool_name") == "get_weather"
        assert tm.metadata.get("tool_args") == {"city": "Nairobi"}
        assert tm.metadata.get("tool_result") == "25C"

    def test_record_message_with_tool_metadata(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", ToolMessage("42", tool_call_id="c1"), tool_name="calculator", tool_args={"x": 21}, tool_result="42")

        full = mm.get_full_history("t1")
        assert len(full) == 1
        tm = full[0]
        assert tm.role == "tool"
        assert tm.metadata.get("tool_name") == "calculator"
        assert tm.metadata.get("tool_args") == {"x": 21}
        assert tm.metadata.get("tool_result") == "42"

    def test_trim_history(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        for i in range(10):
            mm.record_message("t1", HumanMessage(f"msg {i}"))
            mm.record_message("t1", AIMessage(f"reply {i}"))

        # Default max_tokens=4000 is enough for all messages — use a
        # very small budget so the oldest turns get trimmed
        mm.trim_history("t1", max_tokens=10)
        history = mm.get_history("t1")
        # Keeps first turn + whatever fits in ~10 tokens
        assert len(history) >= 1
        assert len(history) < 20

    def test_update_last_user_turn(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.record_message("t1", AIMessage("hi"))
        mm.record_message("t1", HumanMessage("how are you?"))

        ok = mm.update_last_user_turn("t1", "how are you really?")
        assert ok is True

        history = mm.get_history("t1")
        user_msgs = [m for m in history if m.role == "user"]
        assert user_msgs[-1].content == "how are you really?"

    def test_update_last_user_turn_no_user(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        ok = mm.update_last_user_turn("t1", "nope")
        assert ok is False

    def test_delete_thread(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.delete_thread("t1")
        assert "t1" not in mm._threads


class TestMemoryManagerFacts:
    def test_store_and_get_facts(self, memory_manager):
        mm = memory_manager
        mm.store_fact("user", "name", "Alice")
        facts = mm.get_facts(subject="user")
        assert len(facts) >= 1
        assert any(f["predicate"] == "name" and f["object"] == "Alice" for f in facts)

    def test_store_fact_updates_existing(self, memory_manager):
        mm = memory_manager
        mm.store_fact("user", "name", "Alice")
        mm.store_fact("user", "name", "Bob")
        facts = mm.get_facts(subject="user", predicate="name")
        assert len(facts) == 1
        assert facts[0]["object"] == "Bob"

    def test_get_facts_filter_by_predicate(self, memory_manager):
        mm = memory_manager
        mm.store_fact("user", "name", "Alice")
        mm.store_fact("user", "age", "30")
        facts = mm.get_facts(subject="user", predicate="name")
        assert len(facts) == 1
        assert facts[0]["predicate"] == "name"

    def test_get_facts_no_filters_returns_all(self, memory_manager):
        mm = memory_manager
        mm.store_fact("user", "name", "Alice")
        mm.store_fact("project", "stack", "React")
        facts = mm.get_facts()
        assert len(facts) >= 2


class TestMemoryManagerPreferences:
    def test_store_and_get_preferences(self, memory_manager):
        mm = memory_manager
        mm.store_preference("language", "Swahili", namespace="user")
        prefs = mm.get_preferences(namespace="user")
        assert prefs.get("language") == "Swahili"

    def test_store_preference_updates_existing(self, memory_manager):
        mm = memory_manager
        mm.store_preference("language", "Swahili", namespace="user")
        mm.store_preference("language", "English", namespace="user")
        prefs = mm.get_preferences(namespace="user")
        assert prefs.get("language") == "English"

    def test_store_preference_json_value(self, memory_manager):
        mm = memory_manager
        mm.store_preference("tags", ["a", "b", "c"], namespace="user")
        prefs = mm.get_preferences(namespace="user")
        assert prefs.get("tags") == ["a", "b", "c"]


class TestMemoryManagerSerialisation:
    def test_dump_thread_turtle(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        turtle = mm.dump_thread_turtle("t1")
        assert isinstance(turtle, str)
        assert len(turtle) > 0
        assert "@prefix" in turtle

    def test_dump_long_term_turtle(self, memory_manager):
        mm = memory_manager
        mm.store_fact("user", "name", "Alice")
        turtle = mm.dump_long_term_turtle()
        assert isinstance(turtle, str)
        assert len(turtle) > 0

    def test_dump_memory_triples(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.store_fact("user", "name", "Alice")
        triples = mm.dump_memory_triples("t1")
        assert isinstance(triples, list)
        assert all("s" in t and "p" in t and "o" in t for t in triples)

    def test_stats(self, memory_manager):
        mm = memory_manager
        mm.start_thread("t1")
        mm.record_message("t1", HumanMessage("hello"))
        mm.store_fact("user", "name", "Alice")
        stats = mm.stats()
        assert "long_term_triples" in stats
        assert "threads" in stats
        assert "thread_turns" in stats
