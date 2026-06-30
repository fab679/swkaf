from __future__ import annotations

import tempfile
import pytest
from pathlib import Path
from swkaf.memory import MemoryManager
from swkaf.tools import SWKAFTool


@pytest.fixture
def tmp_path() -> Path:
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture
def memory_manager(tmp_path: Path) -> MemoryManager:
    lt_path = tmp_path / "long_term.ttl"
    threads_dir = tmp_path / "threads"
    mm = MemoryManager(str(lt_path), auto_save=True, threads_dir=str(threads_dir))
    return mm


@pytest.fixture
def sample_tool() -> SWKAFTool:
    def get_weather(city: str) -> str:
        return f"Sunny, 25°C in {city}"
    return SWKAFTool(get_weather, description="Get weather for a city")
