"""
mytools.py
==========
User tools for SWKAF Chat — auto-discovered by chat.py.

Just define functions decorated with ``@tool``, and ``chat.py`` finds them
automatically.  No ``--tool`` flags needed anymore.

    python chat.py
    python chat.py --workspace alice

Tools with ``public=True`` (the default) are streamed to the terminal.
Set ``public=False`` for private/internal tools.
"""

from swkaf import tool


@tool(description="Get the current weather for a city")
def get_weather(city: str) -> str:
    """Simulate a weather lookup."""
    db = {
        "nairobi":  "25°C, partly cloudy",
        "london":   "12°C, overcast",
        "new york": "18°C, sunny",
        "tokyo":    "22°C, humid",
    }
    return db.get(city.lower(), f"22°C, clear skies in {city}")


@tool(description="Get the current date and time")
def get_time(timezone: str = "UTC") -> str:
    import datetime
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


@tool(description="Search the web (mock)", public=True)
def web_search(query: str) -> str:
    """Pretend to search — replace with a real API call."""
    return f"[mock] Top result for '{query}': https://example.com"


@tool(description="Calculate a simple expression", public=True)
def calculate(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    allowed = set("0123456789+-*/.() ")
    if not all(c in allowed for c in expression):
        return "[Error] Only numbers and + - * / ( ) allowed"
    try:
        return str(eval(expression))
    except Exception as e:
        return f"[Error] {e}"
