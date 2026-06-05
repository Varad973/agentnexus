"""
tools/search_tool.py — DuckDuckGo web-search tool for CrewAI agents.

Wraps the ``duckduckgo_search`` library as a CrewAI-compatible ``BaseTool``
so any agent can invoke web search without touching LLM APIs.

Results are returned as a formatted Markdown string with title, URL, and
snippet for each hit.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    from crewai import tool as _tool_decorator  # older crewai fallback

from duckduckgo_search import DDGS

from config import settings


class _SearchInput(BaseModel):
    query: str = Field(description="The search query to look up on the web.")
    max_results: int = Field(
        default=5,
        description="Maximum number of results to return.",
        ge=1,
        le=20,
    )


class WebSearchTool(BaseTool):
    """
    DuckDuckGo search tool.

    Returns structured search results as a Markdown-formatted string.
    Falls back to an error message rather than raising, so the agent can
    self-recover.
    """

    name: str = "Web Search"
    description: str = (
        "Search the web for up-to-date information. "
        "Input: a plain-language search query. "
        "Returns: top search results with title, URL, and snippet."
    )
    args_schema: type[BaseModel] = _SearchInput

    def _run(self, query: str, max_results: int = 5) -> str:
        effective_limit = min(max_results, settings.max_search_results)
        try:
            with DDGS() as ddgs:
                hits = list(
                    ddgs.text(query, max_results=effective_limit)
                )
        except Exception as exc:  # noqa: BLE001
            return f"[WebSearchTool] Error performing search: {exc}"

        if not hits:
            return f"[WebSearchTool] No results found for query: '{query}'"

        lines = [f"## Search Results for: '{query}'\n"]
        for i, hit in enumerate(hits, 1):
            title = hit.get("title", "No title")
            url = hit.get("href", "")
            snippet = hit.get("body", "No snippet available.")
            lines.append(
                f"**{i}. {title}**\n"
                f"URL: {url}\n"
                f"Snippet: {snippet}\n"
            )
        return "\n".join(lines)
