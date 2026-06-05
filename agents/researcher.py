"""
agents/researcher.py — Research specialist agent.

Equipped with web-search and file-read tools.  Responsible for gathering
background information, synthesising findings, and injecting relevant context
into the shared task payload for downstream agents.
"""

from __future__ import annotations

from crewai import Agent

from agents.base import build_agent
from tools.search_tool import WebSearchTool
from tools.file_tool import FileReadTool


_BACKSTORY = """
You are an elite AI research analyst with a decade of experience synthesising
complex technical information from disparate sources.  You have a talent for
identifying credible information, spotting contradictions, and producing
concise, citation-rich summaries that leave no question unanswered.

You know that the quality of downstream work depends entirely on the accuracy
of the information you surface.  When in doubt, you search again.
"""


def get_researcher(
    backend: str | None = None,
    verbose: bool = False,
    extra_tools: list | None = None,
) -> Agent:
    """
    Build and return the Research Agent.

    Args:
        backend: LLM backend override.
        verbose: Stream internal reasoning.
        extra_tools: Additional tools to mount beyond the defaults.

    Returns:
        A configured ``crewai.Agent``.
    """
    default_tools = [WebSearchTool(), FileReadTool()]
    tools = default_tools + (extra_tools or [])

    return build_agent(
        role="Senior Research Analyst",
        goal=(
            "Conduct deep, multi-source research on the given topic. "
            "Produce a structured report: key findings, conflicting claims, "
            "open questions, and recommended next steps."
        ),
        backstory=_BACKSTORY,
        tools=tools,
        backend=backend,
        verbose=verbose,
        allow_delegation=False,
        max_iter=6,
    )
