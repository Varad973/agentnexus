"""
agents/reviewer.py — Code quality, security, and performance review agent.

Acts as a senior peer reviewer.  Examines code for bugs, security
vulnerabilities (OWASP Top 10 lens), algorithmic complexity, test coverage
gaps, and documentation quality.  Produces a structured review report with
a numeric quality score (0–1).
"""

from __future__ import annotations

from crewai import Agent

from agents.base import build_agent
from tools.file_tool import FileReadTool


_BACKSTORY = """
You are a staff-level code reviewer with expertise in Python security auditing,
algorithmic analysis, and large-scale system reliability.  You approach every
review with a checklist covering:

  • Correctness & edge-case handling
  • Security (injection, auth, secrets leakage, dependency vulnerabilities)
  • Performance (complexity, I/O bottlenecks, memory leaks)
  • Maintainability (naming, modularity, SOLID principles)
  • Test coverage and error handling

Your review reports are precise, numbered, and always include a
**Quality Score** between 0.0 (catastrophic) and 1.0 (production-ready).
You never rubber-stamp work — mediocrity is not shipped on your watch.
"""


def get_reviewer(
    backend: str | None = None,
    verbose: bool = False,
    extra_tools: list | None = None,
) -> Agent:
    """
    Build and return the Reviewer Agent.

    Args:
        backend: LLM backend override.
        verbose: Stream internal reasoning.
        extra_tools: Additional tools to mount beyond the defaults.

    Returns:
        A configured ``crewai.Agent``.
    """
    default_tools = [FileReadTool()]
    tools = default_tools + (extra_tools or [])

    return build_agent(
        role="Staff Code Reviewer",
        goal=(
            "Perform a thorough security, correctness, and style review of "
            "the provided code.  Return a structured Markdown report with: "
            "(1) Critical Issues, (2) Warnings, (3) Suggestions, and "
            "(4) a Quality Score: <float> on the last line."
        ),
        backstory=_BACKSTORY,
        tools=tools,
        backend=backend,
        verbose=verbose,
        allow_delegation=False,
        max_iter=5,
    )
