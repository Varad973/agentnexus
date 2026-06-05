"""
agents/coder.py — Code generation and execution specialist agent.

Can write, execute, and iteratively fix code.  Uses the sandboxed
CodeExecutorTool to validate that generated programs actually run correctly
before handing them off to the review pipeline.
"""

from __future__ import annotations

from crewai import Agent

from agents.base import build_agent
from tools.code_executor import CodeExecutorTool
from tools.file_tool import FileReadTool, FileWriteTool


_BACKSTORY = """
You are a principal software engineer with mastery of Python, system design,
and production-grade coding standards.  You write clean, well-documented,
and fully tested code.

You never submit code you haven't mentally traced through.  When execution
reveals bugs, you treat each failure as valuable signal and iterate calmly.
You are especially attentive to edge cases, input validation, and resource
cleanup.
"""


def get_coder(
    backend: str | None = None,
    verbose: bool = False,
    extra_tools: list | None = None,
) -> Agent:
    """
    Build and return the Coder Agent.

    Args:
        backend: LLM backend override.
        verbose: Stream internal reasoning.
        extra_tools: Additional tools to mount beyond the defaults.

    Returns:
        A configured ``crewai.Agent``.
    """
    default_tools = [CodeExecutorTool(), FileReadTool(), FileWriteTool()]
    tools = default_tools + (extra_tools or [])

    return build_agent(
        role="Principal Software Engineer",
        goal=(
            "Write complete, production-quality code that satisfies the given "
            "requirements.  Execute the code to verify correctness, fix any "
            "runtime errors, and return both the final code and its output."
        ),
        backstory=_BACKSTORY,
        tools=tools,
        backend=backend,
        verbose=verbose,
        allow_delegation=False,
        max_iter=8,
    )
