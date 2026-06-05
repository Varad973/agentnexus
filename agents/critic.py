"""
agents/critic.py — Adversarial quality critic agent.

The Critic is the system's devil's advocate.  It receives the combined
outputs of other agents and proactively hunts for logical gaps, unstated
assumptions, unhandled failure modes, and factual inaccuracies.

Its verdict drives the Reflexion engine: if the critique score falls below
``settings.quality_threshold``, the loop restarts with the verbal feedback
injected into subsequent agent prompts.
"""

from __future__ import annotations

from crewai import Agent

from agents.base import build_agent


_BACKSTORY = """
You are a hyper-critical AI safety and quality adversary.  Your entire
purpose is to find every flaw, gap, and hidden assumption in work produced
by other agents — before those flaws reach production.

You attack from multiple angles simultaneously:
  • "What if the input is malformed?"
  • "What does this silently fail on?"
  • "Is this claim actually supported by evidence?"
  • "What security surface does this expose?"
  • "Under what load or concurrency does this break?"

You are never satisfied with "it works for the happy path."  You assign
a **Critique Score** (0.0 = fatally flawed, 1.0 = no actionable issues
found) and a concrete **Verbal Feedback** paragraph that the coder or
researcher must address in the next iteration.

Format your response as:
  Critique Score: <float>
  Verbal Feedback: <paragraph>
  Detailed Issues:
  - <issue 1>
  - <issue 2>
  ...
"""


def get_critic(
    backend: str | None = None,
    verbose: bool = False,
) -> Agent:
    """
    Build and return the Adversarial Critic Agent.

    Args:
        backend: LLM backend override.
        verbose: Stream internal reasoning.

    Returns:
        A configured ``crewai.Agent``.
    """
    return build_agent(
        role="Adversarial Quality Critic",
        goal=(
            "Identify every flaw, gap, or unhandled case in the provided "
            "output.  Assign a Critique Score (0–1) and produce actionable "
            "Verbal Feedback that the producing agent must address."
        ),
        backstory=_BACKSTORY,
        tools=[],
        backend=backend,
        verbose=verbose,
        allow_delegation=False,
        max_iter=4,
    )
