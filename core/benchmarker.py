"""
core/benchmarker.py — Cross-backend LLM benchmarking module.

Runs the same task through multiple LLM backends (OpenAI GPT-4o and
Anthropic Claude) and produces a structured comparison report covering:
  - Latency (wall-clock time per backend)
  - Token cost estimate (based on public pricing)
  - Quality score (from the shared Critic agent)
  - Output length and structure

This is one of the most directly résumé-relevant modules: it surfaces the
kind of empirical data you need when choosing between backends in production.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from crewai import Crew, Process, Task

from agents.base import build_agent, get_llm
from agents.critic import get_critic
from core.reflexion import _parse_critique
from config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Pricing (USD per 1 000 tokens) — update when providers change rates
# ─────────────────────────────────────────────────────────────────────────────

_PRICING: dict[str, dict[str, float]] = {
    "openai": {"input": 0.005, "output": 0.015},   # gpt-4o (as of 2025)
    "anthropic": {"input": 0.003, "output": 0.015}, # claude-3-5-sonnet
}


def _estimate_tokens(text: str) -> int:
    """Rough token count: ~4 chars / token."""
    return max(1, len(text) // 4)


def _cost_usd(backend: str, input_tokens: int, output_tokens: int) -> float:
    pricing = _PRICING.get(backend, {"input": 0.0, "output": 0.0})
    return (
        input_tokens * pricing["input"] / 1000
        + output_tokens * pricing["output"] / 1000
    )


# ─────────────────────────────────────────────────────────────────────────────
# Result dataclass
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BackendResult:
    backend: str
    model_name: str
    output: str
    latency_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    quality_score: float
    verbal_feedback: str
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "model": self.model_name,
            "latency_s": round(self.latency_s, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "quality_score": round(self.quality_score, 3),
            "output_length_chars": len(self.output),
            "error": self.error or None,
        }


@dataclass
class BenchmarkReport:
    task: str
    results: list[BackendResult]
    winner: str                  # backend name with highest quality score
    fastest: str                 # backend name with lowest latency
    cheapest: str                # backend name with lowest cost

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_snippet": self.task[:200],
            "winner_by_quality": self.winner,
            "fastest_backend": self.fastest,
            "cheapest_backend": self.cheapest,
            "results": [r.to_dict() for r in self.results],
        }

    def render_table(self) -> str:
        """Return a human-readable Markdown comparison table."""
        header = (
            "| Backend | Model | Latency (s) | Cost ($) | Quality | Tokens (out) |\n"
            "|---------|-------|-------------|----------|---------|---------------|\n"
        )
        rows = []
        for r in self.results:
            marker = " 🏆" if r.backend == self.winner else ""
            row = (
                f"| {r.backend}{marker} | {r.model_name} "
                f"| {r.latency_s:.2f} | ${r.cost_usd:.5f} "
                f"| {r.quality_score:.2f} | {r.output_tokens} |"
            )
            rows.append(row)
        return header + "\n".join(rows)


# ─────────────────────────────────────────────────────────────────────────────
# Benchmarker
# ─────────────────────────────────────────────────────────────────────────────

class LLMBenchmarker:
    """
    Runs the same task across multiple LLM backends and produces a structured
    comparison report.

    Usage::

        bm = LLMBenchmarker()
        report = bm.run(
            task="Write a Python function to detect palindromes.",
            agent_role="Software Engineer",
            agent_goal="Implement the task cleanly.",
            agent_backstory="Expert Python developer.",
            backends=["openai", "anthropic"],
        )
        print(report.render_table())
    """

    def __init__(self, critic_backend: str | None = None) -> None:
        self._critic = get_critic(backend=critic_backend or settings.default_backend)

    def _run_single(
        self,
        backend: str,
        role: str,
        goal: str,
        backstory: str,
        tools: list,
        task_description: str,
    ) -> BackendResult:
        model_name = (
            settings.openai_model if backend == "openai" else settings.anthropic_model
        )
        error = ""
        output = ""
        quality_score = 0.5
        verbal_feedback = ""
        latency_s = 0.0
        input_tokens = _estimate_tokens(task_description)
        output_tokens = 0

        try:
            agent = build_agent(
                role=role,
                goal=goal,
                backstory=backstory,
                tools=tools,
                backend=backend,
                verbose=False,
            )
            task = Task(
                description=task_description,
                expected_output="A complete, well-structured response.",
                agent=agent,
            )
            crew = Crew(
                agents=[agent],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
                memory=False,
            )

            t0 = time.time()
            result = crew.kickoff()
            latency_s = time.time() - t0
            output = str(result)
            output_tokens = _estimate_tokens(output)

            # ── Quality scoring via the shared Critic ──────────────────────
            critique_task = Task(
                description=(
                    f"Evaluate this output for the task:\n"
                    f"TASK: {task_description[:800]}\n\n"
                    f"OUTPUT:\n{output[:2000]}"
                ),
                expected_output=(
                    "Critique Score: <float>\nVerbal Feedback: <paragraph>"
                ),
                agent=self._critic,
            )
            crit_crew = Crew(
                agents=[self._critic],
                tasks=[critique_task],
                process=Process.sequential,
                verbose=False,
                memory=False,
            )
            crit_result = crit_crew.kickoff()
            quality_score, verbal_feedback = _parse_critique(str(crit_result))

        except Exception as exc:  # noqa: BLE001
            error = str(exc)[:300]
            latency_s = latency_s or 0.0

        cost = _cost_usd(backend, input_tokens, output_tokens)
        return BackendResult(
            backend=backend,
            model_name=model_name,
            output=output,
            latency_s=latency_s,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            quality_score=quality_score,
            verbal_feedback=verbal_feedback,
            error=error,
        )

    def run(
        self,
        task: str,
        agent_role: str,
        agent_goal: str,
        agent_backstory: str,
        tools: list | None = None,
        backends: list[str] | None = None,
    ) -> BenchmarkReport:
        """
        Benchmark the task across the requested backends.

        Args:
            task: Task description string.
            agent_role: Role for the producing agent.
            agent_goal: Goal for the producing agent.
            agent_backstory: Backstory for the producing agent.
            tools: Tools to equip the producing agent with.
            backends: List of backend names.  Defaults to all configured.

        Returns:
            A ``BenchmarkReport`` with per-backend telemetry.
        """
        if backends is None:
            backends = []
            if settings.openai_api_key:
                backends.append("openai")
            if settings.anthropic_api_key:
                backends.append("anthropic")

        if not backends:
            raise RuntimeError("No LLM backends configured.  Set API keys in .env.")

        results: list[BackendResult] = []
        for backend in backends:
            result = self._run_single(
                backend=backend,
                role=agent_role,
                goal=agent_goal,
                backstory=agent_backstory,
                tools=tools or [],
                task_description=task,
            )
            results.append(result)

        valid = [r for r in results if not r.error]
        winner = (
            max(valid, key=lambda r: r.quality_score).backend if valid else backends[0]
        )
        fastest = (
            min(valid, key=lambda r: r.latency_s).backend if valid else backends[0]
        )
        cheapest = (
            min(valid, key=lambda r: r.cost_usd).backend if valid else backends[0]
        )

        return BenchmarkReport(
            task=task,
            results=results,
            winner=winner,
            fastest=fastest,
            cheapest=cheapest,
        )
