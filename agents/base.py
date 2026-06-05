"""
agents/base.py — LLM factory, agent builder, and per-agent metrics.

Uses CrewAI's native LLM class (backed by LiteLLM) so any provider —
Gemini, OpenAI, Anthropic — works without manual LangChain wiring.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from crewai import Agent, LLM

from config import settings


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentMetrics:
    """Accumulates per-agent runtime statistics across a session."""

    calls: int = 0
    total_latency_s: float = 0.0
    total_tokens: int = 0
    failures: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)

    def record(
        self,
        latency_s: float,
        tokens: int = 0,
        failed: bool = False,
        task_snippet: str = "",
    ) -> None:
        self.calls += 1
        self.total_latency_s += latency_s
        self.total_tokens += tokens
        if failed:
            self.failures += 1
        self.history.append(
            {
                "latency_s": round(latency_s, 3),
                "tokens": tokens,
                "failed": failed,
                "task": task_snippet[:80],
            }
        )

    @property
    def avg_latency_s(self) -> float:
        return self.total_latency_s / self.calls if self.calls else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "calls": self.calls,
            "avg_latency_s": round(self.avg_latency_s, 3),
            "total_tokens": self.total_tokens,
            "failure_rate": round(self.failures / max(self.calls, 1), 3),
        }


# Global registry so pipelines can pull aggregate stats at any time
_metrics_registry: dict[str, AgentMetrics] = {}


def get_metrics(agent_role: str) -> AgentMetrics:
    if agent_role not in _metrics_registry:
        _metrics_registry[agent_role] = AgentMetrics()
    return _metrics_registry[agent_role]


def all_metrics() -> dict[str, dict[str, Any]]:
    return {role: m.summary() for role, m in _metrics_registry.items()}


# ─────────────────────────────────────────────────────────────────────────────
# LLM Factory — uses CrewAI's LLM (LiteLLM under the hood)
# ─────────────────────────────────────────────────────────────────────────────

def get_llm(backend: str | None = None, temperature: float | None = None) -> LLM:
    """
    Return a CrewAI LLM instance for the requested backend.

    CrewAI's LLM class uses LiteLLM, so model strings follow LiteLLM format:
      gemini  → "gemini/gemini-1.5-pro"
      openai  → "gpt-4o"
      anthropic → "anthropic/claude-3-5-sonnet-20241022"

    Args:
        backend: "gemini", "openai", or "anthropic".
        temperature: Sampling temperature override.

    Returns:
        A configured crewai.LLM instance.
    """
    backend = backend or settings.default_backend
    temp = temperature if temperature is not None else settings.temperature

    if backend == "gemini":
        if not settings.google_api_key:
            raise ValueError("GOOGLE_API_KEY is not set. Add it to your .env file.")
        # LiteLLM reads GOOGLE_API_KEY from environment
        os.environ["GOOGLE_API_KEY"] = settings.google_api_key
        return LLM(
            model=f"gemini/{settings.gemini_model}",
            temperature=temp,
            api_key=settings.google_api_key,
        )

    if backend == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is not set. Add it to your .env file.")
        os.environ["OPENAI_API_KEY"] = settings.openai_api_key
        return LLM(
            model=settings.openai_model,
            temperature=temp,
            api_key=settings.openai_api_key,
        )

    if backend == "anthropic":
        if not settings.anthropic_api_key:
            raise ValueError("ANTHROPIC_API_KEY is not set. Add it to your .env file.")
        os.environ["ANTHROPIC_API_KEY"] = settings.anthropic_api_key
        return LLM(
            model=f"anthropic/{settings.anthropic_model}",
            temperature=temp,
            api_key=settings.anthropic_api_key,
        )

    raise ValueError(
        f"Unknown backend {backend!r}. Choose 'gemini', 'openai', or 'anthropic'."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Agent Builder
# ─────────────────────────────────────────────────────────────────────────────

def build_agent(
    role: str,
    goal: str,
    backstory: str,
    tools: list | None = None,
    backend: str | None = None,
    temperature: float | None = None,
    verbose: bool = False,
    allow_delegation: bool = False,
    max_iter: int = 5,
) -> Agent:
    """
    Convenience wrapper that constructs a CrewAI Agent with a configured LLM.
    """
    llm = get_llm(backend=backend, temperature=temperature)
    get_metrics(role)

    return Agent(
        role=role,
        goal=goal,
        backstory=backstory,
        tools=tools or [],
        llm=llm,
        verbose=verbose,
        allow_delegation=allow_delegation,
        max_iter=max_iter,
    )
