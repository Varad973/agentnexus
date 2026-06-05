"""
core/reflexion.py — Reflexion self-improvement engine.

Implements a variation of the Reflexion algorithm (Shinn et al., 2023):

  1. An agent (Coder or Researcher) produces an initial output.
  2. The Adversarial Critic evaluates the output and produces:
       - A float ``critique_score`` ∈ [0, 1]
       - A natural-language ``verbal_feedback`` block
  3. If ``critique_score < quality_threshold``:
       - The verbal feedback is **prepended** to the task description.
       - The producing agent re-attempts with awareness of its past mistake.
       - Repeat up to ``max_reflexion_loops`` times.
  4. When the loop terminates (score ≥ threshold or max iterations reached):
       - The (task, final_output, feedback, failed) triple is stored in
         ChromaDB so future tasks benefit from this experience.

Key novelty vs. typical multi-agent setups:
  - Failure patterns persist **across sessions** via vector memory.
  - The Critic's verbal feedback is structured (Score + Paragraph + Bullets)
    so downstream parsing is reliable.
  - The engine exposes per-iteration telemetry for the benchmarker.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from crewai import Task

from agents.base import build_agent, get_llm
from agents.critic import get_critic
from config import settings
from memory.chroma_store import MemoryStore
from memory.session_memory import SessionMemory


# ─────────────────────────────────────────────────────────────────────────────
# Data models
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ReflexionResult:
    """Full outcome of a Reflexion loop run."""

    final_output: str
    iterations: int
    final_score: float
    passed: bool                            # score ≥ threshold
    all_feedbacks: list[str] = field(default_factory=list)
    all_scores: list[float] = field(default_factory=list)
    elapsed_s: float = 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "final_score": round(self.final_score, 3),
            "iterations": self.iterations,
            "elapsed_s": round(self.elapsed_s, 2),
            "score_progression": [round(s, 3) for s in self.all_scores],
        }


# ─────────────────────────────────────────────────────────────────────────────
# Parser helpers
# ─────────────────────────────────────────────────────────────────────────────

_SCORE_PATTERN = re.compile(
    r"(?:Critique Score|Quality Score)\s*[:\-]\s*([0-9]+(?:\.[0-9]+)?)",
    re.IGNORECASE,
)

_FEEDBACK_PATTERN = re.compile(
    r"Verbal Feedback\s*[:\-]\s*(.*?)(?=Detailed Issues:|$)",
    re.IGNORECASE | re.DOTALL,
)


def _parse_critique(text: str) -> tuple[float, str]:
    """
    Extract (score, verbal_feedback) from a Critic agent's output.

    Falls back to (0.5, full_text) if the structured format is missing.
    """
    score_match = _SCORE_PATTERN.search(text)
    score = float(score_match.group(1)) if score_match else 0.5

    feedback_match = _FEEDBACK_PATTERN.search(text)
    feedback = feedback_match.group(1).strip() if feedback_match else text[:500]

    return score, feedback


# ─────────────────────────────────────────────────────────────────────────────
# Reflexion Engine
# ─────────────────────────────────────────────────────────────────────────────

class ReflexionEngine:
    """
    Wraps an agent + critic in a self-improving loop.

    Args:
        producing_agent_role: Role name for the agent doing the work.
        producing_agent_goal: Goal string for the producing agent.
        producing_agent_backstory: Backstory for the producing agent.
        producing_agent_tools: Tools available to the producing agent.
        critic_backend: LLM backend for the Critic (may differ from producer).
        memory_store: ChromaDB store for persisting outcomes.
        session: SessionMemory for short-term event logging.
        max_loops: Override the global ``MAX_REFLEXION_LOOPS`` setting.
        quality_threshold: Override the global ``QUALITY_THRESHOLD`` setting.
        backend: LLM backend for the producing agent.
        verbose: Enable verbose CrewAI output.
    """

    def __init__(
        self,
        producing_agent_role: str,
        producing_agent_goal: str,
        producing_agent_backstory: str,
        producing_agent_tools: list | None = None,
        critic_backend: str | None = None,
        memory_store: MemoryStore | None = None,
        session: SessionMemory | None = None,
        max_loops: int | None = None,
        quality_threshold: float | None = None,
        backend: str | None = None,
        verbose: bool = False,
    ) -> None:
        self._role = producing_agent_role
        self._goal = producing_agent_goal
        self._backstory = producing_agent_backstory
        self._tools = producing_agent_tools or []
        self._memory = memory_store
        self._session = session
        self._max_loops = max_loops or settings.max_reflexion_loops
        self._threshold = quality_threshold or settings.quality_threshold
        self._backend = backend
        self._verbose = verbose
        self._critic = get_critic(backend=critic_backend, verbose=verbose)

    def run(self, task_description: str, task_id: str = "") -> ReflexionResult:
        """
        Execute the Reflexion loop for the given task.

        Returns a ``ReflexionResult`` with the final output and all telemetry.
        """
        start = time.time()
        current_description = task_description
        feedbacks: list[str] = []
        scores: list[float] = []
        final_output = ""
        iteration = 0

        for iteration in range(1, self._max_loops + 1):
            # ── Build producing agent ──────────────────────────────────────
            producer = build_agent(
                role=self._role,
                goal=self._goal,
                backstory=self._backstory,
                tools=self._tools,
                backend=self._backend,
                verbose=self._verbose,
            )

            # ── Run producing agent via a minimal Crew ─────────────────────
            from crewai import Crew, Process

            produce_task = Task(
                description=current_description,
                expected_output=(
                    "A complete, high-quality response that addresses all "
                    "requirements in the task description."
                ),
                agent=producer,
            )
            prod_crew = Crew(
                agents=[producer],
                tasks=[produce_task],
                process=Process.sequential,
                verbose=self._verbose,
                memory=False,
            )
            prod_result = prod_crew.kickoff()
            final_output = str(prod_result)

            if self._session:
                self._session.log_message(
                    sender=self._role,
                    receiver="Adversarial Quality Critic",
                    content=final_output[:300],
                )

            # ── Run Critic ────────────────────────────────────────────────
            critique_task = Task(
                description=(
                    f"Critically evaluate the following output:\n\n"
                    f"---\n{final_output[:3000]}\n---\n\n"
                    f"Original task was:\n{task_description[:1000]}"
                ),
                expected_output=(
                    "Critique Score: <float between 0 and 1>\n"
                    "Verbal Feedback: <one paragraph>\n"
                    "Detailed Issues:\n- <issue 1>\n- <issue 2>"
                ),
                agent=self._critic,
            )
            crit_crew = Crew(
                agents=[self._critic],
                tasks=[critique_task],
                process=Process.sequential,
                verbose=self._verbose,
                memory=False,
            )
            crit_result = crit_crew.kickoff()
            critique_text = str(crit_result)

            score, verbal = _parse_critique(critique_text)
            scores.append(score)
            feedbacks.append(verbal)

            if self._session:
                self._session.log_reflexion(
                    iteration=iteration,
                    agent_role=self._role,
                    output_snippet=final_output[:200],
                    critic_score=score,
                    verbal_feedback=verbal,
                    improved=(iteration > 1 and score > scores[-2] if len(scores) > 1 else False),
                )

            # ── Pass / Fail decision ───────────────────────────────────────
            if score >= self._threshold:
                break  # Quality threshold met — exit loop

            if iteration < self._max_loops:
                # Inject verbal feedback into the next iteration's prompt
                current_description = (
                    f"## Previous Attempt Feedback (iteration {iteration})\n"
                    f"{verbal}\n\n"
                    f"---\n\n"
                    f"## Original Task (revise your previous answer)\n"
                    f"{task_description}"
                )

        # ── Persist to long-term memory ────────────────────────────────────
        passed = scores[-1] >= self._threshold if scores else False
        final_score = scores[-1] if scores else 0.5

        if self._memory:
            self._memory.add(
                task_id=task_id,
                task_text=task_description,
                output=final_output,
                feedback=feedbacks[-1] if feedbacks else "",
                failed=not passed,
                metadata={
                    "agent_role": self._role,
                    "iterations": iteration,
                    "final_score": str(round(final_score, 3)),
                },
            )

        return ReflexionResult(
            final_output=final_output,
            iterations=iteration,
            final_score=final_score,
            passed=passed,
            all_feedbacks=feedbacks,
            all_scores=scores,
            elapsed_s=time.time() - start,
        )
