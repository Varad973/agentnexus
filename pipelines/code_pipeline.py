"""
pipelines/code_pipeline.py — Code generation + adversarial review pipeline.

Workflow:
  1. **Coder** generates or refactors the requested code and executes it.
  2. **Reviewer** performs a structured security + quality review.
  3. **Critic** challenges both the code and the review in an adversarial step.
  4. If Critic score < threshold, Coder revises with combined feedback.
  5. Final output: reviewed code + annotated review report + patch diff.
  6. All artefacts stored under ./data/code/<session_id>/

The adversarial debate between Coder (defends) and Critic (attacks) is what
makes this pipeline distinct — most code-review pipelines skip the adversarial
step and miss an entire class of subtle bugs.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from crewai import Crew, Process, Task

from agents.coder import get_coder
from agents.reviewer import get_reviewer
from agents.critic import get_critic
from config import settings
from core.reflexion import ReflexionEngine, ReflexionResult
from memory.chroma_store import MemoryStore
from memory.session_memory import SessionMemory


@dataclass
class CodePipelineOutput:
    session_id: str
    task: str
    final_code: str
    review_report: str
    critic_verdict: str
    reflexion: ReflexionResult
    artifacts: dict[str, str]

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "task": self.task[:100],
            "code_length_chars": len(self.final_code),
            "artifacts": list(self.artifacts.keys()),
            **self.reflexion.summary(),
        }


class CodePipeline:
    """
    Full code-generation → review → adversarial critique pipeline.

    Args:
        backend: LLM backend for all agents.
        verbose: Stream agent reasoning.
        memory_store: Shared persistent memory.
    """

    def __init__(
        self,
        backend: str | None = None,
        verbose: bool = False,
        memory_store: MemoryStore | None = None,
    ) -> None:
        self._backend = backend
        self._verbose = verbose
        self._memory = memory_store or MemoryStore()

    def run(self, task: str, session_id: str | None = None) -> CodePipelineOutput:
        """
        Execute the full code pipeline.

        Args:
            task: Natural-language description of what to code or review.
            session_id: Optional identifier for this run.

        Returns:
            ``CodePipelineOutput`` with all artefacts and telemetry.
        """
        sid = session_id or str(uuid.uuid4())[:12]
        session = SessionMemory(session_id=sid, task=task)

        # ── Step 1: Coder + Reflexion ──────────────────────────────────────
        coder = get_coder(backend=self._backend, verbose=self._verbose)
        coder_engine = ReflexionEngine(
            producing_agent_role=coder.role,
            producing_agent_goal=coder.goal,
            producing_agent_backstory=coder.backstory,
            producing_agent_tools=coder.tools,
            memory_store=self._memory,
            session=session,
            backend=self._backend,
            verbose=self._verbose,
        )

        code_task_desc = (
            f"Implement the following in Python:\n\n{task}\n\n"
            "Requirements:\n"
            "- Write clean, well-commented code\n"
            "- Include type hints\n"
            "- Add docstrings for all public functions/classes\n"
            "- Include a brief usage example at the bottom\n"
            "- Execute the code to confirm it runs without errors\n"
        )
        code_result = coder_engine.run(
            task_description=code_task_desc, task_id=f"{sid}-code"
        )
        session.set_output("code", code_result.final_output)

        # ── Step 2: Reviewer ───────────────────────────────────────────────
        reviewer = get_reviewer(backend=self._backend, verbose=self._verbose)
        review_task = Task(
            description=(
                f"Review the following Python code for correctness, security, "
                f"performance, and maintainability:\n\n"
                f"```python\n{code_result.final_output[:4000]}\n```\n\n"
                f"Original requirement: {task}"
            ),
            expected_output=(
                "A structured Markdown review with:\n"
                "## Critical Issues\n## Warnings\n## Suggestions\n"
                "Quality Score: <float 0-1>"
            ),
            agent=reviewer,
        )
        review_crew = Crew(
            agents=[reviewer],
            tasks=[review_task],
            process=Process.sequential,
            verbose=self._verbose,
            memory=False,
        )
        review_result = review_crew.kickoff()
        review_report = str(review_result)
        session.set_output("review", review_report)
        session.log_message(reviewer.role, "Adversarial Quality Critic", review_report[:200])

        # ── Step 3: Adversarial Critic final verdict ───────────────────────
        critic = get_critic(backend=self._backend, verbose=self._verbose)
        critic_task = Task(
            description=(
                "You have access to:\n"
                f"1. The CODE:\n```python\n{code_result.final_output[:2000]}\n```\n\n"
                f"2. The REVIEW:\n{review_report[:1500]}\n\n"
                "Attack both the code AND the review.  Find what the reviewer missed. "
                "Assign an overall Critique Score."
            ),
            expected_output=(
                "Critique Score: <float>\nVerbal Feedback: <paragraph>\n"
                "Detailed Issues:\n- <issue>"
            ),
            agent=critic,
        )
        critic_crew = Crew(
            agents=[critic],
            tasks=[critic_task],
            process=Process.sequential,
            verbose=self._verbose,
            memory=False,
        )
        critic_result = critic_crew.kickoff()
        critic_verdict = str(critic_result)
        session.set_output("critic_verdict", critic_verdict)

        # ── Save artefacts ─────────────────────────────────────────────────
        out_dir = Path(f"./data/code/{sid}")
        out_dir.mkdir(parents=True, exist_ok=True)
        artifacts: dict[str, str] = {}

        code_path = str(out_dir / "solution.py")
        review_path = str(out_dir / "review.md")
        critic_path = str(out_dir / "critic_verdict.md")
        session_path = str(out_dir / "session.json")

        Path(code_path).write_text(code_result.final_output, encoding="utf-8")
        Path(review_path).write_text(review_report, encoding="utf-8")
        Path(critic_path).write_text(critic_verdict, encoding="utf-8")
        Path(session_path).write_text(session.to_json(), encoding="utf-8")

        artifacts.update(
            {
                "solution": code_path,
                "review": review_path,
                "critic_verdict": critic_path,
                "session_log": session_path,
            }
        )

        return CodePipelineOutput(
            session_id=sid,
            task=task,
            final_code=code_result.final_output,
            review_report=review_report,
            critic_verdict=critic_verdict,
            reflexion=code_result,
            artifacts=artifacts,
        )
