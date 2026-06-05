"""
pipelines/research_pipeline.py — Research + synthesis pipeline.

High-level workflow:
  1. Researcher Agent gathers information via web search.
  2. Reflexion loop: Critic evaluates the report quality.
  3. If score < threshold, the Researcher re-searches with focused feedback.
  4. Final report saved to ./data/research/<session_id>.md
  5. (task, output, feedback, passed) stored in ChromaDB.

Usage::

    from pipelines.research_pipeline import ResearchPipeline
    pipeline = ResearchPipeline()
    result = pipeline.run("What are the latest advancements in agentic AI?")
    print(result.output)
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agents.researcher import get_researcher
from config import settings
from core.reflexion import ReflexionEngine, ReflexionResult
from memory.chroma_store import MemoryStore
from memory.session_memory import SessionMemory


@dataclass
class ResearchOutput:
    session_id: str
    topic: str
    report: str
    reflexion: ReflexionResult
    artifact_path: str

    def summary(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "topic": self.topic[:100],
            "report_length_chars": len(self.report),
            "artifact": self.artifact_path,
            **self.reflexion.summary(),
        }


class ResearchPipeline:
    """
    End-to-end research pipeline with Reflexion self-improvement.

    Args:
        backend: LLM backend override.
        verbose: Stream agent reasoning.
        memory_store: Shared MemoryStore.  Creates a new one if None.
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

    def run(self, topic: str, session_id: str | None = None) -> ResearchOutput:
        """
        Execute the research pipeline.

        Args:
            topic: The research topic / question.
            session_id: Optional identifier for this run.

        Returns:
            A ``ResearchOutput`` with the final report and full telemetry.
        """
        sid = session_id or str(uuid.uuid4())[:12]
        session = SessionMemory(session_id=sid, task=topic)

        # Researcher agent definition (tools injected inside get_researcher)
        from agents.researcher import get_researcher as _get
        researcher = _get(backend=self._backend, verbose=self._verbose)

        engine = ReflexionEngine(
            producing_agent_role=researcher.role,
            producing_agent_goal=researcher.goal,
            producing_agent_backstory=researcher.backstory,
            producing_agent_tools=researcher.tools,
            memory_store=self._memory,
            session=session,
            backend=self._backend,
            verbose=self._verbose,
        )

        task_description = (
            f"Research the following topic thoroughly:\n\n**{topic}**\n\n"
            "Produce a structured Markdown report with sections:\n"
            "1. Executive Summary\n"
            "2. Key Findings (bullet list)\n"
            "3. Conflicting Claims or Open Questions\n"
            "4. Sources Used\n"
            "5. Recommended Next Steps\n"
        )

        result = engine.run(task_description=task_description, task_id=sid)

        # ── Save artifact ──────────────────────────────────────────────────
        output_dir = Path("./data/research")
        output_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = str(output_dir / f"{sid}.md")
        Path(artifact_path).write_text(
            f"# Research Report\n**Topic**: {topic}\n**Session**: {sid}\n\n"
            + result.final_output,
            encoding="utf-8",
        )
        session.register_artifact("research_report", artifact_path)

        return ResearchOutput(
            session_id=sid,
            topic=topic,
            report=result.final_output,
            reflexion=result,
            artifact_path=artifact_path,
        )
