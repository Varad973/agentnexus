"""
memory/session_memory.py — In-memory session state manager.

Tracks the full agent communication log for a single pipeline run:
which agent said what to which agent, timestamps, token estimates, and the
running output chain.  This is the "short-term memory" complement to the
persistent ChromaDB store.

The session log is serialisable to JSON, making it easy to stream to the
WebSocket API or write to disk for post-mortem analysis.
"""

from __future__ import annotations

import time
import json
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentMessage:
    """A single inter-agent communication event."""

    sender: str
    receiver: str
    content: str
    timestamp: float = field(default_factory=time.time)
    tokens_estimate: int = 0
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.message_id,
            "sender": self.sender,
            "receiver": self.receiver,
            "content": self.content[:500],  # truncate for logs
            "timestamp": self.timestamp,
            "tokens_estimate": self.tokens_estimate,
        }


@dataclass
class ReflexionEntry:
    """Records one iteration of the Reflexion self-improvement loop."""

    iteration: int
    agent_role: str
    output_snippet: str
    critic_score: float
    verbal_feedback: str
    improved: bool
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "iteration": self.iteration,
            "agent": self.agent_role,
            "output_snippet": self.output_snippet[:300],
            "critic_score": self.critic_score,
            "verbal_feedback": self.verbal_feedback[:400],
            "improved": self.improved,
            "timestamp": self.timestamp,
        }


class SessionMemory:
    """
    Maintains all short-term state for a single pipeline run.

    Usage::

        mem = SessionMemory(session_id="my-run-001", task="research X")
        mem.log_message("Researcher", "Coder", "Here is my report...")
        mem.log_reflexion(1, "Coder", "...", 0.6, "Fix edge case", False)
        mem.set_output("research", "Final synthesis text")
        print(mem.to_json())
    """

    def __init__(self, session_id: str | None = None, task: str = "") -> None:
        self.session_id: str = session_id or str(uuid.uuid4())[:12]
        self.task: str = task
        self.start_time: float = time.time()

        self._messages: list[AgentMessage] = []
        self._reflexion_log: list[ReflexionEntry] = []
        self._outputs: dict[str, str] = {}          # stage → output text
        self._artifacts: dict[str, str] = {}        # name → file path

    # ── Logging ───────────────────────────────────────────────────────────────

    def log_message(
        self,
        sender: str,
        receiver: str,
        content: str,
        tokens_estimate: int = 0,
    ) -> None:
        self._messages.append(
            AgentMessage(sender, receiver, content, tokens_estimate=tokens_estimate)
        )

    def log_reflexion(
        self,
        iteration: int,
        agent_role: str,
        output_snippet: str,
        critic_score: float,
        verbal_feedback: str,
        improved: bool,
    ) -> None:
        self._reflexion_log.append(
            ReflexionEntry(
                iteration=iteration,
                agent_role=agent_role,
                output_snippet=output_snippet,
                critic_score=critic_score,
                verbal_feedback=verbal_feedback,
                improved=improved,
            )
        )

    def set_output(self, stage: str, text: str) -> None:
        """Store the final output for a named pipeline stage."""
        self._outputs[stage] = text

    def register_artifact(self, name: str, path: str) -> None:
        """Track a file artifact produced by the pipeline."""
        self._artifacts[name] = path

    # ── Accessors ─────────────────────────────────────────────────────────────

    @property
    def messages(self) -> list[AgentMessage]:
        return list(self._messages)

    @property
    def reflexion_log(self) -> list[ReflexionEntry]:
        return list(self._reflexion_log)

    def get_output(self, stage: str, default: str = "") -> str:
        return self._outputs.get(stage, default)

    def elapsed_s(self) -> float:
        return round(time.time() - self.start_time, 2)

    # ── Serialisation ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "task": self.task,
            "elapsed_s": self.elapsed_s(),
            "messages": [m.to_dict() for m in self._messages],
            "reflexion_log": [r.to_dict() for r in self._reflexion_log],
            "outputs": self._outputs,
            "artifacts": self._artifacts,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def communication_graph(self) -> dict[str, list[str]]:
        """
        Return an adjacency-list representation of agent communications.
        Useful for visualising the agent interaction graph.
        """
        graph: dict[str, list[str]] = {}
        for msg in self._messages:
            graph.setdefault(msg.sender, [])
            if msg.receiver not in graph[msg.sender]:
                graph[msg.sender].append(msg.receiver)
        return graph
