"""
core/crew_builder.py — CrewAI crew factory with memory-augmented tasks.

Provides ``build_crew()``, which:
  1. Queries the MemoryStore for relevant past experiences.
  2. Injects "lessons learned" into each task description.
  3. Assembles a CrewAI ``Crew`` ready to run.

The memory injection is the key novelty here: the crew literally starts each
job with the knowledge of what went right and wrong on similar past jobs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from crewai import Agent, Crew, Process, Task

from memory.chroma_store import MemoryStore


@dataclass
class TaskSpec:
    """Declarative description of a single crew task."""

    name: str
    description: str
    expected_output: str
    agent_key: str          # matches a key in the agents dict
    context_tasks: list[str] = None  # list of task names this depends on

    def __post_init__(self) -> None:
        self.context_tasks = self.context_tasks or []


def build_crew(
    agents: dict[str, Agent],
    task_specs: list[TaskSpec],
    memory_store: MemoryStore | None = None,
    process: Process = Process.sequential,
    verbose: bool = True,
    inject_memory: bool = True,
) -> tuple[Crew, list[Task]]:
    """
    Construct a CrewAI ``Crew`` from declarative task specs.

    Memory injection workflow:
      - For each task, query ChromaDB for semantically similar past runs.
      - Prepend a "Lessons Learned" block to the task description so agents
        know what pitfalls to avoid before they even start.

    Args:
        agents: Mapping of string keys to CrewAI Agent instances.
        task_specs: Ordered list of ``TaskSpec`` objects.
        memory_store: MemoryStore instance.  Skip injection if None.
        process: ``Process.sequential`` or ``Process.hierarchical``.
        verbose: Forward to ``Crew(verbose=...)``.
        inject_memory: Set False to disable memory injection (useful for
                       benchmarking clean runs).

    Returns:
        A ``(Crew, tasks)`` tuple.
    """
    task_objects: dict[str, Task] = {}

    for spec in task_specs:
        if spec.agent_key not in agents:
            raise KeyError(
                f"Agent key {spec.agent_key!r} not found.  "
                f"Available: {list(agents.keys())}"
            )

        description = spec.description

        # ── Memory augmentation ────────────────────────────────────────────
        if inject_memory and memory_store is not None:
            context_prompt = memory_store.build_context_prompt(spec.description)
            if context_prompt:
                description = f"{context_prompt}\n\n---\n\n## Current Task\n{spec.description}"

        # ── Resolve inter-task context ─────────────────────────────────────
        context_refs = [
            task_objects[name]
            for name in spec.context_tasks
            if name in task_objects
        ]

        task = Task(
            description=description,
            expected_output=spec.expected_output,
            agent=agents[spec.agent_key],
            context=context_refs or None,
        )
        task_objects[spec.name] = task

    crew = Crew(
        agents=list(agents.values()),
        tasks=list(task_objects.values()),
        process=process,
        verbose=verbose,
        memory=False,  # We manage memory externally via ChromaDB
    )

    return crew, list(task_objects.values())


def quick_crew(
    agent: Agent,
    task_description: str,
    expected_output: str,
    memory_store: MemoryStore | None = None,
) -> Crew:
    """
    One-liner convenience function for single-agent single-task crews.
    Useful for quick tests and the benchmarking module.
    """
    spec = TaskSpec(
        name="task",
        description=task_description,
        expected_output=expected_output,
        agent_key="agent",
    )
    crew, _ = build_crew(
        agents={"agent": agent},
        task_specs=[spec],
        memory_store=memory_store,
        verbose=False,
    )
    return crew
