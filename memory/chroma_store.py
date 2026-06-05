"""
memory/chroma_store.py — Persistent vector memory backed by ChromaDB.

AgentNexus uses two classes of memory:

  1. **Episodic memory** (this module): task inputs/outputs + their verbal
     feedback are embedded and stored permanently.  Semantically similar
     past experiences are retrieved at the start of each new task and
     injected as "learned context" into agent prompts.

  2. **Failure memory**: when the Reflexion engine rejects an output, the
     (task, output, feedback) triple is stored with a ``failed=True`` tag.
     Future tasks retrieve these entries as "known pitfalls to avoid".

The combination gives the system a form of cross-session institutional
memory: it gets smarter at recognising its own blind spots over time.
"""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config import settings


class MemoryStore:
    """
    Thin wrapper around a ChromaDB collection with sentence-transformer
    embeddings.

    Typical usage::

        store = MemoryStore()
        store.add("task-xyz", "Summarise latest LLM research", output="...",
                  metadata={"pipeline": "research"})
        memories = store.query("LLM benchmarking survey", top_k=3)
    """

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
        )
        self._collection = self._client.get_or_create_collection(
            name=settings.memory_collection,
            metadata={"hnsw:space": "cosine"},
        )
        self._embedder = SentenceTransformer(settings.embedding_model)

    # ── Write ─────────────────────────────────────────────────────────────────

    def add(
        self,
        task_id: str,
        task_text: str,
        output: str = "",
        feedback: str = "",
        failed: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """
        Embed and persist a task experience.

        Args:
            task_id: Unique identifier (auto-generated if empty).
            task_text: The raw task description / prompt.
            output: Agent's final output string.
            feedback: Critic's verbal feedback (empty for successful runs).
            failed: Set ``True`` when the Reflexion loop rejected the output.
            metadata: Arbitrary key-value tags stored alongside the embedding.
        """
        doc_id = task_id or str(uuid.uuid4())
        document = f"TASK: {task_text}\nOUTPUT: {output}\nFEEDBACK: {feedback}"
        embedding = self._embedder.encode(document).tolist()

        meta = {
            "task_id": doc_id,
            "failed": str(failed),
            "timestamp": datetime.utcnow().isoformat(),
            **(metadata or {}),
        }

        self._collection.upsert(
            ids=[doc_id],
            embeddings=[embedding],
            documents=[document],
            metadatas=[meta],
        )

    # ── Read ──────────────────────────────────────────────────────────────────

    def query(
        self,
        query_text: str,
        top_k: int | None = None,
        only_failures: bool = False,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most semantically similar past experiences.

        Args:
            query_text: The current task description to compare against.
            top_k: Number of results to return.
            only_failures: If True, restrict results to failed runs.

        Returns:
            List of dicts, each with keys ``document``, ``metadata``,
            ``distance``.
        """
        k = top_k or settings.top_k_memories
        embedding = self._embedder.encode(query_text).tolist()

        where_filter: dict[str, Any] | None = (
            {"failed": "True"} if only_failures else None
        )

        results = self._collection.query(
            query_embeddings=[embedding],
            n_results=k,
            where=where_filter,
        )

        memories: list[dict[str, Any]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            memories.append(
                {"document": doc, "metadata": meta, "distance": round(dist, 4)}
            )
        return memories

    def build_context_prompt(self, query_text: str) -> str:
        """
        Build a natural-language memory injection string for agent prompts.

        Retrieves relevant past experiences (including failures) and formats
        them as a concise "lessons learned" block.

        Returns:
            A formatted string ready to prepend to any agent's task
            description.
        """
        memories = self.query(query_text)
        failures = self.query(query_text, only_failures=True, top_k=2)

        if not memories and not failures:
            return ""

        lines = ["## Relevant Past Experiences\n"]
        for i, m in enumerate(memories, 1):
            lines.append(
                f"**Memory {i}** (similarity distance {m['distance']}):\n"
                f"{m['document'][:400]}...\n"
            )

        if failures:
            lines.append("\n## Known Failure Patterns to Avoid\n")
            for j, f in enumerate(failures, 1):
                fb = f["metadata"].get("feedback", "")
                lines.append(
                    f"**Past Failure {j}**: {f['document'][:200]}...\n"
                    f"*Feedback given*: {fb[:200]}\n"
                )

        return "\n".join(lines)

    # ── Utilities ─────────────────────────────────────────────────────────────

    def count(self) -> int:
        """Return the total number of stored memories."""
        return self._collection.count()

    def clear(self) -> None:
        """Delete all stored memories (irreversible)."""
        self._client.delete_collection(settings.memory_collection)
        self._collection = self._client.get_or_create_collection(
            name=settings.memory_collection,
            metadata={"hnsw:space": "cosine"},
        )
