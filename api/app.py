"""
api/app.py — FastAPI server with WebSocket streaming.

Endpoints:
  POST /run/research     — Run the research pipeline
  POST /run/code         — Run the code pipeline
  POST /benchmark        — Run cross-backend benchmark
  GET  /memory/count     — Return number of stored memories
  DELETE /memory/clear   — Clear all stored memories
  GET  /metrics          — Per-agent runtime metrics
  WS   /ws/{session_id}  — Stream agent events in real time

WebSocket protocol:
  Server sends JSON objects: {"type": "agent_msg"|"reflexion"|"done", "data": {...}}
"""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agents.base import all_metrics
from config import settings
from memory.chroma_store import MemoryStore
from pipelines.code_pipeline import CodePipeline
from pipelines.research_pipeline import ResearchPipeline
from core.benchmarker import LLMBenchmarker


app = FastAPI(
    title="AgentNexus API",
    description=(
        "Multi-agent AI platform with Reflexion self-improvement, "
        "ChromaDB long-term memory, and cross-LLM benchmarking."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Shared singletons
_memory_store = MemoryStore()
_ws_connections: dict[str, WebSocket] = {}


# ─────────────────────────────────────────────────────────────────────────────
# Request / Response models
# ─────────────────────────────────────────────────────────────────────────────

class ResearchRequest(BaseModel):
    topic: str
    backend: str | None = None
    verbose: bool = False


class CodeRequest(BaseModel):
    task: str
    backend: str | None = None
    verbose: bool = False


class BenchmarkRequest(BaseModel):
    task: str
    agent_role: str = "Software Engineer"
    agent_goal: str = "Implement the requested task cleanly and correctly."
    agent_backstory: str = "Expert software engineer with deep Python knowledge."
    backends: list[str] | None = None


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": "1.0.0"}


@app.post("/run/research")
async def run_research(req: ResearchRequest) -> dict[str, Any]:
    """Run the research pipeline and return the full output."""
    try:
        pipeline = ResearchPipeline(
            backend=req.backend,
            verbose=req.verbose,
            memory_store=_memory_store,
        )
        output = pipeline.run(topic=req.topic)
        return {
            "status": "success",
            "summary": output.summary(),
            "report": output.report,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/run/code")
async def run_code(req: CodeRequest) -> dict[str, Any]:
    """Run the code pipeline and return the generated code + review."""
    try:
        pipeline = CodePipeline(
            backend=req.backend,
            verbose=req.verbose,
            memory_store=_memory_store,
        )
        output = pipeline.run(task=req.task)
        return {
            "status": "success",
            "summary": output.summary(),
            "code": output.final_code,
            "review": output.review_report,
            "critic": output.critic_verdict,
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/benchmark")
async def run_benchmark(req: BenchmarkRequest) -> dict[str, Any]:
    """Benchmark the task across multiple LLM backends."""
    try:
        bm = LLMBenchmarker()
        report = bm.run(
            task=req.task,
            agent_role=req.agent_role,
            agent_goal=req.agent_goal,
            agent_backstory=req.agent_backstory,
            backends=req.backends,
        )
        return {
            "status": "success",
            "report": report.to_dict(),
            "table": report.render_table(),
        }
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/memory/count")
async def memory_count() -> dict[str, int]:
    return {"count": _memory_store.count()}


@app.delete("/memory/clear")
async def memory_clear() -> dict[str, str]:
    _memory_store.clear()
    return {"status": "cleared"}


@app.get("/metrics")
async def get_metrics() -> dict[str, Any]:
    return {"metrics": all_metrics()}


# ─────────────────────────────────────────────────────────────────────────────
# WebSocket — real-time agent event stream
# ─────────────────────────────────────────────────────────────────────────────

@app.websocket("/ws/{session_id}")
async def websocket_endpoint(websocket: WebSocket, session_id: str) -> None:
    """
    Stream agent events in real time.

    The client sends a JSON message to kick off a pipeline:
    {"type": "research", "topic": "..."}  or
    {"type": "code", "task": "..."}

    The server streams back JSON frames:
    {"type": "agent_msg", "data": {...}}
    {"type": "reflexion", "data": {...}}
    {"type": "done", "data": {...}}
    """
    await websocket.accept()
    _ws_connections[session_id] = websocket

    async def send(event_type: str, data: Any) -> None:
        try:
            await websocket.send_text(
                json.dumps({"type": event_type, "data": data})
            )
        except Exception:  # noqa: BLE001
            pass

    try:
        raw = await websocket.receive_text()
        msg = json.loads(raw)
        pipeline_type = msg.get("type", "")

        await send("status", {"message": f"Starting {pipeline_type} pipeline..."})

        if pipeline_type == "research":
            topic = msg.get("topic", "")
            if not topic:
                await send("error", {"message": "Missing 'topic' field."})
                return

            await send("status", {"message": "Initialising research pipeline..."})
            pipeline = ResearchPipeline(memory_store=_memory_store)

            # Run in executor to avoid blocking the event loop
            loop = asyncio.get_event_loop()
            output = await loop.run_in_executor(None, pipeline.run, topic, session_id)

            await send("done", output.summary())

        elif pipeline_type == "code":
            task = msg.get("task", "")
            if not task:
                await send("error", {"message": "Missing 'task' field."})
                return

            await send("status", {"message": "Initialising code pipeline..."})
            pipeline = CodePipeline(memory_store=_memory_store)

            loop = asyncio.get_event_loop()
            output = await loop.run_in_executor(None, pipeline.run, task, session_id)

            await send("done", output.summary())

        else:
            await send("error", {"message": f"Unknown pipeline type: {pipeline_type!r}"})

    except WebSocketDisconnect:
        pass
    except json.JSONDecodeError:
        await send("error", {"message": "Invalid JSON received."})
    finally:
        _ws_connections.pop(session_id, None)
