# AgentNexus 🤖

> **Reflexion-Augmented Multi-Agent Intelligence Platform**  
> LangChain · CrewAI · AutoGen · ChromaDB · FastAPI

---

## What Makes This Different

Most multi-agent repos wire agents together and call it done.  AgentNexus adds three things that are rarely seen together:

| Feature | What it does |
|---|---|
| **Reflexion Loop** | When the Critic rejects an output, verbal feedback is injected back into the producing agent's prompt.  The agent retries aware of its own mistakes. |
| **Institutional Memory** | Failure patterns persist *across sessions* in ChromaDB.  Future tasks retrieve similar past failures and proactively avoid them. |
| **Cross-LLM Benchmarker** | Same task, GPT-4o vs Claude — latency, token cost, quality score, side-by-side Markdown table. |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                        CLI / API                            │
│              typer + rich    FastAPI + WebSocket            │
└──────────────────────────────┬──────────────────────────────┘
                               │
          ┌────────────────────┼────────────────────┐
          ▼                    ▼                    ▼
   Research Pipeline    Code Pipeline         Benchmarker
          │                    │                    │
   ┌──────▼──────┐    ┌────────▼────────┐          │
   │ Researcher  │    │   Coder Agent   │    All backends
   │   Agent     │    │ + Code Executor │    run same task
   └──────┬──────┘    └────────┬────────┘          │
          │                    │                    │
          └─────────┬──────────┘                   │
                    ▼                               │
           ┌────────────────┐                       │
           │ Reflexion      │◄──────────────────────┘
           │ Engine         │
           │ (loops 1–3×)   │
           └────────┬───────┘
                    │ verbal feedback on failure
                    ▼
           ┌────────────────┐
           │ Adversarial    │  Critique Score + Verbal Feedback
           │ Critic Agent   │  (structured output parsed by regex)
           └────────┬───────┘
                    │ persist (task, output, feedback, pass/fail)
                    ▼
           ┌────────────────┐
           │   ChromaDB     │  vector embeddings via
           │ Memory Store   │  sentence-transformers
           └────────────────┘
```

---

## Project Structure

```
agentnexus/
├── agents/
│   ├── base.py            # LLM factory, AgentMetrics, build_agent()
│   ├── researcher.py      # Web search + synthesis
│   ├── coder.py           # Code gen + execution
│   ├── reviewer.py        # Security + quality review
│   └── critic.py          # Adversarial quality critic
│
├── core/
│   ├── crew_builder.py    # CrewAI crew factory with memory injection
│   ├── reflexion.py       # Self-improvement loop (Reflexion paper)
│   └── benchmarker.py     # Multi-LLM A/B benchmarking
│
├── memory/
│   ├── chroma_store.py    # ChromaDB persistent vector memory
│   └── session_memory.py  # Short-term session state + comm graph
│
├── tools/
│   ├── search_tool.py     # DuckDuckGo web search (CrewAI BaseTool)
│   ├── code_executor.py   # Sandboxed subprocess Python runner
│   └── file_tool.py       # Sandboxed file read/write
│
├── pipelines/
│   ├── research_pipeline.py   # Research + Reflexion pipeline
│   └── code_pipeline.py       # Code gen + adversarial review pipeline
│
├── api/
│   └── app.py             # FastAPI + WebSocket streaming
│
├── main.py                # Typer CLI entry point
├── config.py              # Pydantic settings
├── requirements.txt
└── .env.example
```

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/yourname/agentnexus
cd agentnexus
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
# Edit .env — add at least one of OPENAI_API_KEY or ANTHROPIC_API_KEY
```

### 3. Run

```bash
# Research pipeline
python main.py research "What are the latest advancements in agentic AI?"

# Code pipeline (generation + adversarial review)
python main.py code "Implement a thread-safe LRU cache in Python with TTL support"

# Benchmark GPT-4o vs Claude on the same task
python main.py benchmark "Write a binary search tree with insert, delete, and traversal"

# Start the API server
python main.py serve

# Memory management
python main.py memory --count
python main.py memory --query "LRU cache implementation"
python main.py memory --clear
```

---

## API Reference

Start the server with `python main.py serve`, then:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/run/research` | Run research pipeline |
| `POST` | `/run/code` | Run code pipeline |
| `POST` | `/benchmark` | Cross-backend benchmark |
| `GET` | `/memory/count` | Stored memory count |
| `DELETE` | `/memory/clear` | Clear all memories |
| `GET` | `/metrics` | Per-agent runtime metrics |
| `WS` | `/ws/{session_id}` | Real-time event stream |

### Example: Research via API

```bash
curl -X POST http://localhost:8000/run/research \
  -H "Content-Type: application/json" \
  -d '{"topic": "Reflexion paper key findings", "backend": "anthropic"}'
```

### Example: WebSocket streaming

```javascript
const ws = new WebSocket('ws://localhost:8000/ws/my-session-01');
ws.onopen = () => ws.send(JSON.stringify({
  type: 'code',
  task: 'Implement a rate limiter using the token bucket algorithm'
}));
ws.onmessage = (e) => console.log(JSON.parse(e.data));
```

---

## How the Reflexion Loop Works

```
Iteration 1:
  Coder produces code → Critic scores 0.4 (below threshold 0.75)
  Verbal feedback: "Missing input validation, O(n) lookup where O(1) expected"

Iteration 2:
  Coder receives: "[Previous Feedback] Missing input validation..."
  Coder produces improved code → Critic scores 0.82 ✅

ChromaDB stores: (task_text, final_output, feedback="...", failed=False)

Future similar task:
  Memory retrieval injects: "Past Failure Pattern: Missing input validation..."
  Coder avoids the mistake on the first try
```

---

## How Institutional Memory Works

Every pipeline run persists a triple `(task, output, feedback)` in ChromaDB with `sentence-transformers` embeddings.

When a new task starts:
1. The `MemoryStore.build_context_prompt()` queries ChromaDB for similar past runs.
2. **Successful** past runs contribute "relevant past experiences".
3. **Failed** past runs contribute "known failure patterns to avoid".
4. Both are prepended to every agent's task description.

The result: the system gets measurably better at avoiding known pitfalls across sessions, without any fine-tuning.

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | OpenAI API key |
| `ANTHROPIC_API_KEY` | — | Anthropic API key |
| `DEFAULT_BACKEND` | `anthropic` | Default LLM backend |
| `OPENAI_MODEL` | `gpt-4o` | OpenAI model name |
| `ANTHROPIC_MODEL` | `claude-3-5-sonnet-20241022` | Anthropic model name |
| `TEMPERATURE` | `0.3` | Sampling temperature |
| `CHROMA_PERSIST_DIR` | `./data/chroma_db` | ChromaDB storage path |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence-transformers model |
| `TOP_K_MEMORIES` | `3` | Memories injected per task |
| `MAX_REFLEXION_LOOPS` | `3` | Max Reflexion iterations |
| `QUALITY_THRESHOLD` | `0.75` | Score needed to exit loop |
| `CODE_TIMEOUT_SECONDS` | `30` | Sandbox execution timeout |
| `ENABLE_CODE_EXECUTION` | `true` | Toggle code sandboxing |
| `API_PORT` | `8000` | FastAPI port |

---

## Dependencies

| Library | Purpose |
|---------|---------|
| `crewai` | Multi-agent orchestration, role-based task delegation |
| `langchain` | Tool integration, chain-of-thought prompting |
| `chromadb` | Persistent vector memory |
| `sentence-transformers` | Local embeddings (no API cost) |
| `duckduckgo-search` | Free web search without API keys |
| `fastapi` + `uvicorn` | REST API + WebSocket streaming |
| `typer` + `rich` | Beautiful CLI |
| `pydantic-settings` | Type-safe environment configuration |

---

## Extending AgentNexus

### Add a new agent

```python
# agents/summarizer.py
from agents.base import build_agent

def get_summarizer(backend=None, verbose=False):
    return build_agent(
        role="Document Summariser",
        goal="Produce concise, structured summaries.",
        backstory="Expert at distilling long documents into key insights.",
        tools=[],
        backend=backend,
        verbose=verbose,
    )
```

### Add a new tool

```python
# tools/my_tool.py
from crewai.tools import BaseTool
from pydantic import BaseModel, Field

class _Input(BaseModel):
    query: str = Field(description="Input query")

class MyTool(BaseTool):
    name: str = "My Custom Tool"
    description: str = "Does something useful."
    args_schema: type[BaseModel] = _Input

    def _run(self, query: str) -> str:
        return f"Result for: {query}"
```

### Add a new pipeline

```python
# pipelines/my_pipeline.py
from core.reflexion import ReflexionEngine
from memory.chroma_store import MemoryStore

class MyPipeline:
    def __init__(self):
        self._memory = MemoryStore()

    def run(self, task: str):
        engine = ReflexionEngine(
            producing_agent_role="My Agent",
            producing_agent_goal="...",
            producing_agent_backstory="...",
            memory_store=self._memory,
        )
        return engine.run(task_description=task)
```

---

## Résumé Talking Points

This project demonstrates:

- **Multi-agent role delegation** — 4 specialist agents (Researcher, Coder, Reviewer, Critic) with distinct goals, tools, and backstories
- **Tool use** — Web search (DuckDuckGo), sandboxed code execution (subprocess), file I/O, all as CrewAI `BaseTool` subclasses  
- **Memory persistence** — ChromaDB + sentence-transformers for cross-session vector memory with semantic retrieval
- **Prompt engineering** — Chain-of-thought via structured task descriptions, few-shot via memory injection, structured output parsing via regex (Critique Score + Verbal Feedback)
- **Reflexion self-improvement** — Iterative self-correction loop where verbal feedback from the Critic is injected back into subsequent attempts
- **Cross-backend benchmarking** — Latency, token cost, and quality comparison between GPT-4o and Claude on identical tasks
- **Production patterns** — FastAPI + WebSocket streaming, Pydantic settings, sandboxed code execution, directory traversal prevention

---

*Built with CrewAI · LangChain · ChromaDB · FastAPI*
