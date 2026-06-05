"""
main.py — AgentNexus CLI entry point.

Commands:
  research   Research a topic using the multi-agent pipeline
  code       Generate or review code with adversarial critique
  benchmark  Compare LLM backends on a task
  serve      Launch the FastAPI server
  memory     Memory management utilities

Usage:
  python main.py research "Latest breakthroughs in multi-agent AI"
  python main.py code "Implement a thread-safe LRU cache in Python"
  python main.py benchmark "Write a binary search implementation"
  python main.py serve
  python main.py memory --count
"""

from __future__ import annotations

import json
import sys
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table
from rich import print as rprint

app = typer.Typer(
    name="agentnexus",
    help="🤖  AgentNexus — Reflexion-Augmented Multi-Agent Intelligence Platform",
    add_completion=False,
)
console = Console()


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _header(title: str, subtitle: str = "") -> None:
    console.print(
        Panel.fit(
            f"[bold cyan]{title}[/bold cyan]\n[dim]{subtitle}[/dim]",
            border_style="cyan",
        )
    )


def _success(msg: str) -> None:
    console.print(f"[bold green]✅  {msg}[/bold green]")


def _error(msg: str) -> None:
    console.print(f"[bold red]❌  {msg}[/bold red]")
    raise typer.Exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Commands
# ─────────────────────────────────────────────────────────────────────────────

@app.command()
def research(
    topic: str = typer.Argument(..., help="Research topic or question."),
    backend: Optional[str] = typer.Option(
        None, "--backend", "-b",
        help="LLM backend: 'openai' or 'anthropic'.  Uses default if omitted."
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show agent reasoning."),
    save: bool = typer.Option(True, "--save/--no-save", help="Save report to disk."),
) -> None:
    """🔍  Research a topic using the multi-agent research pipeline."""

    _header(
        "AgentNexus — Research Pipeline",
        f"Topic: {topic[:80]}",
    )

    try:
        from pipelines.research_pipeline import ResearchPipeline

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Running research pipeline…", total=None)
            pipeline = ResearchPipeline(backend=backend, verbose=verbose)
            output = pipeline.run(topic=topic)

        console.print("\n")
        console.print(Markdown(output.report))
        console.print("\n")

        # Reflexion summary table
        table = Table(title="Reflexion Metrics", show_header=True, header_style="bold magenta")
        table.add_column("Metric")
        table.add_column("Value")
        s = output.reflexion.summary()
        for k, v in s.items():
            table.add_row(k, str(v))
        console.print(table)

        if save:
            _success(f"Report saved to {output.artifact_path}")

    except Exception as exc:  # noqa: BLE001
        _error(f"Research pipeline failed: {exc}")


@app.command()
def code(
    task: str = typer.Argument(..., help="Coding task or code to review."),
    backend: Optional[str] = typer.Option(None, "--backend", "-b"),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
    show_review: bool = typer.Option(True, "--review/--no-review", help="Display review report."),
    show_critic: bool = typer.Option(True, "--critic/--no-critic", help="Display critic verdict."),
) -> None:
    """🛠  Generate or review code with adversarial multi-agent critique."""

    _header(
        "AgentNexus — Code Pipeline",
        f"Task: {task[:80]}",
    )

    try:
        from pipelines.code_pipeline import CodePipeline

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Running code pipeline…", total=None)
            pipeline = CodePipeline(backend=backend, verbose=verbose)
            output = pipeline.run(task=task)

        console.print("\n[bold cyan]── Generated Code ──[/bold cyan]\n")
        console.print(Markdown(f"```python\n{output.final_code}\n```"))

        if show_review:
            console.print("\n[bold yellow]── Code Review ──[/bold yellow]\n")
            console.print(Markdown(output.review_report))

        if show_critic:
            console.print("\n[bold red]── Adversarial Critic Verdict ──[/bold red]\n")
            console.print(Markdown(output.critic_verdict))

        # Metrics table
        table = Table(title="Pipeline Metrics", show_header=True, header_style="bold magenta")
        table.add_column("Metric")
        table.add_column("Value")
        for k, v in output.summary().items():
            table.add_row(k, str(v))
        console.print(table)

        _success(f"Artifacts saved to {output.artifacts.get('solution', 'N/A')}")

    except Exception as exc:  # noqa: BLE001
        _error(f"Code pipeline failed: {exc}")


@app.command()
def benchmark(
    task: str = typer.Argument(..., help="Task to benchmark across LLM backends."),
    backends: Optional[str] = typer.Option(
        None,
        "--backends",
        help="Comma-separated backends, e.g. 'openai,anthropic'. Defaults to all configured.",
    ),
) -> None:
    """📊  Compare LLM backends (GPT-4o vs Claude) on the same task."""

    _header(
        "AgentNexus — LLM Benchmarker",
        f"Task: {task[:80]}",
    )

    backend_list = [b.strip() for b in backends.split(",")] if backends else None

    try:
        from core.benchmarker import LLMBenchmarker

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            console=console,
        ) as progress:
            progress.add_task("Running benchmark…", total=None)
            bm = LLMBenchmarker()
            report = bm.run(
                task=task,
                agent_role="Software Engineer",
                agent_goal="Implement the task cleanly and correctly.",
                agent_backstory="Expert Python engineer.",
                backends=backend_list,
            )

        console.print("\n")
        console.print(Markdown(report.render_table()))
        console.print(f"\n[bold green]Winner by quality:[/bold green] {report.winner}")
        console.print(f"[bold blue]Fastest backend:[/bold blue]  {report.fastest}")
        console.print(f"[bold yellow]Cheapest backend:[/bold yellow] {report.cheapest}")

    except Exception as exc:  # noqa: BLE001
        _error(f"Benchmark failed: {exc}")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
    reload: bool = typer.Option(False, "--reload"),
) -> None:
    """🚀  Launch the FastAPI server with WebSocket streaming."""

    _header(
        "AgentNexus — API Server",
        f"Listening on http://{host}:{port}",
    )
    try:
        import uvicorn
        uvicorn.run(
            "api.app:app",
            host=host,
            port=port,
            reload=reload,
        )
    except ImportError:
        _error("uvicorn not installed.  Run: pip install uvicorn[standard]")


@app.command()
def memory(
    count: bool = typer.Option(False, "--count", help="Print number of stored memories."),
    clear: bool = typer.Option(False, "--clear", help="Delete all stored memories."),
    query: Optional[str] = typer.Option(None, "--query", "-q", help="Retrieve similar memories."),
) -> None:
    """🧠  Manage the persistent ChromaDB vector memory store."""

    from memory.chroma_store import MemoryStore
    store = MemoryStore()

    if count:
        console.print(f"[bold cyan]Stored memories:[/bold cyan] {store.count()}")

    if query:
        results = store.query(query_text=query)
        if not results:
            console.print("[yellow]No similar memories found.[/yellow]")
        else:
            for i, r in enumerate(results, 1):
                console.print(
                    Panel(
                        r["document"][:400],
                        title=f"Memory {i}  (distance: {r['distance']})",
                        border_style="blue",
                    )
                )

    if clear:
        confirm = typer.confirm("⚠️  This will delete ALL stored memories.  Continue?")
        if confirm:
            store.clear()
            _success("All memories cleared.")
        else:
            console.print("[dim]Aborted.[/dim]")


@app.command()
def metrics() -> None:
    """📈  Show per-agent runtime metrics for this session."""
    from agents.base import all_metrics as _all

    data = _all()
    if not data:
        console.print("[yellow]No metrics recorded yet.  Run a pipeline first.[/yellow]")
        return

    table = Table(title="Agent Runtime Metrics", show_header=True, header_style="bold cyan")
    table.add_column("Agent")
    table.add_column("Calls", justify="right")
    table.add_column("Avg Latency (s)", justify="right")
    table.add_column("Total Tokens", justify="right")
    table.add_column("Failure Rate", justify="right")

    for role, m in data.items():
        table.add_row(
            role,
            str(m["calls"]),
            str(m["avg_latency_s"]),
            str(m["total_tokens"]),
            str(m["failure_rate"]),
        )
    console.print(table)


if __name__ == "__main__":
    app()
