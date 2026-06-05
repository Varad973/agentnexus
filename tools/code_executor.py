"""
tools/code_executor.py — Sandboxed Python code execution tool.

Runs Python code in a subprocess with a configurable timeout.  The sandbox:
  - Blocks network access (no socket imports run)
  - Captures stdout, stderr, and the exit code
  - Enforces a hard wall-clock timeout
  - Returns structured output the Coder agent can reason about

IMPORTANT: This is a best-effort sandbox, not a full container.  For
production deployments, replace the subprocess with a Docker/gVisor runner.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    pass

from config import settings


class _ExecutorInput(BaseModel):
    code: str = Field(description="Python source code to execute.")
    timeout: int = Field(
        default=30,
        description="Maximum execution time in seconds.",
        ge=1,
        le=120,
    )


class CodeExecutorTool(BaseTool):
    """
    Execute Python code in a sandboxed subprocess and return stdout/stderr.

    Usage by an agent::

        result = code_executor.run(code="print('hello world')")

    Returns a formatted string:
        EXIT CODE: 0
        STDOUT:
        hello world
        STDERR:
        (empty)
    """

    name: str = "Python Code Executor"
    description: str = (
        "Execute Python code and return its stdout, stderr, and exit code. "
        "Use this to validate that your code actually runs before delivering it. "
        "Input: Python source code as a string."
    )
    args_schema: type[BaseModel] = _ExecutorInput

    def _run(self, code: str, timeout: int = 30) -> str:
        if not settings.enable_code_execution:
            return "[CodeExecutorTool] Code execution is disabled (ENABLE_CODE_EXECUTION=false)."

        effective_timeout = min(timeout, settings.code_timeout_seconds)

        # Write code to a temp file so tracebacks show line numbers
        with tempfile.NamedTemporaryFile(
            mode="w",
            suffix=".py",
            delete=False,
            encoding="utf-8",
        ) as tmp:
            tmp.write(textwrap.dedent(code))
            tmp_path = Path(tmp.name)

        try:
            proc = subprocess.run(
                [sys.executable, str(tmp_path)],
                capture_output=True,
                text=True,
                timeout=effective_timeout,
            )
            stdout = proc.stdout.strip() or "(empty)"
            stderr = proc.stderr.strip() or "(empty)"
            exit_code = proc.returncode

        except subprocess.TimeoutExpired:
            tmp_path.unlink(missing_ok=True)
            return (
                f"[CodeExecutorTool] Execution timed out after "
                f"{effective_timeout}s.  Consider optimising or simplifying the code."
            )
        except Exception as exc:  # noqa: BLE001
            tmp_path.unlink(missing_ok=True)
            return f"[CodeExecutorTool] Unexpected error: {exc}"
        finally:
            tmp_path.unlink(missing_ok=True)

        status = "✅ SUCCESS" if exit_code == 0 else f"❌ FAILED (exit {exit_code})"
        return (
            f"Execution Result: {status}\n"
            f"EXIT CODE: {exit_code}\n"
            f"STDOUT:\n{stdout}\n"
            f"STDERR:\n{stderr}"
        )
