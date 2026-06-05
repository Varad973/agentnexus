"""
tools/file_tool.py — File I/O tools for CrewAI agents.

Provides two tools:
  - ``FileReadTool``: Read any text file from the project's data directory.
  - ``FileWriteTool``: Write / append content to a file in the data directory.

Paths are sandboxed to ``./data/`` to prevent directory traversal.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    pass


_DATA_ROOT = Path("./data").resolve()


def _safe_path(filename: str) -> Path:
    """
    Resolve ``filename`` relative to ``./data/``.
    Raises ``ValueError`` if the resolved path escapes the data root
    (directory traversal prevention).
    """
    target = (_DATA_ROOT / filename).resolve()
    if not str(target).startswith(str(_DATA_ROOT)):
        raise ValueError(
            f"Path traversal attempt blocked: {filename!r} resolves outside ./data/"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


# ─────────────────────────────────────────────────────────────────────────────
# FileReadTool
# ─────────────────────────────────────────────────────────────────────────────

class _ReadInput(BaseModel):
    filename: str = Field(
        description="Filename relative to the ./data/ directory.  "
                    "Example: 'research/topic_summary.md'"
    )
    max_chars: int = Field(
        default=8000,
        description="Maximum characters to return.",
        ge=1,
        le=50_000,
    )


class FileReadTool(BaseTool):
    """Read a text file from the sandboxed ./data/ directory."""

    name: str = "File Read"
    description: str = (
        "Read the contents of a text file from the ./data/ directory. "
        "Returns the file content as a string (truncated if very large). "
        "Input: relative file path within ./data/."
    )
    args_schema: type[BaseModel] = _ReadInput

    def _run(self, filename: str, max_chars: int = 8000) -> str:
        try:
            path = _safe_path(filename)
        except ValueError as exc:
            return f"[FileReadTool] Security error: {exc}"

        if not path.exists():
            return f"[FileReadTool] File not found: {filename}"
        if not path.is_file():
            return f"[FileReadTool] Not a file: {filename}"

        try:
            content = path.read_text(encoding="utf-8")
        except Exception as exc:  # noqa: BLE001
            return f"[FileReadTool] Read error: {exc}"

        if len(content) > max_chars:
            content = content[:max_chars] + f"\n\n... [truncated at {max_chars} chars]"

        return f"## File: {filename}\n\n{content}"


# ─────────────────────────────────────────────────────────────────────────────
# FileWriteTool
# ─────────────────────────────────────────────────────────────────────────────

class _WriteInput(BaseModel):
    filename: str = Field(
        description="Filename relative to the ./data/ directory."
    )
    content: str = Field(description="Text content to write.")
    append: bool = Field(
        default=False,
        description="If True, append to the file instead of overwriting.",
    )


class FileWriteTool(BaseTool):
    """Write content to a text file in the sandboxed ./data/ directory."""

    name: str = "File Write"
    description: str = (
        "Write or append text content to a file inside ./data/. "
        "Creates parent directories automatically. "
        "Input: relative filename, content, and optional append flag."
    )
    args_schema: type[BaseModel] = _WriteInput

    def _run(self, filename: str, content: str, append: bool = False) -> str:
        try:
            path = _safe_path(filename)
        except ValueError as exc:
            return f"[FileWriteTool] Security error: {exc}"

        try:
            mode = "a" if append else "w"
            with path.open(mode, encoding="utf-8") as fh:
                fh.write(content)
        except Exception as exc:  # noqa: BLE001
            return f"[FileWriteTool] Write error: {exc}"

        action = "Appended to" if append else "Written to"
        return (
            f"[FileWriteTool] {action} {filename} "
            f"({len(content)} chars).  Full path: {path}"
        )
