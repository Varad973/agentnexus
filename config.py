"""
AgentNexus — Central Configuration
All settings are loaded from environment variables or .env with sensible defaults.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # ── LLM Backends ────────────────────────────────────────────────────────────
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    google_api_key: str = ""
    default_backend: Literal["openai", "anthropic", "gemini"] = "gemini"
    openai_model: str = "gpt-4o"
    anthropic_model: str = "claude-3-5-sonnet-20241022"
    gemini_model: str = "gemini-1.5-pro"
    temperature: float = 0.3

    # ── Vector Memory ────────────────────────────────────────────────────────────
    chroma_persist_dir: str = "./data/chroma_db"
    memory_collection: str = "agentnexus_memory"
    embedding_model: str = "all-MiniLM-L6-v2"
    top_k_memories: int = 3

    # ── Reflexion Engine ─────────────────────────────────────────────────────────
    max_reflexion_loops: int = 3
    quality_threshold: float = 0.75

    # ── Tool Settings ────────────────────────────────────────────────────────────
    max_search_results: int = 5
    code_timeout_seconds: int = 30
    enable_code_execution: bool = True

    # ── API Server ───────────────────────────────────────────────────────────────
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "extra": "ignore",
    }


settings = Settings()

# Bootstrap required directories on import
for _dir in [
    Path("./data"),
    Path("./logs"),
    Path(settings.chroma_persist_dir),
]:
    _dir.mkdir(parents=True, exist_ok=True)
