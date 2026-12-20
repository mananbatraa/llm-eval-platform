"""Runtime configuration, read from ``LLM_EVAL_*`` environment variables (or a ``.env`` file)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_JUDGE_MODEL = "claude-opus-5-5"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="LLM_EVAL_", env_file=".env", extra="ignore")

    database_url: str = Field(
        default="sqlite:///./llm_eval.db",
        description="SQLAlchemy URL: sqlite:///path.db or postgresql+psycopg://user:pw@host/db",
    )
    judge_model: str = Field(
        default=DEFAULT_JUDGE_MODEL, description="Claude model used by llm_judge scorers"
    )
    cache_mode: Literal["off", "use", "refresh"] = Field(
        default="off",
        description="Response cache: off, use (replay identical requests) or refresh",
    )
    max_concurrency: int = Field(default=8, ge=1, le=256)
    request_timeout_s: float = Field(default=120.0, gt=0)
    suites_dir: Path = Field(
        default=Path("examples/suites"),
        description="Directory of suite YAML files the API may start runs from",
    )
    web_dist: Path | None = Field(
        default=None, description="Built dashboard (web/dist) to serve at /, if set"
    )
    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])


@lru_cache
def get_settings() -> Settings:
    return Settings()
