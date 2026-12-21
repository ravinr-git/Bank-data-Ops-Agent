"""Application settings, read from environment variables (and an optional .env file).

Every other module imports `get_settings()` instead of reading os.environ directly,
so there is exactly one place that knows the setting names, types and defaults.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Fixed project paths (not configuration: they follow from the repo layout).
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "bank.duckdb"
INJECTED_ISSUES_PATH = DATA_DIR / "injected_issues.json"


class Settings(BaseSettings):
    """Typed settings. Field names map to env vars case-insensitively
    (e.g. `bedrock_model_id` <- BEDROCK_MODEL_ID). Real env vars win over .env."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",  # unrelated vars in .env don't cause errors
    )

    # --- LLM provider switch ---
    # "bedrock" = AWS Bedrock (the spec's target); "anthropic" = Anthropic API directly.
    # Only app/llm.py reads this; everything else just gets "a chat model".
    llm_provider: Literal["bedrock", "anthropic"] = "anthropic"

    # --- AWS / Bedrock ---
    aws_region: str = "us-east-1"
    aws_profile: str | None = None
    bedrock_model_id: str = ""  # empty is allowed so tests run without AWS

    # --- Anthropic API (used when llm_provider == "anthropic") ---
    anthropic_api_key: SecretStr | None = None
    anthropic_model: str = "claude-opus-5-5"

    # --- Agent limits ---
    max_tokens: int = Field(default=1024, gt=0, le=8192)
    agent_recursion_limit: int = Field(default=12, ge=2, le=100)
    sql_row_limit: int = Field(default=200, gt=0, le=10_000)

    # --- API logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- LangSmith tracing ---
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None  # SecretStr: never printed in logs/repr
    langsmith_project: str = "bank-data-ops-agent"
    # Regional / self-hosted API URL, e.g. https://aws.api.smith.langchain.com. Empty = client default.
    langsmith_endpoint: str | None = None

    @field_validator("aws_profile", "langsmith_api_key", "langsmith_endpoint", "anthropic_api_key", mode="before")
    @classmethod
    def _blank_to_none(cls, value):
        # `AWS_PROFILE=` in .env means "not set", not "a profile called ''".
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def model_name(self) -> str:
        """The model ID the active provider will call (for /health, logs, eval reports)."""
        return self.bedrock_model_id if self.llm_provider == "bedrock" else self.anthropic_model

    def apply_tracing_env(self) -> None:
        """Copy LangSmith settings into os.environ.

        The LangSmith client reads os.environ directly, and pydantic-settings does
        NOT export values from .env into os.environ. Call this once at startup so a
        LANGSMITH_TRACING=true line in .env actually switches tracing on.
        """
        os.environ["LANGSMITH_TRACING"] = "true" if self.langsmith_tracing else "false"
        os.environ["LANGSMITH_PROJECT"] = self.langsmith_project
        if self.langsmith_api_key:
            os.environ["LANGSMITH_API_KEY"] = self.langsmith_api_key.get_secret_value()
        if self.langsmith_endpoint:
            os.environ["LANGSMITH_ENDPOINT"] = self.langsmith_endpoint


@lru_cache
def get_settings() -> Settings:
    """Load settings once and reuse them (cache cleared in tests via get_settings.cache_clear())."""
    return Settings()
