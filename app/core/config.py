"""
Application settings — loaded from environment variables or .env file.
All secrets (API keys, DB URLs) are environment-only; never committed.
"""

from functools import lru_cache
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── App ──────────────────────────────────────────────────────────────────
    app_name: str = "Workforce Scheduler"
    app_version: str = "0.1.0"
    environment: Literal["development", "staging", "production"] = "development"
    debug: bool = Field(default=True)
    log_level: str = "INFO"

    # ── API ───────────────────────────────────────────────────────────────────
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = ["http://localhost:3000", "http://localhost:8050"]

    # ── Database ──────────────────────────────────────────────────────────────
    # SQLite for local dev, Postgres for staging/production
    database_url: str = "sqlite+aiosqlite:///./workforce_scheduler.db"
    db_pool_size: int = 5
    db_max_overflow: int = 10

    # ── Anthropic / LLM ───────────────────────────────────────────────────────
    anthropic_api_key: str = Field(default="", repr=False)
    llm_model: str = "claude-sonnet-4-20250514"
    llm_max_tokens: int = 2048
    llm_temperature: float = 0.0   # deterministic for constraint parsing

    # ── OR-Tools ──────────────────────────────────────────────────────────────
    solver_time_limit_seconds: int = 30
    solver_num_workers: int = 4

    # ── Responsible AI ────────────────────────────────────────────────────────
    # Disparity threshold above which the fairness auditor raises a warning
    fairness_disparity_threshold: float = 0.10   # 10% relative gap
    # Protected attributes to monitor in audit
    protected_attributes: list[str] = ["gender", "age_group", "department"]

    # ── Celery / Redis ────────────────────────────────────────────────────────
    redis_url: str = "redis://localhost:6379/0"
    celery_broker_url: str = "redis://localhost:6379/0"
    celery_result_backend: str = "redis://localhost:6379/1"

    # ── Dashboard ─────────────────────────────────────────────────────────────
    dash_port: int = 8050
    dash_debug: bool = True

    @field_validator("anthropic_api_key")
    @classmethod
    def warn_missing_key(cls, v: str) -> str:
        if not v:
            import warnings
            warnings.warn(
                "ANTHROPIC_API_KEY is not set. NLP parsing and XAI will be unavailable.",
                stacklevel=2,
            )
        return v

    @property
    def is_production(self) -> bool:
        return self.environment == "production"

    @property
    def is_sqlite(self) -> bool:
        return "sqlite" in self.database_url


@lru_cache
def get_settings() -> Settings:
    """Cached settings singleton — call this everywhere instead of Settings()."""
    return Settings()
