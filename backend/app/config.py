"""
Application configuration.

Everything tunable lives here and is overridable via environment variables
(or a .env file). The LLM provider/model are deliberately configurable so the
system is not welded to a single vendor.
"""
from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── LLM ────────────────────────────────────────────────────────────────
    # Provider is abstracted; Anthropic (Claude) is the default engine.
    llm_provider: str = "anthropic"
    # Model is configurable. Default is a current, capable Claude model.
    llm_model: str = "claude-opus-4-8"
    anthropic_api_key: str = ""
    # Cheaper/faster model used for the *conditional* verification pass.
    verifier_model: str = "claude-haiku-4-5"

    # ── Data handling ──────────────────────────────────────────────────────
    max_upload_mb: int = 50
    # Rows profiled/sampled for the schema understanding layer (not a compute cap).
    profile_sample_rows: int = 10_000
    # Max rows returned to the frontend per answer (compute always runs on full data).
    max_result_rows: int = 500

    # ── Verification drone ─────────────────────────────────────────────────
    # The LLM intent-alignment check is conditional (cost-aware). It only fires
    # when the plan touches multiple files, applies filters, or the planner
    # self-reports low confidence — cheap queries skip it.
    verifier_always_on: bool = False

    # ── Server ─────────────────────────────────────────────────────────────
    cors_origins: str = "http://localhost:3000"


settings = Settings()
