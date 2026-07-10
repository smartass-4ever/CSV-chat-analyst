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
    # Provider is abstracted. Supported: "anthropic" (Claude) or "xai"/"openai"
    # (any OpenAI-compatible endpoint — xAI Grok, OpenAI, etc.).
    llm_provider: str = "anthropic"
    # Model is configurable — set to match the provider (e.g. "claude-opus-4-8"
    # for anthropic, "grok-3" / "grok-4" for xai).
    llm_model: str = "claude-opus-4-8"

    # Anthropic
    anthropic_api_key: str = ""

    # OpenAI-compatible (xAI Grok / OpenAI). base_url defaults to xAI.
    openai_api_key: str = ""
    openai_base_url: str = "https://api.x.ai/v1"

    # Model used for the *conditional* verification pass. Empty = reuse llm_model
    # (so it always matches the active provider).
    verifier_model: str = ""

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
