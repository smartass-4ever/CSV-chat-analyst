"""
LLM client — a thin, provider-abstracted wrapper.

The rest of the system talks to this, never to a vendor SDK directly, so the
engine can be swapped without touching the analysis logic. Two providers are
supported behind one interface:
  - "anthropic"  → Claude (native SDK)
  - "xai" / "openai" → any OpenAI-compatible endpoint (xAI Grok, OpenAI, …)

Two primitives are exposed:
  - complete_json(): structured output, parsed to a dict (planner + verifier).
  - complete_text(): free-form text (narrator).

JSON parsing is defensive on purpose: we request raw JSON and tolerate the model
wrapping it in prose or a ```json fence, so the system works across models of
varying strictness.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, Optional

from ..config import settings


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self) -> None:
        self._anthropic_client = None
        self._openai_client = None

    # ── backends (lazy) ──────────────────────────────────────────────────────

    def _anthropic(self):
        if self._anthropic_client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("anthropic SDK not installed") from e
            if not settings.anthropic_api_key:
                raise LLMError("ANTHROPIC_API_KEY is not set (backend/.env).")
            self._anthropic_client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return self._anthropic_client

    def _openai(self):
        if self._openai_client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover
                raise LLMError("openai SDK not installed") from e
            if not settings.openai_api_key:
                raise LLMError("OPENAI_API_KEY is not set (backend/.env). For Grok, set it to your xAI token.")
            self._openai_client = OpenAI(
                api_key=settings.openai_api_key,
                base_url=settings.openai_base_url or None,
            )
        return self._openai_client

    # ── public API ─────────────────────────────────────────────────────────

    def complete_text(self, system: str, user: str, *, model: Optional[str] = None,
                      max_tokens: int = 1024, json_mode: bool = False) -> str:
        model = model or settings.llm_model
        provider = settings.llm_provider.lower()

        if provider == "anthropic":
            resp = self._anthropic().messages.create(
                model=model, max_tokens=max_tokens, system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(
                b.text for b in resp.content if getattr(b, "type", None) == "text"
            ).strip()

        # OpenAI-compatible (Groq / xAI Grok / OpenAI). JSON mode constrains the
        # model to emit valid JSON (no code fences, no triple-quotes, escaped
        # newlines) — essential for reliable planning with open models.
        kwargs: Dict[str, Any] = {}
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        resp = self._openai().chat.completions.create(
            model=model, max_tokens=max_tokens,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
            **kwargs,
        )
        return (resp.choices[0].message.content or "").strip()

    def complete_json(self, system: str, user: str, *, model: Optional[str] = None,
                      max_tokens: int = 2048) -> Dict[str, Any]:
        text = self.complete_text(
            system=system + "\n\nRespond with a single valid JSON object and nothing else.",
            user=user, model=model, max_tokens=max_tokens, json_mode=True,
        )
        return _extract_json(text)


def _extract_json(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of a model response, fences or not."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    if not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    # strict=False tolerates raw control characters (e.g. literal newlines inside
    # a multi-line code string) — how most open models format multi-line values.
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        # Last resort: escape any stray control chars and retry.
        escaped = re.sub(r"[\x00-\x1f]", lambda m: "\\u%04x" % ord(m.group()), text)
        try:
            return json.loads(escaped, strict=False)
        except json.JSONDecodeError as e:
            raise LLMError(f"Model did not return valid JSON: {e}\n---\n{text[:500]}")


llm = LLMClient()
