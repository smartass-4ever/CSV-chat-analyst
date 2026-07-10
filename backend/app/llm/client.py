"""
LLM client — a thin, provider-abstracted wrapper.

The rest of the system talks to this, never to a vendor SDK directly, so the
engine can be swapped without touching the analysis logic. Claude (Anthropic)
is the default engine.

Two primitives are exposed:
  - complete_json():  structured output, parsed to a dict (used by the planner
                      and the verifier).
  - complete_text():  free-form text (used by the narrator).

JSON parsing is defensive on purpose: we request raw JSON and tolerate the
model wrapping it in prose or a ```json fence, rather than depending on a
specific SDK structured-output method that may vary across versions.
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
        self._client = None  # lazy — so the app imports/tests without a key

    def _anthropic(self):
        if self._client is None:
            try:
                import anthropic
            except ImportError as e:  # pragma: no cover
                raise LLMError("anthropic SDK not installed") from e
            if not settings.anthropic_api_key:
                raise LLMError(
                    "ANTHROPIC_API_KEY is not set. Copy backend/.env.example to "
                    "backend/.env and add your key."
                )
            self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        return self._client

    # ── public API ─────────────────────────────────────────────────────────

    def complete_text(self, system: str, user: str, *, model: Optional[str] = None,
                      max_tokens: int = 1024) -> str:
        client = self._anthropic()
        resp = client.messages.create(
            model=model or settings.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text").strip()

    def complete_json(self, system: str, user: str, *, model: Optional[str] = None,
                      max_tokens: int = 2048) -> Dict[str, Any]:
        text = self.complete_text(
            system=system + "\n\nRespond with a single valid JSON object and nothing else.",
            user=user,
            model=model,
            max_tokens=max_tokens,
        )
        return _extract_json(text)


def _extract_json(text: str) -> Dict[str, Any]:
    """Pull the first JSON object out of a model response, fences or not."""
    text = text.strip()
    # Strip a ```json ... ``` fence if present.
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    # Fall back to the first balanced-looking object.
    if not text.startswith("{"):
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            text = text[start : end + 1]
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"Model did not return valid JSON: {e}\n---\n{text[:500]}")


llm = LLMClient()
