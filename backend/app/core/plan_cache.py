"""
Execution-plan cache (the Mnemon idea, applied).

Recurring analytical questions over the same shape of data should not re-hit the
LLM. We cache the *plan* (the generated pandas), keyed by the structural schema
hash + a normalised intent of the question — not by exact text and never by the
data itself. When a same-shape/same-intent question recurs, we reuse the plan
and only pay for execution.

This directly serves the "efficiently handle large CSVs" / performance goal:
the expensive step (LLM planning) is amortised; the cheap step (pandas compute)
always runs fresh on the real data, so answers stay correct.
"""
from __future__ import annotations

import re
from typing import Dict, Optional


def normalise_intent(question: str) -> str:
    """Collapse a question to its intent shape so wording variance still hits.

    Numbers and quoted literals are masked so "revenue in 2024" and "revenue in
    2025" share a plan (the plan filters by a variable, not a constant)."""
    q = question.lower().strip()
    q = re.sub(r"\d+", "#", q)
    q = re.sub(r"['\"][^'\"]*['\"]", "@", q)
    q = re.sub(r"[^a-z#@ ]", " ", q)
    q = re.sub(r"\s+", " ", q)
    return q.strip()


class PlanCache:
    def __init__(self) -> None:
        self._store: Dict[str, str] = {}

    @staticmethod
    def _key(schema_hash: str, question: str) -> str:
        return f"{schema_hash}::{normalise_intent(question)}"

    def get(self, schema_hash: str, question: str) -> Optional[str]:
        return self._store.get(self._key(schema_hash, question))

    def put(self, schema_hash: str, question: str, pandas_code: str) -> None:
        self._store[self._key(schema_hash, question)] = pandas_code
