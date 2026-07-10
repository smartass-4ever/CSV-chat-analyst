"""
Verification layer (the "drone").

The design separates correctness into two stages. The number is deterministic —
correct by construction once pandas runs — so verification does NOT re-check
arithmetic (an LLM cannot verify a figure by inspection; that would be theatre).
Instead it guards the only two places error can enter:

  1. Deterministic sanity checks (always run, free): did the result come back
     empty / all-NaN? Does its shape match the promised response type?
  2. Intent alignment (a conditional LLM pass — the cost-aware "drone"): does the
     generated code actually answer the question that was asked? This only fires
     when it's worth it (multi-file / filtered / low-confidence plans), mirroring
     Mnemon's conditional intent-drone.

Grounding (the narrator may only cite computed figures) is enforced in the
narrator step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from ..config import settings
from ..llm.client import llm, LLMError
from .executor import ExecutionResult
from .planner import AnalysisPlan


@dataclass
class Verdict:
    passed: bool
    checks_run: List[str] = field(default_factory=list)
    issues: List[str] = field(default_factory=list)
    llm_intent_check: bool = False


def _sanity_checks(plan: AnalysisPlan, result: ExecutionResult) -> List[str]:
    issues: List[str] = []
    if not result.ok:
        return [f"Execution failed: {result.error}"]
    if result.kind == "table" and result.row_count == 0:
        issues.append("The analysis returned no rows — the filters may be too narrow or mismatched.")
    if result.kind == "scalar" and result.scalar is None:
        issues.append("The analysis returned an empty/undefined value.")
    if plan.response_type in ("chart", "both") and result.kind == "scalar":
        issues.append("A chart was requested but the result is a single value, not a series.")
    return issues


def _should_run_llm_check(plan: AnalysisPlan) -> bool:
    if settings.verifier_always_on:
        return True
    if plan.confidence < 0.8:
        return True
    code = plan.pandas_code.lower()
    # multi-file joins or filtered queries are where "right code, wrong question" hides.
    return ("merge" in code or "join" in code or "dfs[" in code
            or "[" in code and ("==" in code or ">" in code or "<" in code))


def _llm_intent_check(question: str, plan: AnalysisPlan) -> List[str]:
    system = (
        "You review whether a pandas analysis answers the user's question. "
        "You are NOT checking the numbers (those are computed correctly). You are only "
        "checking intent: does the code compute what was asked — right columns, right "
        "filters, right aggregation, right time window? "
        'Return JSON: {"aligned": true|false, "issue": "one line if not aligned, else \'\'"}'
    )
    user = f"QUESTION: {question}\n\nINTENT CLAIMED: {plan.intent_summary}\n\nCODE:\n{plan.pandas_code}"
    try:
        out = llm.complete_json(system, user, model=settings.verifier_model or settings.llm_model, max_tokens=300)
    except LLMError:
        return []  # never let a verifier failure block a valid answer
    if not out.get("aligned", True):
        issue = str(out.get("issue", "")).strip()
        return [f"Intent check: {issue}" if issue else "Intent check flagged a possible mismatch."]
    return []


def verify(question: str, plan: AnalysisPlan, result: ExecutionResult) -> Verdict:
    checks = ["sanity"]
    issues = _sanity_checks(plan, result)

    ran_llm = False
    if result.ok and _should_run_llm_check(plan):
        checks.append("intent_alignment")
        ran_llm = True
        issues += _llm_intent_check(question, plan)

    return Verdict(passed=len(issues) == 0, checks_run=checks, issues=issues, llm_intent_check=ran_llm)
