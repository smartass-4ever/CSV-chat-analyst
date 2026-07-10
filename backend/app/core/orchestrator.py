"""
Orchestrator — the coordinating layer.

It owns the request flow and connects the subsystems, holding the per-request
state as a question moves through the pipeline:

    plan (schema+intent+context)  ->  execute (deterministic)
      ->  verify (intent + sanity)  ->  narrate (grounded)  ->  chart

It also wires in the two cross-cutting systems: the conversation memory (so
follow-ups resolve) and the execution-plan cache (so recurring questions skip
the planner).
"""
from __future__ import annotations

import json
import re
from typing import Dict

from ..schemas import QueryResponse, VerificationInfo
from . import charting, narrator, planner, verifier
from .conversation import Turn
from .executor import execute
from .planner import AnalysisPlan
from .session_store import Session


def _plan_to_meta(p: AnalysisPlan) -> str:
    return json.dumps({
        "pandas_code": p.pandas_code, "response_type": p.response_type,
        "intent_summary": p.intent_summary, "chart": p.chart,
        "assumptions": p.assumptions, "entities": p.entities,
        "confidence": p.confidence,
    })


def _meta_to_plan(meta: str) -> AnalysisPlan:
    d = json.loads(meta)
    return AnalysisPlan(from_cache=True, **d)


def _files_used(code: str, frames: Dict) -> list[str]:
    used = [f for f in frames if re.sub(r"[^0-9a-zA-Z_]", "_", f.rsplit(".", 1)[0]) in code or f in code]
    return used or list(frames.keys())


def _result_summary(result) -> str:
    if not result.ok:
        return f"error: {result.error}"
    if result.kind == "scalar":
        return f"scalar={result.scalar}"
    return f"{result.row_count} rows, cols={result.columns}"


def answer(session: Session, question: str) -> QueryResponse:
    # 1. Plan — from cache if this shape+intent has been solved before.
    cached = session.plan_cache.get(session.schema_hash, question)
    if cached:
        plan = _meta_to_plan(cached)
    else:
        plan = planner.plan(
            question=question,
            profiles=session.profiles,
            joins=session.joins,
            conversation_context=session.conversation.context_for_planner(),
        )

    # 2. Execute deterministically.
    result = execute(plan.pandas_code, session.frames)

    # 2b. One self-correcting repair on a fresh (non-cached) plan: if the
    #     generated code errored, feed the error back to the planner and retry
    #     once before giving up.
    if not result.ok and not plan.from_cache:
        plan = planner.plan(
            question=question, profiles=session.profiles, joins=session.joins,
            conversation_context=session.conversation.context_for_planner(),
            prior_code=plan.pandas_code, prior_error=result.error or "",
        )
        result = execute(plan.pandas_code, session.frames)

    # 3. Verify (sanity always; intent-drone conditionally).
    verdict = verifier.verify(question, plan, result)

    # 4. Narrate (grounded) + 5. Chart (if applicable).
    answer_text = narrator.narrate(question, plan, result)
    chart = None
    if plan.response_type in ("chart", "both"):
        chart = charting.build(plan, result)
    response_type = plan.response_type
    if chart is None and response_type == "chart":
        response_type = "text"

    # Cache a fresh, successfully-executed plan for reuse.
    if not plan.from_cache and result.ok:
        session.plan_cache.put(session.schema_hash, question, _plan_to_meta(plan))

    # Remember this turn for follow-ups.
    session.conversation.record(
        Turn(question=question, intent_summary=plan.intent_summary,
             generated_code=plan.pandas_code, result_summary=_result_summary(result)),
        entities=plan.entities,
    )

    table = None
    if result.kind == "table":
        table = {"columns": result.columns, "rows": result.rows, "row_count": result.row_count}

    return QueryResponse(
        answer=answer_text,
        chart=chart,
        response_type=response_type,
        generated_code=plan.pandas_code,
        table=table,
        verification=VerificationInfo(
            checks_run=verdict.checks_run, passed=verdict.passed,
            issues=verdict.issues, llm_intent_check=verdict.llm_intent_check,
        ),
        from_cache=plan.from_cache,
        files_used=_files_used(plan.pandas_code, session.frames),
    )
