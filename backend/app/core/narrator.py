"""
Narrator — turns the computed result into a grounded sentence.

Grounding is the rule here: the narrator is given ONLY the computed result and
is instructed to state nothing that isn't in it. It never sees the raw data and
never computes — so it cannot introduce a number the analysis didn't produce.
"""
from __future__ import annotations

from ..llm.client import llm, LLMError
from .executor import ExecutionResult
from .planner import AnalysisPlan

_SYSTEM = (
    "You are a data analyst. Answer the user's question in 1-3 clear sentences, using ONLY "
    "the computed result provided. Do not invent or estimate any number that is not present "
    "in the result. If the result is a table meant for a chart, briefly describe the trend or "
    "comparison. Be precise, plain, and confident."
)


def narrate(question: str, plan: AnalysisPlan, result: ExecutionResult) -> str:
    if not result.ok:
        return f"I couldn't complete that analysis. {result.error}"

    prefix = f"(Note: {plan.assumptions})\n" if plan.assumptions else ""
    user = (
        f"QUESTION: {question}\n\n"
        f"COMPUTED RESULT (this is the ground truth — cite only from here):\n{result.grounding_text}"
    )
    try:
        text = llm.complete_text(_SYSTEM, user, max_tokens=350)
    except LLMError as e:
        # Fall back to a deterministic rendering rather than failing the request.
        if result.kind == "scalar":
            return f"Result: {result.scalar}"
        return f"Computed a {result.row_count}-row result. ({e})"
    return (prefix + text).strip()
