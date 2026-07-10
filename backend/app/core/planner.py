"""
Planner — turns a natural-language question into an executable analysis.

This is the one probabilistic step in the whole pipeline. It reads three things
— the data's structure (schema), what the user wants (intent), and what has
already been said (conversation context) — and emits pandas code. It does NOT
see the data itself, only its shape, which keeps the prompt small and the design
honest to "compute, don't retrieve."

Before calling the model it checks the execution-plan cache: a same-shape,
same-intent question reuses a proven plan for free.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

from ..llm.client import llm
from .profiling import DatasetProfile, JoinEdge

_VALID_RESPONSE_TYPES = {"text", "chart", "both"}
_VALID_CHART_TYPES = {"line", "bar", "pie", "scatter", "area"}


@dataclass
class AnalysisPlan:
    pandas_code: str
    response_type: str
    intent_summary: str
    chart: Dict = field(default_factory=dict)      # {type, x, y:[...], title} or {}
    assumptions: str = ""
    confidence: float = 1.0
    entities: Dict = field(default_factory=dict)
    from_cache: bool = False


def _var_name(filename: str) -> str:
    return re.sub(r"[^0-9a-zA-Z_]", "_", filename.rsplit(".", 1)[0])


def describe_schema(profiles: Dict[str, DatasetProfile], joins: List[JoinEdge]) -> str:
    lines: List[str] = []
    for fname, prof in profiles.items():
        lines.append(f"\nFILE '{fname}'  (variable: `{_var_name(fname)}`, {prof.rows} rows)")
        for c in prof.columns:
            extra = ""
            if c.stats.get("top_values"):
                extra = "  e.g. " + ", ".join(list(c.stats["top_values"].keys())[:4])
            elif "min" in c.stats:
                extra = f"  range {c.stats.get('min')}..{c.stats.get('max')}"
            samples = ", ".join(str(s) for s in c.sample_values[:3])
            lines.append(f"  - {c.name} [{c.semantic_role}, {c.dtype}] samples: {samples}{extra}")
    if joins:
        lines.append("\nRELATIONSHIPS (how files join):")
        for j in joins[:8]:
            lines.append(f"  - {j.left_file}.{j.left_column} <-> {j.right_file}.{j.right_column} (conf {j.confidence})")
    return "\n".join(lines)


_SYSTEM = """You are a senior data analyst. You translate a natural-language question about
one or more pandas DataFrames into a small pandas program that computes the answer.

EXECUTION CONTRACT — your code runs in a sandbox where:
  - `pd` and `np` are available.
  - each file is available as a DataFrame under the variable name shown in the schema,
    and also via `dfs['<filename>']`.
  - you MUST assign the final answer to a variable named `result`.
  - `result` should be a DataFrame/Series for anything tabular or chartable, or a
    scalar for a single number. For a chart, shape `result` as tidy rows (e.g. a
    DataFrame with the x column and one or more y columns).
  - no imports, no file/network/OS access — only pandas/numpy on the given data.
  - write VALID Python. Do NOT split a method chain across lines with leading
    dots; either keep it on one line, wrap the whole chain in parentheses, or use
    intermediate variables (step1 = ...; result = ...). Prefer clear steps.
  - to combine files, merge on the keys given in the RELATIONSHIPS section.

Decide the response type:
  - "text"  : a single number or a short factual answer.
  - "chart" : a trend or comparison best seen visually.
  - "both"  : a visual plus a sentence of context.

Return ONLY this JSON object:
{
  "intent_summary": "one line: what the user actually wants",
  "pandas_code": "the program that assigns `result`",
  "response_type": "text | chart | both",
  "chart": {"type": "line|bar|pie|scatter|area", "x": "col", "y": ["col"], "title": "..."},
  "assumptions": "any assumption you made (date ranges, column choices), else ''",
  "confidence": 0.0-1.0,
  "entities": {"referenced_column_or_filter": "value"}
}
If no chart applies, set "chart" to {} and response_type to "text"."""


def plan(question: str, profiles: Dict[str, DatasetProfile], joins: List[JoinEdge],
         conversation_context: str, prior_code: str = "", prior_error: str = "") -> AnalysisPlan:
    schema = describe_schema(profiles, joins)
    user = (
        f"SCHEMA:\n{schema}\n\n"
        f"CONVERSATION SO FAR (for resolving follow-ups like 'it' / 'that'):\n{conversation_context}\n\n"
        f"QUESTION: {question}"
    )
    if prior_error:
        user += (
            f"\n\nYOUR PREVIOUS ATTEMPT FAILED — fix it.\n"
            f"Failed code:\n{prior_code}\n\nError: {prior_error}\n"
            f"Return a corrected plan."
        )
    raw = llm.complete_json(_SYSTEM, user)

    response_type = str(raw.get("response_type", "text")).lower()
    if response_type not in _VALID_RESPONSE_TYPES:
        response_type = "text"
    chart = raw.get("chart") or {}
    if chart and str(chart.get("type", "")).lower() not in _VALID_CHART_TYPES:
        chart, response_type = {}, "text"

    return AnalysisPlan(
        pandas_code=str(raw.get("pandas_code", "")).strip(),
        response_type=response_type,
        intent_summary=str(raw.get("intent_summary", "")).strip(),
        chart=chart,
        assumptions=str(raw.get("assumptions", "")).strip(),
        confidence=float(raw.get("confidence", 1.0) or 1.0),
        entities=raw.get("entities") or {},
    )
