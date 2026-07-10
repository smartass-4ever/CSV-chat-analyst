"""
Charting — shapes a tabular result into a chart payload the frontend renders.

The backend does not draw anything; it emits a small, explicit spec (type, x,
y, data) and the frontend (Recharts) draws it. Column choices from the planner
are validated against the actual result so a bad suggestion can't break rendering.
"""
from __future__ import annotations

from typing import Dict, Optional

from .executor import ExecutionResult
from .planner import AnalysisPlan


def build(plan: AnalysisPlan, result: ExecutionResult) -> Optional[Dict]:
    if result.kind != "table" or not result.rows:
        return None

    cols = result.columns
    spec = plan.chart or {}
    x = spec.get("x") if spec.get("x") in cols else cols[0]
    y = [c for c in (spec.get("y") or []) if c in cols]
    if not y:
        y = [c for c in cols if c != x][:2]
    if not y:
        return None

    chart_type = spec.get("type", "bar")
    if chart_type not in {"line", "bar", "pie", "scatter", "area"}:
        chart_type = "bar"

    return {
        "type": chart_type,
        "x": x,
        "y": y,
        "title": spec.get("title") or plan.intent_summary or "Result",
        # cap points sent to the chart for responsiveness
        "data": result.rows[:200],
    }
