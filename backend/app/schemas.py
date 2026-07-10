"""API request/response models (the HTTP contract with the frontend)."""
from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel


# ── Data understanding (returned after upload) ─────────────────────────────

class ColumnSummary(BaseModel):
    name: str
    dtype: str
    semantic_role: str          # date | measure | category | id | boolean | text
    null_pct: float
    cardinality: int
    sample_values: List[Any]


class DatasetSummary(BaseModel):
    name: str
    rows: int
    columns: List[ColumnSummary]
    cleaning_notes: List[str]


class JoinEdge(BaseModel):
    left_file: str
    left_column: str
    right_file: str
    right_column: str
    confidence: float


class UploadResponse(BaseModel):
    session_id: str
    datasets: List[DatasetSummary]
    joins: List[JoinEdge]


# ── Query ──────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    session_id: str
    question: str


class ChartPayload(BaseModel):
    type: Literal["line", "bar", "pie", "scatter", "area"]
    x: str
    y: List[str]
    title: str
    data: List[Dict[str, Any]]


class VerificationInfo(BaseModel):
    checks_run: List[str]
    passed: bool
    issues: List[str]
    llm_intent_check: bool      # whether the conditional LLM drone fired


class QueryResponse(BaseModel):
    answer: str                             # natural-language response
    chart: Optional[ChartPayload] = None    # present when a visual is meaningful
    response_type: Literal["text", "chart", "both"]
    generated_code: str                     # transparency: the pandas that ran
    table: Optional[Dict[str, Any]] = None  # {columns, rows} when tabular
    verification: VerificationInfo
    from_cache: bool                        # plan served from the execution-plan cache
    files_used: List[str]
