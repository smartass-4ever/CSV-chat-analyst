"""
The Data Understanding Layer.

This is the heart of the "understand the data, don't index it" decision. Instead
of embedding rows into a vector store, we build a precise, structured *semantic
profile* of every file — column types, roles, distributions — and a small graph
of how the files relate (which columns can join across CSVs). This is what the
planner reads to write correct analysis, and it's what lets the system answer
questions that span multiple files.

Nothing here is fuzzy: it's structured metadata a machine can reason over
exactly, which is the opposite of RAG over the data.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# semantic roles
ROLE_DATE = "date"
ROLE_MEASURE = "measure"       # numeric quantity you aggregate (revenue, qty)
ROLE_CATEGORY = "category"     # low-cardinality label you group by (region)
ROLE_ID = "id"                 # identifier / key
ROLE_BOOLEAN = "boolean"
ROLE_TEXT = "text"

_MEASURE_HINT = re.compile(
    r"revenue|sales|amount|price|cost|total|qty|quantity|count|profit|spend|value|"
    r"target|units|rate|score|balance|budget", re.I)
_ID_HINT = re.compile(r"(^|_)id$|_id$|code$|uuid|key$", re.I)


@dataclass
class ColumnProfile:
    name: str
    dtype: str
    semantic_role: str
    null_pct: float
    cardinality: int
    sample_values: List[Any]
    stats: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetProfile:
    name: str
    rows: int
    columns: List[ColumnProfile]
    cleaning_notes: List[str] = field(default_factory=list)

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)


@dataclass
class JoinEdge:
    left_file: str
    left_column: str
    right_file: str
    right_column: str
    confidence: float


def _infer_role(name: str, series: pd.Series) -> str:
    if pd.api.types.is_bool_dtype(series):
        return ROLE_BOOLEAN
    if pd.api.types.is_datetime64_any_dtype(series):
        return ROLE_DATE
    n = max(len(series), 1)
    nunique = series.nunique(dropna=True)
    if pd.api.types.is_numeric_dtype(series):
        # Name intent wins: a measure-named column is a quantity even if its
        # values happen to be distinct integers.
        if _MEASURE_HINT.search(name):
            return ROLE_MEASURE
        if _ID_HINT.search(name):
            return ROLE_ID
        # An unnamed, near-unique integer column in a sizeable table is a key.
        if pd.api.types.is_integer_dtype(series) and nunique / n > 0.95 and n >= 20:
            return ROLE_ID
        return ROLE_MEASURE
    # object / string
    if _ID_HINT.search(name):
        return ROLE_ID
    # Small absolute cardinality = a groupable dimension / join key, regardless
    # of the uniqueness *ratio* (which is misleadingly high for tiny lookup tables).
    if nunique <= 50:
        return ROLE_CATEGORY
    if nunique / n > 0.9:
        return ROLE_TEXT
    return ROLE_CATEGORY


def _column_stats(series: pd.Series, role: str) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}
    s = series.dropna()
    if s.empty:
        return stats
    if role == ROLE_MEASURE and pd.api.types.is_numeric_dtype(s):
        stats = {
            "min": float(s.min()), "max": float(s.max()),
            "mean": float(s.mean()), "sum": float(s.sum()),
        }
    elif role == ROLE_DATE:
        stats = {"min": str(s.min()), "max": str(s.max())}
    elif role in (ROLE_CATEGORY, ROLE_BOOLEAN):
        top = s.value_counts().head(8)
        stats = {"top_values": {str(k): int(v) for k, v in top.items()}}
    return stats


def profile_dataframe(name: str, df: pd.DataFrame, cleaning_notes: List[str]) -> DatasetProfile:
    columns: List[ColumnProfile] = []
    for col in df.columns:
        series = df[col]
        role = _infer_role(col, series)
        samples = series.dropna().unique()[:5]
        columns.append(ColumnProfile(
            name=col,
            dtype=str(series.dtype),
            semantic_role=role,
            null_pct=round(100.0 * series.isna().mean(), 2),
            cardinality=int(series.nunique(dropna=True)),
            sample_values=[_jsonable(v) for v in samples],
            stats=_column_stats(series, role),
        ))
    return DatasetProfile(name=name, rows=len(df), columns=columns, cleaning_notes=cleaning_notes)


_MAX_JOIN_EDGES = 25
_CATEGORY_JOIN_MAX_CARD = 30   # a shared dimension (region) not an attribute (address)


def build_join_graph(profiles: Dict[str, DatasetProfile],
                     frames: Dict[str, pd.DataFrame]) -> List[JoinEdge]:
    """
    Discover how the files relate — foreign-key style relationships.

    A join is emitted only when the columns follow the FK convention: their
    *names match* and their *values overlap*. Requiring the name match is what
    keeps sequential-integer IDs from different entities (customer_id vs
    order_item_id) from being falsely linked just because their numeric ranges
    overlap. Category↔category joins are restricted to low-cardinality shared
    dimensions (a `region`), not high-cardinality attributes (an `address`).
    """
    edges: List[JoinEdge] = []
    files = list(profiles.keys())
    for i in range(len(files)):
        for j in range(i + 1, len(files)):
            lf, rf = files[i], files[j]
            for lc in profiles[lf].columns:
                if lc.semantic_role not in (ROLE_ID, ROLE_CATEGORY):
                    continue
                for rc in profiles[rf].columns:
                    if rc.semantic_role not in (ROLE_ID, ROLE_CATEGORY):
                        continue
                    if lc.name.lower() != rc.name.lower():
                        continue  # FK convention: matching key names
                    if lc.semantic_role == ROLE_CATEGORY and rc.semantic_role == ROLE_CATEGORY:
                        if lc.cardinality > _CATEGORY_JOIN_MAX_CARD or rc.cardinality > _CATEGORY_JOIN_MAX_CARD:
                            continue  # a shared dimension, not a coincidental attribute
                    overlap = _value_overlap(frames[lf][lc.name], frames[rf][rc.name])
                    if overlap >= 0.5:
                        edges.append(JoinEdge(lf, lc.name, rf, rc.name, round(overlap, 2)))
    edges.sort(key=lambda e: e.confidence, reverse=True)
    return edges[:_MAX_JOIN_EDGES]


def _value_overlap(ls: pd.Series, rs: pd.Series) -> float:
    try:
        lvals = set(ls.dropna().astype(str).unique())
        rvals = set(rs.dropna().astype(str).unique())
    except Exception:
        return 0.0
    if not lvals or not rvals:
        return 0.0
    return len(lvals & rvals) / min(len(lvals), len(rvals))


def structural_schema_hash(profiles: Dict[str, DatasetProfile]) -> str:
    """
    A hash of the *shape* of the data (files → columns → roles), with no values.
    Two sessions with the same schema shape produce the same hash, which is what
    lets the plan cache reuse an analysis plan across different-but-same-shaped
    uploads. (Adapted from Mnemon's structural_schema_hash.)
    """
    parts = []
    for fname in sorted(profiles):
        cols = sorted(f"{c.name}:{c.semantic_role}" for c in profiles[fname].columns)
        parts.append(fname + "|" + ",".join(cols))
    return hashlib.sha256("||".join(parts).encode()).hexdigest()[:16]


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if pd.isna(v):
        return None
    return str(v) if not isinstance(v, (int, float, str, bool)) else v
