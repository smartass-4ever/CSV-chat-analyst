"""
Ingestion & cleaning.

Turns raw CSV bytes into a clean, correctly-typed DataFrame and records what it
did. Cleaning is conservative: we fix types and normalise names, but we do NOT
silently drop rows — missing values are reported and left for the analysis to
handle explicitly, because dropping data changes the answer.
"""
from __future__ import annotations

import io
import re
from typing import List, Tuple

import numpy as np
import pandas as pd


def _normalise_columns(df: pd.DataFrame, notes: List[str]) -> pd.DataFrame:
    original = list(df.columns)
    cleaned = []
    for c in original:
        name = str(c).strip()
        name = re.sub(r"\s+", "_", name)
        name = re.sub(r"[^0-9a-zA-Z_]", "", name)
        cleaned.append(name or "col")
    # de-duplicate collisions
    seen: dict[str, int] = {}
    final = []
    for name in cleaned:
        if name in seen:
            seen[name] += 1
            final.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            final.append(name)
    if final != original:
        notes.append("Normalised column names (stripped whitespace/symbols).")
    df.columns = final
    return df


def _looks_numeric(series: pd.Series) -> bool:
    sample = series.dropna().astype(str).head(50)
    if sample.empty:
        return False
    hits = 0
    for v in sample:
        cleaned = re.sub(r"[,$%€£\s]", "", v)
        if re.fullmatch(r"-?\d*\.?\d+", cleaned):
            hits += 1
    return hits / len(sample) >= 0.8


def _coerce_numeric(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.replace(r"[,$%€£\s]", "", regex=True)
    return pd.to_numeric(cleaned, errors="coerce")


def _looks_datelike(name: str, series: pd.Series) -> bool:
    if re.search(r"date|time|day|month|year|_at$|_on$", name, re.I):
        return True
    sample = series.dropna().astype(str).head(30)
    if sample.empty:
        return False
    parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.8


def clean_dataframe(raw: bytes, filename: str) -> Tuple[pd.DataFrame, List[str]]:
    notes: List[str] = []
    df = pd.read_csv(io.BytesIO(raw))
    df = _normalise_columns(df, notes)

    for col in df.columns:
        series = df[col]
        if series.dtype != object:
            continue
        if _looks_datelike(col, series):
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
            if parsed.notna().mean() >= 0.7:
                df[col] = parsed
                notes.append(f"Parsed '{col}' as datetime.")
                continue
        if _looks_numeric(series):
            coerced = _coerce_numeric(series)
            if coerced.notna().mean() >= 0.7:
                df[col] = coerced
                notes.append(f"Converted '{col}' to numeric (stripped currency/thousands separators).")

    # Report missingness rather than dropping.
    missing = df.isna().sum()
    for col, n in missing.items():
        if n > 0:
            pct = 100.0 * n / max(len(df), 1)
            notes.append(f"'{col}' has {int(n)} missing value(s) ({pct:.1f}%).")

    # Flag obvious numeric outliers (informational only — never removed).
    for col in df.select_dtypes(include=[np.number]).columns:
        s = df[col].dropna()
        if len(s) >= 20:
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                outliers = ((s < q1 - 3 * iqr) | (s > q3 + 3 * iqr)).sum()
                if outliers:
                    notes.append(f"'{col}' has {int(outliers)} extreme outlier(s) (kept, flagged).")

    return df, notes
