"""
Executor — runs the generated pandas deterministically.

This is why answers are exact: the LLM only *plans*; the number is produced by
running real pandas on the real data. There is nothing to "verify" about the
arithmetic — it is correct by construction of having run.

Security: executing model-generated code is a genuine risk. For this PoC the
code runs in a restricted namespace (only pandas/numpy and the dataframes, no
builtins, no imports) with a static denylist as defense-in-depth. A production
system would harden this further — a subprocess/container sandbox or
RestrictedPython. That trade-off is called out in the README.
"""
from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..config import settings

# Tokens that have no business in an analytical expression.
_DENY = re.compile(
    r"\b(import|__[a-z]+__|open|exec|eval|compile|globals|locals|getattr|setattr|"
    r"delattr|input|breakpoint|os|sys|subprocess|socket|shutil|pathlib|requests|"
    r"pickle|marshal)\b"
)

# A small, explicit set of safe builtins the analysis may legitimately use.
_SAFE_BUILTINS = {
    k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
    for k in (
        "len", "range", "min", "max", "sum", "sorted", "abs", "round", "list",
        "dict", "set", "tuple", "str", "int", "float", "bool", "enumerate",
        "zip", "map", "filter", "any", "all", "True", "False", "None",
    )
}


@dataclass
class ExecutionResult:
    ok: bool
    kind: str = "none"                       # scalar | table | none
    scalar: Any = None
    columns: List[str] = field(default_factory=list)
    rows: List[Dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    error: Optional[str] = None
    # A compact text rendering of the *full* result, for grounding the narrator.
    grounding_text: str = ""


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, (pd.Timestamp,)):
        return str(v)
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, (int, float, str, bool)) or v is None:
        return v
    return str(v)


def _normalise_result(result: Any) -> ExecutionResult:
    if isinstance(result, pd.DataFrame):
        df = result.reset_index() if result.index.name or not isinstance(result.index, pd.RangeIndex) else result
        cols = [str(c) for c in df.columns]
        capped = df.head(settings.max_result_rows)
        rows = [{str(k): _jsonable(v) for k, v in rec.items()} for rec in capped.to_dict(orient="records")]
        return ExecutionResult(
            ok=True, kind="table", columns=cols, rows=rows, row_count=len(df),
            grounding_text=df.head(50).to_string(index=False),
        )
    if isinstance(result, pd.Series):
        return _normalise_result(result.to_frame())
    # scalar / dict / other
    val = _jsonable(result)
    return ExecutionResult(ok=True, kind="scalar", scalar=val, row_count=1,
                           grounding_text=str(val))


def _normalise_code(code: str) -> str:
    """Make model-generated code parseable.

    Open models often emit an unindented leading comment followed by uniformly
    *indented* code — which `textwrap.dedent` can't fix (the comment at column 0
    makes the common indent zero). Dropping full-line comments and blank lines
    first, then dedenting, leaves clean top-level statements.
    """
    lines = [ln for ln in code.splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")]
    return textwrap.dedent("\n".join(lines)).strip()


def execute(pandas_code: str, frames: Dict[str, pd.DataFrame]) -> ExecutionResult:
    pandas_code = _normalise_code(pandas_code)
    if _DENY.search(pandas_code):
        return ExecutionResult(ok=False, error="Rejected: expression contains a disallowed operation.")

    # Expose frames both as a dict `dfs[...]` and as sanitised variable names.
    namespace: Dict[str, Any] = {"pd": pd, "np": np, "dfs": frames}
    for name, df in frames.items():
        var = re.sub(r"[^0-9a-zA-Z_]", "_", name.rsplit(".", 1)[0])
        namespace.setdefault(var, df)

    sandbox_globals = {"__builtins__": _SAFE_BUILTINS}
    try:
        exec(compile(pandas_code, "<analysis>", "exec"), sandbox_globals, namespace)
    except Exception as e:  # noqa: BLE001 — surface any runtime error to the caller
        return ExecutionResult(ok=False, error=f"{type(e).__name__}: {e}")

    if "result" not in namespace:
        return ExecutionResult(ok=False, error="Analysis did not produce a `result` value.")
    try:
        return _normalise_result(namespace["result"])
    except Exception as e:  # noqa: BLE001
        return ExecutionResult(ok=False, error=f"Could not serialise result: {e}")
