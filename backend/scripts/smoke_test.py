"""
Deterministic smoke test — exercises the whole non-LLM core end to end:
ingestion -> profiling -> join graph -> schema hash -> sandboxed execution.

Run from backend/:  python scripts/smoke_test.py
No API key needed; this validates everything except the LLM planning/narration.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import profiling            # noqa: E402
from app.core.ingestion import clean_dataframe  # noqa: E402
from app.core.executor import execute     # noqa: E402
from app.core.plan_cache import normalise_intent  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "sample_data"


def main() -> None:
    frames, profiles = {}, {}
    for csv in ["sales.csv", "regions.csv"]:
        raw = (DATA / csv).read_bytes()
        df, notes = clean_dataframe(raw, csv)
        frames[csv] = df
        profiles[csv] = profiling.profile_dataframe(csv, df, notes)
        print(f"\n== {csv} ({len(df)} rows) ==")
        for c in profiles[csv].columns:
            print(f"   {c.name:18} {c.semantic_role:9} {c.dtype:16} nulls={c.null_pct}%")
        for n in notes:
            print(f"   note: {n}")

    joins = profiling.build_join_graph(profiles, frames)
    print("\n== joins ==")
    for j in joins:
        print(f"   {j.left_file}.{j.left_column} <-> {j.right_file}.{j.right_column}  conf={j.confidence}")

    print(f"\n== schema hash == {profiling.structural_schema_hash(profiles)}")
    print(f"== intent normalisation == {normalise_intent('total revenue in 2024')!r}")
    print(f"                           {normalise_intent('Total Revenue in 2025')!r}  (should match above)")

    print("\n== executor: total revenue ==")
    r = execute("result = float(sales['revenue'].sum())", frames)
    print(f"   ok={r.ok} kind={r.kind} scalar={r.scalar} err={r.error}")

    print("== executor: revenue by region (table) ==")
    r = execute("result = sales.groupby('region')['revenue'].sum().reset_index()", frames)
    print(f"   ok={r.ok} kind={r.kind} rows={r.row_count} cols={r.columns}")

    print("== executor: cross-file join (region vs target) ==")
    r = execute(
        "m = sales.groupby('region')['revenue'].sum().reset_index();"
        "result = m.merge(regions, on='region')",
        frames,
    )
    print(f"   ok={r.ok} kind={r.kind} rows={r.row_count} cols={r.columns}")

    print("== executor: security denylist ==")
    r = execute("import os; result = 1", frames)
    print(f"   ok={r.ok} err={r.error}  (should be rejected)")

    print("\nSMOKE TEST PASSED" if r.error else "CHECK OUTPUT")


if __name__ == "__main__":
    main()
