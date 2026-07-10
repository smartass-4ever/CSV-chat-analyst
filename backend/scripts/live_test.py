"""
Live end-to-end test — runs real questions through the full pipeline
(plan -> execute -> verify -> narrate) using the configured LLM.

Reads backend/.env for the provider/model/key. Run from backend/:
    python scripts/live_test.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import settings                    # noqa: E402
from app.core import profiling                     # noqa: E402
from app.core.ingestion import clean_dataframe     # noqa: E402
from app.core.orchestrator import answer           # noqa: E402
from app.core.session_store import store           # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "sample_data"


def main() -> None:
    session = store.create()
    for csv in ["sales.csv", "regions.csv"]:
        df, notes = clean_dataframe((DATA / csv).read_bytes(), csv)
        session.frames[csv] = df
        session.profiles[csv] = profiling.profile_dataframe(csv, df, notes)
    session.joins = profiling.build_join_graph(session.profiles, session.frames)
    session.schema_hash = profiling.structural_schema_hash(session.profiles)

    print(f"provider={settings.llm_provider}  model={settings.llm_model}\n")

    questions = [
        "What is the total revenue?",
        "Show total revenue by region",
        "Now compare each region's revenue to its quarterly target",  # cross-file + multi-turn
        "What is the total revenue?",  # repeat -> should hit the plan cache
    ]
    for q in questions:
        print(f"Q: {q}")
        try:
            r = answer(session, q)
        except Exception as e:  # noqa: BLE001
            print(f"   !! ERROR: {type(e).__name__}: {e}\n")
            continue
        print(f"   answer: {r.answer}")
        print(f"   type={r.response_type}  cache={r.from_cache}  verified={r.verification.passed}"
              f"  intent_checked={r.verification.llm_intent_check}  files={r.files_used}")
        if r.verification.issues:
            print(f"   issues: {r.verification.issues}")
        code_oneline = " ".join(r.generated_code.split())
        print(f"   code: {code_oneline[:180]}")
        if r.chart:
            print(f"   chart: {r.chart.type} x={r.chart.x} y={r.chart.y} points={len(r.chart.data)}")
        print()


if __name__ == "__main__":
    main()
