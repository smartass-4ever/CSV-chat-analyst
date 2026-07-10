"""
Inspect an arbitrary dataset (a folder of CSVs or a .zip) through the
Data Understanding Layer: cleaning -> semantic schema -> join graph.

Usage:  python scripts/inspect_dataset.py <path-to-folder-or-zip>
"""
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core import profiling                     # noqa: E402
from app.core.ingestion import clean_dataframe     # noqa: E402


def resolve_folder(arg: Path) -> Path:
    if arg.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="dataset_"))
        with zipfile.ZipFile(arg) as z:
            z.extractall(tmp)
        return tmp
    return arg


def main() -> None:
    folder = resolve_folder(Path(sys.argv[1]))
    csvs = sorted(p for p in folder.rglob("*.csv"))
    frames, profiles = {}, {}

    for csv in csvs:
        try:
            df, notes = clean_dataframe(csv.read_bytes(), csv.name)
        except Exception as e:  # noqa: BLE001
            print(f"\n!! FAILED to read {csv.name}: {type(e).__name__}: {e}")
            continue
        frames[csv.name] = df
        profiles[csv.name] = profiling.profile_dataframe(csv.name, df, notes)
        print(f"\n== {csv.name}  ({len(df):,} rows, {len(df.columns)} cols) ==")
        for c in profiles[csv.name].columns:
            print(f"   {c.name:24} {c.semantic_role:9} {c.dtype:16} nulls={c.null_pct}%  card={c.cardinality}")
        for n in notes[:3]:
            print(f"   · {n}")

    joins = profiling.build_join_graph(profiles, frames)
    print(f"\n== JOIN GRAPH ({len(joins)} edges detected) ==")
    for j in joins[:25]:
        print(f"   {j.left_file}.{j.left_column}  <->  {j.right_file}.{j.right_column}   conf={j.confidence}")

    print(f"\nschema hash: {profiling.structural_schema_hash(profiles)}")
    print(f"files: {len(frames)}   total rows: {sum(len(d) for d in frames.values()):,}")


if __name__ == "__main__":
    main()
