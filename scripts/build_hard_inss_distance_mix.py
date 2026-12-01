"""Build a split Hard INSS distance-reject variant from a restored hard_inss3 snapshot."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from re_synth import inss_multi as M  # noqa: E402
from re_synth.export import export_eval  # noqa: E402


DISTANCE_ISSUES = {"no_long_distance_fact", "few_far_employer"} | {
    f"few_far_{'_'.join(slots)}" for slots in M.FAR_SLOTS.values()
}
HOLDOUT_COUNTS = {"person_affiliation": 8, "supply_relation": 4, "asset_custody": 3}


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_attempts(plan, attempts, train, eval_rows):
    specs = {s["id"]: s for s in plan}
    eval_ids = {row["id"] for row in eval_rows}
    corpus = {row["id"]: M.shingles(row["text"]) for row in (*train, *eval_rows)}
    eligible = [
        r for r in attempts if r["status"] == "prog_fail" and not r.get("rejudge")
        and r["issues"] and set(r["issues"]) <= DISTANCE_ISSUES
        and r["id"] in specs and specs[r["id"]]["split"] == "train" and r["id"] not in eval_ids
        and r.get("output", {}).get("text")
    ]
    selected = {}
    for r in sorted(eligible, key=lambda r: (len(r["issues"]), r["id"], r["attempt"])):
        if r["id"] in selected or M.novelty_issues(r["output"]["text"], corpus):
            continue
        selected[r["id"]] = r
        corpus[attempt_id(r)] = M.shingles(r["output"]["text"])
    return list(selected.values())


def attempt_id(row):
    return f"{row['id']}-a{row['attempt']}"


def split_holdout(rejected, verified, counts):
    verified_ids = {row["id"] for row in verified}
    holdout = []
    for schema, count in counts.items():
        candidates = sorted(
            (row for row in rejected if row["meta"]["schema_id"] == schema
             and row["meta"]["source_id"] not in verified_ids),
            key=lambda row: hashlib.sha256(row["meta"]["source_id"].encode()).hexdigest(),
        )
        if len(candidates) < count:
            raise ValueError(f"{schema}: cannot reserve {count} rejects from {len(candidates)} eligible rows")
        holdout.extend(candidates[:count])
    ids = {row["id"] for row in holdout}
    return [row for row in rejected if row["id"] not in ids], holdout


def build(source: Path, out: Path, holdout_counts=None) -> tuple[int, int, int, int]:
    plan, attempts, train, eval_rows = (
        read(source / f"{name}.jsonl") for name in ("plan", "attempts", "train", "eval")
    )
    specs = {s["id"]: s for s in plan}
    selected = select_attempts(plan, attempts, train, eval_rows)
    if not selected:
        raise ValueError("No eligible distance-only rejects")
    samples = [{**M.to_sample(specs[r["id"]], r["output"]), "id": attempt_id(r)} for r in selected]
    with TemporaryDirectory() as tmp:
        rendered = Path(tmp) / "train.jsonl"
        export_eval(samples, rendered)
        rejected = read(rendered)
    for row in train + eval_rows:
        row["meta"].update(verification_status="verified", source_id=row["id"],
                           source_attempt=None, rejection_reasons=[])
    for row, attempt in zip(rejected, selected, strict=True):
        row["meta"].update(verification_status="distance_only_reject", source_id=attempt["id"],
                           source_attempt=attempt["attempt"], rejection_reasons=attempt["issues"])
    remaining, holdout = split_holdout(rejected, train, HOLDOUT_COUNTS if holdout_counts is None else holdout_counts)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train + remaining), ("test", eval_rows + holdout)):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(train), len(remaining), len(eval_rows), len(holdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "hard_inss3")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "hard_inss3_distance_mix")
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("--out must not overwrite the verified source dataset")
    train_verified, train_rejected, test_verified, test_rejected = build(args.source, args.out)
    print(f"Train: {train_verified} verified + {train_rejected} distance-only rejects. "
          f"Test: {test_verified} verified + {test_rejected} distance-only rejects.")


if __name__ == "__main__":
    main()
