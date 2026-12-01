"""Build a training-only Hard INSS variant from a pinned, restored hard_inss3 snapshot."""
from __future__ import annotations

import argparse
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


def build(source: Path, out: Path) -> tuple[int, int]:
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
    for row in train:
        row["meta"].update(verification_status="verified", source_id=row["id"],
                           source_attempt=None, rejection_reasons=[])
    for row, attempt in zip(rejected, selected, strict=True):
        row["meta"].update(verification_status="distance_only_reject", source_id=attempt["id"],
                           source_attempt=attempt["attempt"], rejection_reasons=attempt["issues"])
    out.mkdir(parents=True, exist_ok=True)
    with (out / "train.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for row in train + rejected:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(train), len(rejected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "hard_inss3")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "hard_inss3_distance_mix")
    args = parser.parse_args()
    if args.source.resolve() == args.out.resolve():
        parser.error("--out must not overwrite the verified source dataset")
    verified, rejected = build(args.source, args.out)
    print(f"Train: {verified} verified + {rejected} distance-only rejects = {verified + rejected}. Eval unchanged.")


if __name__ == "__main__":
    main()
