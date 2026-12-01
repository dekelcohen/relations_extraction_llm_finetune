"""Append the Hard INSS 3 training mix to the complete, tracked stage-2 SFT set."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data import read_jsonl  # noqa: E402
from re_synth.teacher_cot import _ngrams, max_overlap  # noqa: E402


def prepare(legacy, verified, mixed, test, mixed_test, out):
    test_ids = {row["id"] for row in test}
    verified_ids = {row["id"] for row in verified}
    mixed_verified = {row["id"] for row in mixed if row["meta"]["verification_status"] == "verified"}
    if verified_ids != mixed_verified:
        raise ValueError("The mix must contain the same verified training IDs")
    common = [row for row in mixed_test if row["meta"]["verification_status"] == "verified"]
    if {r["id"]: (r["prompt"], r["gt"]) for r in common} != {r["id"]: (r["prompt"], r["gt"]) for r in test}:
        raise ValueError("The mix must contain the same verified test prompts and labels")
    supplemental = [row for row in mixed_test if row["meta"]["verification_status"] == "distance_only_reject"]
    mixed_test_ids = {row["meta"]["source_id"] for row in mixed_test}
    all_test_ids = test_ids | mixed_test_ids
    for rows in (legacy, verified, mixed):
        source_ids = {row["meta"].get("source_id", row["id"].partition("#")[0]) for row in rows}
        if all_test_ids & source_ids:
            raise ValueError("A training source ID overlaps the held-out test data")
    test_grams = [_ngrams(row["text"]) for row in mixed_test]
    for row in legacy:
        user = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
        if max_overlap(user.split("## Document", 1)[-1], test_grams) >= 0.5:
            raise ValueError(f"Legacy training row {row['id']} overlaps held-out text")
    ids = [row["id"] for row in legacy + mixed]
    if len(set(ids)) != len(ids):
        raise ValueError("Combined stage-2 source contains duplicate row IDs")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "stage2_plus_inss3.train.jsonl").open("w", encoding="utf-8") as f:
        for row in legacy:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for row in mixed:
            # Qwen3 thinking mode: close an empty thinking block; the new rows have no teacher traces.
            target = "<think>\n\n</think>\n\n" + row["gt"]
            messages = row["prompt"] + [{"role": "assistant", "content": target}]
            f.write(json.dumps({"id": row["id"], "messages": messages, "meta": row["meta"]},
                               ensure_ascii=False) + "\n")
    with (out / "distance_mix.supplemental_test.jsonl").open("w", encoding="utf-8") as f:
        for row in supplemental:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    # This exact historical training file is tracked in Git, not available in the configured Hub repo.
    with (ROOT / "data" / "sft_stage2" / "train_selfdistill.jsonl").open(encoding="utf-8") as f:
        legacy = [json.loads(line) for line in f if line.strip()]
    verified = read_jsonl("data/hard_inss3/train.jsonl")
    mixed = read_jsonl("data/hard_inss3_distance_mix/train.jsonl")
    test = read_jsonl("data/hard_inss3/eval.jsonl")
    mixed_test = read_jsonl("data/hard_inss3_distance_mix/test.jsonl")
    prepare(legacy, verified, mixed, test, mixed_test, args.out)
    print(f"Prepared {len(legacy) + len(mixed)} training rows ({len(legacy)} legacy stage-2 + {len(mixed)} new INSS); "
          f"{len(test)} verified and {len(mixed_test) - len(test)} supplemental test rows.")


if __name__ == "__main__":
    main()
