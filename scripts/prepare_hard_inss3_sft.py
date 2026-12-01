"""Prepare matched Qwen3 SFT inputs for the verified and distance-mix training arms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data import read_jsonl  # noqa: E402


def prepare(verified, mixed, test, mixed_test, out):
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
    for arm, rows in (("verified", verified), ("distance_mix", mixed)):
        if (test_ids | mixed_test_ids) & {row["meta"].get("source_id", row["id"]) for row in rows}:
            raise ValueError(f"{arm}: source ID overlaps the held-out test data")
    out.mkdir(parents=True, exist_ok=True)
    for arm, rows in (("verified", verified), ("distance_mix", mixed)):
        with (out / f"{arm}.train.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                # Qwen3 thinking mode: close an empty thinking block; no teacher traces exist.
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
    verified = read_jsonl("data/hard_inss3/train.jsonl")
    mixed = read_jsonl("data/hard_inss3_distance_mix/train.jsonl")
    test = read_jsonl("data/hard_inss3/eval.jsonl")
    mixed_test = read_jsonl("data/hard_inss3_distance_mix/test.jsonl")
    prepare(verified, mixed, test, mixed_test, args.out)
    print(f"Prepared {len(verified)} verified and {len(mixed)} distance-mix training rows; "
          f"{len(test)} verified and {len(mixed_test) - len(test)} supplemental test rows.")


if __name__ == "__main__":
    main()
