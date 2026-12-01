"""Prepare matched Qwen3 SFT inputs for the verified and distance-mix training arms."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from train.data import read_jsonl  # noqa: E402


def prepare(verified, mixed, test, out):
    test_ids = {row["id"] for row in test}
    verified_ids = {row["id"] for row in verified}
    mixed_verified = {row["id"] for row in mixed if row["meta"]["verification_status"] == "verified"}
    if verified_ids != mixed_verified:
        raise ValueError("The mix must contain the same verified training IDs")
    for arm, rows in (("verified", verified), ("distance_mix", mixed)):
        if test_ids & {row["meta"].get("source_id", row["id"]) for row in rows}:
            raise ValueError(f"{arm}: source ID overlaps the verified test split")
    out.mkdir(parents=True, exist_ok=True)
    for arm, rows in (("verified", verified), ("distance_mix", mixed)):
        with (out / f"{arm}.train.jsonl").open("w", encoding="utf-8") as f:
            for row in rows:
                # Qwen3 thinking mode: close an empty thinking block; no teacher traces exist.
                target = "<think>\n\n</think>\n\n" + row["gt"]
                messages = row["prompt"] + [{"role": "assistant", "content": target}]
                f.write(json.dumps({"id": row["id"], "messages": messages, "meta": row["meta"]},
                                   ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    verified = read_jsonl("data/hard_inss3/train.jsonl")
    mixed = read_jsonl("data/hard_inss3_distance_mix/train.jsonl")
    test = read_jsonl("data/hard_inss3/eval.jsonl")
    prepare(verified, mixed, test, args.out)
    print(f"Prepared {len(verified)} verified and {len(mixed)} distance-mix training rows; "
          f"both arms use the separate {len(test)}-row verified test set.")


if __name__ == "__main__":
    main()
