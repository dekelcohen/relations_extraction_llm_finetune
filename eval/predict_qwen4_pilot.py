"""Run OpenRouter Qwen4-35B-A3B on the synthetic pilot's matched Llama evaluation IDs."""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from eval.predict_inss3_openrouter import extract  # noqa: E402
from re_synth import chunking  # noqa: E402
from re_synth.mine import sample_messages  # noqa: E402
from re_synth.score import slot_types_for  # noqa: E402

MODEL = "qwen/qwen4-35b-a3b"
OUT = ROOT / "outputs/eval/qwen4-35b-a3b.pilot.preds.jsonl"


def read_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, help="Smoke-test selected IDs without publishing a full pilot result.")
    args = parser.parse_args()
    load_dotenv(ROOT / ".env", override=False)
    if not (key := os.environ.get("OPENROUTER_API_KEY")):
        raise SystemExit("Set OPENROUTER_API_KEY before running the baseline.")

    pilot = ROOT / "data/pilot"
    ids = {row["id"] for row in read_jsonl(pilot / "export/pilot_all.jsonl")}
    llama_ids = {row["id"] for row in read_jsonl(pilot / "preds_weak.jsonl")}
    rows = [row for row in read_jsonl(pilot / "samples.jsonl") if row["id"] in ids]
    if len(rows) != len(ids) or not ids <= llama_ids:
        raise SystemExit("Pilot source or cached Llama predictions do not cover the full comparison set.")
    if OUT.is_file():
        return
    partial = OUT.with_suffix(".partial.jsonl")
    done = {row["id"] for row in read_jsonl(partial)} if partial.is_file() else set()
    if not done <= ids:
        raise SystemExit("Partial predictions contain IDs outside the matched pilot set.")

    def predict(row):
        parts = chunking.split(row["text"])
        raws = [extract(sample_messages(row | {"text": part}), key, model=MODEL)
                for part in parts or [row["text"]]]
        raw = raws[0] if len(raws) == 1 else chunking.merge_raws(
            raws, slot_types_for(row["schema_id"], inline=row.get("schema")), row["text"])
        return {"id": row["id"], "model": MODEL, "raw": raw}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if row["id"] not in done][:args.limit]
    with partial.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(predict, pending):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            out.flush()
            done.add(result["id"])
    print(f"{MODEL}: {len(done)}/{len(ids)} matched pilot predictions")
    if done == ids:
        partial.replace(OUT)


if __name__ == "__main__":
    main()
