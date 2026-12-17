"""Evaluate OpenRouter baselines on pinned INSS datasets (Qwen4 by default)."""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv

from eval.predict import chunk_prompt, read_jsonl, score_rows
from eval.predict_inss3_openrouter import MODEL as LLAMA_MODEL, extract
from eval.predict_qwen4_pilot import MODEL, ROOT
from re_synth import chunking

LABEL = "Qwen4-35B-A3B (OpenRouter)"
QWEN27_MODEL = "qwen/qwen3.8-27b"
DEEPSEEK_MODEL = "deepseek/deepseek-v4.1-flash-1017"
OPENROUTER_MODELS = {
    MODEL: "qwen4-35b-a3b",
    QWEN27_MODEL: "qwen3.8-27b-openrouter-medium",
    LLAMA_MODEL: "llama-3.3-70b-openrouter",
    DEEPSEEK_MODEL: "deepseek-v4.1-flash-1017-openrouter-medium",
}
MODEL_OPTIONS = {
    QWEN27_MODEL: {"max_tokens": 12288, "reasoning_effort": "medium"},
    DEEPSEEK_MODEL: {"max_tokens": 16384, "reasoning_effort": "medium"},
}
SETS = {
    "hard_inss": ("data/hard_inss/dev.jsonl", 39, 38),
    "inss3-fixed": ("data/inss_hard_3_verified/test.jsonl", 36, 36),
}
ALL_SET = "inss3-all"
TRAIN_PATH = "data/inss_hard_3_verified/train.jsonl"
REPAIR = "distance_repair"


def prediction_path(name: str, model=MODEL) -> Path:
    stem = OPENROUTER_MODELS[model]
    return ROOT / "outputs/eval" / f"{stem}.{name}.preds.jsonl"


def cohort_rows(rows):
    original, repaired = [], []
    for row in rows:
        meta = row["meta"]
        if meta["verification_status"] != "verified":
            raise ValueError("Fixed INSS 3 test must contain only verified rows")
        (repaired if meta.get("verification_method") == REPAIR else original).append(row)
    if (len(original), len(repaired)) != (22, 14):
        raise ValueError("Expected 22 original and 14 repaired INSS 3 test rows")
    return original, repaired


def predict(row, key, model=MODEL):
    parts = chunking.split(row["text"])
    raws = [extract(chunk_prompt(row, part), key, model=model, **MODEL_OPTIONS.get(model, {}))
            for part in parts or [None]]
    raw = raws[0] if len(raws) == 1 else chunking.merge_raws(
        raws, json.loads(row["slot_types"]), row["text"])
    result = {"id": row["id"], "model": model, "raw": raw}
    if len(raws) > 1:
        result["chunks"] = raws
    return result


def cached_test_predictions(model, test_ids):
    path = prediction_path("inss3-fixed", model)
    if not path.is_file():
        return []
    rows = read_jsonl(str(path))
    if len(rows) != len(test_ids) or {r["id"] for r in rows} != test_ids or any(r["model"] != model for r in rows):
        raise ValueError("Cached INSS 3 test predictions do not match this model and split")
    return rows


def run(name, key, workers, model=MODEL):
    if name == ALL_SET:
        train = read_jsonl(str(ROOT / TRAIN_PATH))
        test = read_jsonl(str(ROOT / SETS["inss3-fixed"][0]))
        if len(train) != 61 or any(r["meta"]["verification_status"] != "verified" for r in train):
            raise ValueError("Expected 61 verified INSS 3 train rows")
        cohort_rows(test)
        rows = train + test
        expected_rows = expected_ids = 97
        cohorts = {"train": train, "test": test}
    else:
        source, expected_rows, expected_ids = SETS[name]
        rows = read_jsonl(str(ROOT / source))
        cohorts = dict(zip(("original", "repaired"), cohort_rows(rows))) if name == "inss3-fixed" else {}
    # The legacy baseline predicts the last row per ID and scores all 39 rows.
    unique = {row["id"]: row for row in rows}
    if (len(rows), len(unique)) != (expected_rows, expected_ids):
        raise ValueError(f"Unexpected row or ID count for {name}")

    final = prediction_path(name, model)
    partial = final.with_suffix(".partial.jsonl")
    if final.exists() and partial.exists():
        raise ValueError(f"Both completed and partial predictions exist for {name}")
    current = final if final.exists() else partial
    existing = read_jsonl(str(current)) if current.exists() else []
    done = {row["id"]: row["raw"] for row in existing}
    if len(done) != len(existing) or not done.keys() <= unique.keys() or any(r["model"] != model for r in existing):
        raise ValueError(f"Prediction checkpoint does not match {name}")
    if current == final and done.keys() != unique.keys():
        raise ValueError(f"Completed predictions do not cover {name}")
    if current != final:
        partial.parent.mkdir(parents=True, exist_ok=True)
        seed = cached_test_predictions(model, {r["id"] for r in test}) if name == ALL_SET else []
        with partial.open("a", encoding="utf-8") as out, ThreadPoolExecutor(max_workers=workers) as pool:
            for result in seed:
                if result["id"] not in done:
                    out.write(json.dumps(result, ensure_ascii=False) + "\n")
                    done[result["id"]] = result["raw"]
            out.flush()
            pending = (row for sid, row in unique.items() if sid not in done)
            for result in pool.map(lambda row: predict(row, key, model), pending):
                out.write(json.dumps(result, ensure_ascii=False) + "\n")
                out.flush()
                done[result["id"]] = result["raw"]
                print(f"{model} {name}: {len(done)}/{len(unique)}", flush=True)

    per, report = score_rows(rows, done)
    if len(rows) != len(unique):
        _, grouped = score_rows(list(unique.values()), done)
        report["unique_ids"] = grouped["all"]
    for cohort, selected in cohorts.items():
        _, grouped = score_rows(selected, done)
        report[cohort] = grouped["all"]
    final.with_suffix(".jsonl.metrics.json").write_text(
        json.dumps({"report": report, "per_sample": per}, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if current != final:
        partial.replace(final)
    print(f"{model} {name}: {report['all']['n']} rows, slot-F1={report['all']['slot_f1']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", choices=(*SETS, ALL_SET), action="append", dest="sets")
    parser.add_argument("--model", choices=OPENROUTER_MODELS, action="append", dest="models")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    load_dotenv(ROOT / ".env", override=False)
    if not (key := os.environ.get("OPENROUTER_API_KEY")):
        parser.error("Set OPENROUTER_API_KEY before running the baseline.")
    for model in args.models or [MODEL]:
        for name in args.sets or SETS:
            run(name, key, args.workers, model)


if __name__ == "__main__":
    main()
