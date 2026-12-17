"""Run the Llama 3.3 70B OpenRouter baseline on the two pinned Hard INSS 3 holdouts."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.predict import chunk_prompt, read_jsonl, score_rows  # noqa: E402
from re_synth import chunking  # noqa: E402

MODEL = "meta-llama/llama-3.3-70b-instruct"


def extract(messages, key, *, model=MODEL, max_tokens=5120, reasoning_effort=None):
    params = dict(model=model, messages=messages, temperature=0, max_tokens=max_tokens)
    if reasoning_effort:
        params["reasoning"] = {"effort": reasoning_effort}
    body = json.dumps(params).encode()
    request = Request("https://openrouter.ai/api/v1/chat/completions", body,
                      {"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=120) as response:
                choice = json.load(response)["choices"][0]
            return choice["message"].get("content") or ""
        except HTTPError as exc:
            if attempt == 2 or exc.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"OpenRouter HTTP {exc.code}") from None
        except (URLError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("OpenRouter connection timed out or failed") from None
        time.sleep(2 ** attempt)


def main():
    if not (key := os.environ.get("OPENROUTER_API_KEY")):
        raise SystemExit("Set OPENROUTER_API_KEY in this shell before running the baseline.")
    rows = read_jsonl(str(ROOT / "data" / "hard_inss3_distance_mix" / "test.jsonl"))
    out = ROOT / "outputs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    for subset, status in (("verified", "verified"), ("diagnostic", "distance_only_reject")):
        selected = [r for r in rows if r["meta"]["verification_status"] == status]
        final = out / f"llama-3.3-70b-inss3.{subset}.preds.jsonl"
        partial = final.with_suffix(".partial.jsonl")
        if final.exists() and not partial.exists():
            continue
        existing = read_jsonl(partial) if partial.exists() else []
        done = {r["id"]: r["raw"] for r in existing}
        with partial.open("a", encoding="utf-8") as f:
            for r in selected:
                if r["id"] in done:
                    continue
                parts = chunking.split(r["text"])
                raws = [extract(chunk_prompt(r, part), key) for part in parts or [None]]
                raw = raws[0] if len(raws) == 1 else chunking.merge_raws(raws, json.loads(r["slot_types"]), r["text"])
                done[r["id"]] = raw
                prediction = {"id": r["id"], "model": MODEL, "raw": raw}
                if len(raws) > 1:
                    prediction["chunks"] = raws
                f.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                f.flush()
        per, report = score_rows(selected, done)
        final.with_suffix(".jsonl.metrics.json").write_text(
            json.dumps({"report": report, "per_sample": per}, indent=1), encoding="utf-8")
        partial.replace(final)
        print(f"{subset}: {len(selected)} docs, slot-F1={report['all']['slot_f1']}")


if __name__ == "__main__":
    main()
