"""Resume matched chunked INSS baselines using Copilot Claude Sonnet 5.5."""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eval.predict import chunk_prompt, read_jsonl, score_rows  # noqa: E402
from re_synth import chunking  # noqa: E402

MODEL = "copilot-claude-sonnet-5.5"


def copilot_command() -> list[str]:
    exe = shutil.which("copilot.exe") or shutil.which("copilot")
    if not exe:
        raise SystemExit("Install and authenticate the Copilot CLI first.")
    if Path(exe).suffix.lower() == ".cmd":
        shim = Path(exe).with_name("node_modules") / "@github" / "copilot" / "npm-loader.js"
        node = shutil.which("node")
        if not shim.is_file() or not node:
            raise SystemExit("A native Copilot executable or the npm Copilot launcher with Node is required.")
        return [node, str(shim)]
    return [exe]


def extraction_prompt(row, part):
    messages = chunk_prompt(row, part)
    prompt = "\n\n".join(m["content"] for m in messages)
    return prompt + '\n\nReturn only the JSON object. Preserve JSON key quotation marks; do not use Markdown fences.'


def assistant_text(stdout: str) -> str:
    answer = ""
    for line in stdout.split("\n"):
        if not line.strip():
            continue
        event = json.loads(line)
        if event.get("type") == "assistant.message":
            content = event.get("data", {}).get("content")
            if isinstance(content, str) and content.strip():
                answer = content.strip()
    return answer


def predict(exe, row):
    raws = []
    for part in chunking.split(row["text"]) or [None]:
        cmd = [*exe, "--model", MODEL.removeprefix("copilot-"), "--no-custom-instructions", "--disable-builtin-mcps",
               "--available-tools", "none", "--silent", "--stream", "off", "--output-format", "json",
               "-p", extraction_prompt(row, part)]
        for attempt in range(2):
            try:
                result = subprocess.run(cmd, encoding="utf-8", errors="replace", capture_output=True, timeout=180)
                raw = assistant_text(result.stdout) if result.returncode == 0 else ""
                if raw:
                    raws.append(raw)
                    break
                if attempt:
                    raise RuntimeError(f"Copilot returned exit {result.returncode} or no assistant message")
            except json.JSONDecodeError:
                if attempt:
                    raise RuntimeError("Copilot did not return valid JSONL events") from None
            except subprocess.TimeoutExpired:
                if attempt:
                    raise RuntimeError("Copilot request timed out") from None
    raw = raws[0] if len(raws) == 1 else chunking.merge_raws(raws, json.loads(row["slot_types"]), row["text"])
    return {"id": row["id"], "model": MODEL, "raw": raw} | ({"chunks": raws} if len(raws) > 1 else {})


def rows_from(relative):
    local = ROOT / relative
    if local.is_file():
        with local.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    return read_jsonl(str(local))


def run(exe, name, rows, workers):
    out = ROOT / "outputs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    final = out / f"sonnet-5.5-copilot.{name}.preds.jsonl"
    partial = final.with_suffix(".partial.jsonl")
    source = final if final.is_file() else partial
    done = {r["id"]: r["raw"] for r in read_jsonl(str(source))} if source.is_file() else {}
    by_id = {r["id"]: r for r in rows}
    todo = [r for i, r in by_id.items() if i not in done]
    print(f"{name}: {len(todo)} requests by document, {len(by_id)} unique documents", flush=True)
    if source == final and todo:
        raise ValueError(f"{final.name} exists but doesn't cover the dataset")
    if todo or source == partial:
        with ThreadPoolExecutor(max_workers=workers) as pool, partial.open("a", encoding="utf-8") as f:
            jobs = {pool.submit(predict, exe, r): r["id"] for r in todo}
            for job in as_completed(jobs):
                sid = jobs[job]
                try:
                    pred = job.result()
                except RuntimeError as err:
                    print(f"{name}: {sid}: {err}", file=sys.stderr, flush=True)
                    continue
                f.write(json.dumps(pred, ensure_ascii=False) + "\n")
                f.flush()
                done[sid] = pred["raw"]
        if set(done) != set(by_id):
            raise RuntimeError(f"{name}: completed {len(done)} of {len(by_id)}; rerun to resume")
        partial.replace(final)
    per, report = score_rows(rows, done)
    final.with_suffix(".jsonl.metrics.json").write_text(
        json.dumps({"report": report, "per_sample": per}, indent=1), encoding="utf-8")
    print(f"{name}: slot-F1={report['all']['slot_f1']} n={report['all']['n']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--datasets", nargs="+", choices=("verified", "diagnostic", "hard_inss"),
                   default=["verified", "diagnostic", "hard_inss"])
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    exe = copilot_command()
    for name in args.datasets:
        if name == "hard_inss":
            rows = rows_from("data/hard_inss/dev.jsonl")
        else:
            status = "verified" if name == "verified" else "distance_only_reject"
            rows = [r for r in rows_from("data/hard_inss3_distance_mix/test.jsonl")
                    if r["meta"]["verification_status"] == status]
        run(exe, name, rows, args.workers)


if __name__ == "__main__":
    main()
