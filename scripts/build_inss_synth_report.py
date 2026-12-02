"""Summarize paired Hard INSS generation attempts and render an HTML comparison."""
from __future__ import annotations

import argparse
import html
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ARMS = {
    "qwen": "Qwen3.8-27B base (INT4, medium)",
    "llama": "Llama 3.3 70B (OpenRouter)",
}
SUMMARY = Path("eval/inss_synth_comparison.json")
REPORT = Path("outputs/report/inss_synth_comparison.html")


def read(path: Path) -> list:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def candidate(row: dict) -> dict:
    output = row.get("output") or {}
    text = output.get("text")
    records = output.get("records")
    values = [
        value for record in records if isinstance(record, dict)
        for value in record.values() if isinstance(value, str) and value
    ] if isinstance(records, list) else []
    return {
        "status": row["status"],
        "parsed": bool(output),
        "issues": row.get("issues", []),
        "blind_f1": row.get("blind_f1"),
        "gold_spans": len(values) if isinstance(text, str) else 0,
        "verbatim_spans": sum(value in text for value in values) if isinstance(text, str) else 0,
    }


def collect(root: Path, *, allow_incomplete: bool = False) -> dict:
    plan = read(root / "qwen" / "plan.jsonl")
    if len(plan) != 50 or len({s["id"] for s in plan}) != 50 or plan != read(root / "llama" / "plan.jsonl"):
        raise ValueError("Both arms must share the same 50 unique specs")
    rows = {s["id"]: {"id": s["id"], "schema": s["schema_id"]} for s in plan}
    pending = []
    for arm in ARMS:
        arm_root = root / arm
        if allow_incomplete and not (arm_root / "ledger.jsonl").exists():
            pending.append(arm)
            continue
        generation_ids = [r["id"] for r in read(arm_root / "ledger.jsonl") if r["kind"] == "gen_calls"]
        if len(generation_ids) != 50 or set(generation_ids) != set(rows):
            raise ValueError(f"{arm} must account for exactly one generation call per spec")
        for r in read(arm_root / "attempts.jsonl"):
            if r.get("rejudge"):
                continue
            row = rows[r["id"]]
            if arm in row and row[arm]["status"] != "judge_error":
                raise ValueError(f"Unexpected second generation: {arm} {r['id']}")
            row[arm] = candidate(r)
        if any(arm not in row for row in rows.values()):
            raise ValueError(f"{arm} is missing completed attempt statuses")
    return {"judge": "copilot-gpt-6.2-sol", "min_f1": 0.7, "pending": pending, "pairs": list(rows.values())}


def summarize(results: list) -> dict:
    statuses = Counter(r["status"] for r in results)
    scores = [r["blind_f1"] for r in results if r["blind_f1"] is not None]
    return {
        "calls": len(results), "parsed": sum(r["parsed"] for r in results), "accepted": statuses["ok"],
        "judged": len(scores), "mean_f1": f"{mean(scores):.3f}" if scores else "-",
        "verbatim": f"{sum(r['verbatim_spans'] for r in results)} / {sum(r['gold_spans'] for r in results)}",
        "statuses": statuses,
        "issues": Counter(issue for r in results for issue in r["issues"]),
    }


def render(summary: dict) -> str:
    esc = lambda value: html.escape(str(value))  # noqa: E731
    def tr(values, tag="td"):
        return "<tr>" + "".join(f"<{tag}>{esc(value)}</{tag}>" for value in values) + "</tr>"

    pairs = summary["pairs"]
    pending = summary.get("pending", [])
    stats = {arm: summarize([r[arm] for r in pairs]) for arm in ARMS if arm not in pending}
    comparison = tr(("Generator", "Calls", "Parsed", "Accepted", "Blind scored", "Mean blind slot-F1", "Verbatim gold strings"), "th")
    for arm, name in ARMS.items():
        if arm in pending:
            comparison += tr((name, "Pending", "-", "-", "-", "-", "-"))
            continue
        s = stats[arm]
        comparison += tr((name, s["calls"], s["parsed"], s["accepted"], s["judged"], s["mean_f1"], s["verbatim"]))
    counters = ""
    for arm in stats:
        name = ARMS[arm]
        counters += f"<h3>{esc(name)}</h3><table>" + tr(("Outcome", "Count"), "th")
        counters += "".join(tr(item) for item in stats[arm]["statuses"].most_common()) + "</table><table>"
        counters += tr(("Most common failed checks", "Count"), "th")
        counters += "".join(tr(item) for item in stats[arm]["issues"].most_common(15)) + "</table>"
    details = tr(("Shared prompt", "Schema", "Qwen status", "Qwen F1", "Qwen checks", "Llama status", "Llama F1", "Llama checks"), "th")
    for row in pairs:
        cells = [row["id"], row["schema"]]
        for arm in ARMS:
            if arm in pending:
                cells.extend(("pending", "-", "-"))
                continue
            r = row[arm]
            cells.extend((r["status"], r["blind_f1"] if r["blind_f1"] is not None else "-", ", ".join(r["issues"])))
        details += tr(cells)
    return (
        "<!doctype html><meta charset=utf-8><title>Hard INSS generation comparison</title>"
        "<style>body{font:15px system-ui;margin:2rem}table{border-collapse:collapse;margin-bottom:1rem}"
        "td,th{border:1px solid #ccc;padding:.4rem;text-align:left}th{background:#eee}</style>"
        '<p><a href="pilot_compare.html">Main evaluation report</a></p><h1>Hard INSS generation comparison</h1>'
        f"<p>{len(pairs)} matched Persian prompts per model; one generation call per prompt, including provider failures. "
        "Gold is supplied by each generator, not independently annotated. Verbatim counts check its nonempty string "
        "values against the document; they do not prove correct attribution. The blind extractor sees only the document "
        f"and schema ({esc(summary['judge'])}; minimum F1 {esc(summary['min_f1'])}). Mean F1 covers only scored documents "
        "and should be read alongside the pass rates.</p>"
        f"<table>{comparison}</table><h2>Outcomes and rejection reasons</h2>{counters}"
        f"<h2>Paired prompt outcomes</h2><table>{details}</table>"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, help="Collect completed attempts into the compact report data")
    p.add_argument("--allow-incomplete", action="store_true", help="Mark arms that have not started evaluation as pending")
    p.add_argument("--summary", type=Path, default=SUMMARY)
    p.add_argument("--out", type=Path, default=REPORT)
    a = p.parse_args()
    if a.runs:
        summary = collect(a.runs, allow_incomplete=a.allow_incomplete)
        a.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        summary = json.loads(a.summary.read_text(encoding="utf-8"))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(render(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
