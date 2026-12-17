"""Build the cross-dataset summary table (one row per model, one column per eval set) and an HTML nav/dropdown,
inserted near the top of the report (right after <h1>). Reuses saved metrics when present and scores available
predictions for older sets that lack a sidecar.

python eval/build_summary.py --report outputs/report/pilot_compare.html
"""
from __future__ import annotations

import argparse
import html
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "train"))
from hf_data import resolve_path  # noqa: E402
from eval.inss3_report import FULL_SECTION, FULL_VIEW, QWEN4_SECTIONS, VERIFIED_22, VERIFIED_36, VIEWS, load_view  # noqa: E402
from eval.predict_qwen4_inss import ALL_SET, LLAMA_MODEL, LABEL as QWEN4_LABEL, prediction_path as qwen4_predictions  # noqa: E402
from eval.report_viewer_links import VIEWER_LINKS  # noqa: E402
from re_synth.mine import load_preds, score_preds  # noqa: E402
from re_synth.score import aggregate  # noqa: E402

E = ROOT / "outputs" / "eval"
HARD_INSS_LABEL = "hard_inss (t=39)"
VERIFIED_ALL = "INSS 3 verified (all=97)"
ARCHIVE = Path(__file__).with_name("historical_slot_f1.json")
VERIFIER_RESULTS = Path(__file__).with_name("verifier_llama_summary.json")
VERIFIER_DATASET = "https://huggingface.co/datasets/Shani123/re-verification-hefa"
VERIFIER_ARMS = {
    "no_verifier": "Llama-3.3-70B (OpenRouter, matched baseline)",
    "verifier": "Llama-3.3-70B + Qwen3-4B verifier",
}

# label -> {set: preds path}. pilot uses the "-think" naming; grpo_dev/test_long/hard_inss use ".<set>.".
MODELS = {
    "qwen3-4b-ft (s1)": {"pilot": E / "qwen3-4b-ft-think.preds.jsonl", "grpo_dev": E / "sft.grpo_dev.preds.jsonl",
                         "test_long": E / "sft.test_long.preds.jsonl"},
    "qwen3-4b-grpo": {"pilot": E / "qwen3-4b-grpo-think.preds.jsonl", "grpo_dev": E / "grpo-final.grpo_dev.preds.jsonl",
                      "test_long": E / "grpo.test_long.preds.jsonl", "hard_inss": E / "grpo.hard_inss.preds.jsonl"},
    "qwen3-4b-ft (s2 self-distill)": {"pilot": E / "qwen3-4b-ft-stage2-awq-think.preds.jsonl",
                                      "grpo_dev": E / "qwen3-4b-ft-stage2-awq.grpo_dev.preds.jsonl",
                                      "test_long": E / "qwen3-4b-ft-stage2-awq.test_long.preds.jsonl",
                                      "hard_inss": E / "qwen3-4b-ft-stage2-awq.hard_inss.preds.jsonl"},
    "qwen3.5-9b-ft (s1)": {"pilot": E / "qwen3.5-9b-ft-think.preds.jsonl",
                           "grpo_dev": E / "qwen3.5-9b-ft.grpo_dev.preds.jsonl",
                           "test_long": E / "qwen3.5-9b-ft.test_long.preds.jsonl",
                           "hard_inss": E / "qwen3.5-9b-ft.hard_inss.preds.jsonl"},
    "qwen3.5-9b-ft (s2 self-distill)": {"pilot": E / "qwen3.5-9b-ft-stage2-think.preds.jsonl",
                                        "grpo_dev": E / "qwen3.5-9b-ft-stage2.grpo_dev.preds.jsonl",
                                        "test_long": E / "qwen3.5-9b-ft-stage2.test_long.preds.jsonl",
                                        "hard_inss": E / "qwen3.5-9b-ft-stage2.hard_inss.preds.jsonl"},
    "qwen3.8-27b base (medium)": {"pilot": E / "qwen3.8-27b-int4-medium-think.preds.jsonl",
                                  "grpo_dev": E / "qwen3.8-27b-int4-medium.grpo_dev.preds.jsonl",
                                  "test_long": E / "qwen3.8-27b-int4-medium.test_long.preds.jsonl",
                                  "hard_inss": E / "qwen3.8-27b-int4-medium.hard_inss.preds.jsonl"},
    "Qwen3.8-27B (OpenRouter, medium)": {},
    "qwen3.8-27b-ft s1 (medium)": {"pilot": E / "qwen3.8-27b-ft-int4-medium-think.preds.jsonl",
                                   "grpo_dev": E / "qwen3.8-27b-ft-int4-medium.grpo_dev.preds.jsonl",
                                   "test_long": E / "qwen3.8-27b-ft-int4-medium.test_long.preds.jsonl",
                                   "hard_inss": E / "qwen3.8-27b-ft-int4-medium.hard_inss.preds.jsonl"},
    "qwen3.8-27b-ft s2 (medium)": {"pilot": E / "qwen3.8-27b-ft-stage2-int4-medium-think.preds.jsonl",
                                   "grpo_dev": E / "qwen3.8-27b-ft-stage2-int4-medium.grpo_dev.preds.jsonl",
                                   "test_long": E / "qwen3.8-27b-ft-stage2-int4-medium.test_long.preds.jsonl",
                                   "hard_inss": E / "qwen3.8-27b-ft-stage2-int4-medium.hard_inss.preds.jsonl"},
    "llama-3.3-70b": {"pilot": ROOT / "data/pilot/preds_weak.jsonl", "grpo_dev": ROOT / "data/stage_2_RL_GRPO/preds_weak.jsonl",
                      "test_long": ROOT / "data/test_long/preds_weak.jsonl", "hard_inss": ROOT / "data/hard_inss/preds_weak.jsonl",
                      VERIFIED_ALL: qwen4_predictions(ALL_SET, LLAMA_MODEL)},
    "Sonnet 5.5": {"pilot": ROOT / "data/pilot/preds_strong.jsonl", "grpo_dev": ROOT / "data/stage_2_RL_GRPO/preds_strong.jsonl",
                   "test_long": ROOT / "data/test_long/preds_strong.jsonl",
                   "hard_inss": E / "sonnet-5.5-copilot.hard_inss.preds.jsonl"},
    "GLM-5.3 (OpenRouter)": {s: E / f"glm-5.3.{s}.preds.jsonl" for s in ("test_long", "hard_inss")},
    QWEN4_LABEL: {"pilot": qwen4_predictions("pilot"), "hard_inss": qwen4_predictions("hard_inss"),
                  VERIFIED_ALL: qwen4_predictions(ALL_SET)},
}
METRIC_MODEL_IDS = {"GLM-5.3 (OpenRouter)": "z-ai/glm-5.3"}
SETS = ["pilot", "grpo_dev", "test_long", "test_long (70, no trunc)", "hard_inss",
        VERIFIED_22, VERIFIED_36, VERIFIED_ALL]
for subset, dataset, _ in VIEWS:
    if subset == "verified":
        for label, path in load_view(dataset)["preds"].items():
            MODELS.setdefault(label, {})[VERIFIED_22] = ROOT / path
for label, path in load_view(FULL_VIEW)["preds"].items():
    MODELS.setdefault(label, {})[VERIFIED_36] = ROOT / path
MODELS.setdefault("qwen3-4b-ft (s2 self-distill)", {})[VERIFIED_ALL] = (
    E / f"qwen3-4b-ft-stage2-awq.{ALL_SET}.preds.jsonl"
)
MODELS["qwen3-4b-ft (s1)"]["hard_inss"] = E / "qwen3-4b-ft-s1.hard_inss.preds.jsonl"
s1_test_long = E / "qwen3-4b-ft-s1.test_long.preds.jsonl"
if s1_test_long.is_file() or s1_test_long.with_suffix(".jsonl.metrics.json").is_file():
    MODELS["qwen3-4b-ft (s1)"]["test_long"] = s1_test_long
for s in ("pilot", "grpo_dev", "test_long", "hard_inss"):
    suffix = "-think.preds.jsonl" if s == "pilot" else f".{s}.preds.jsonl"
    preferred = E / f"qwen3-4b-awq{suffix}"
    MODELS["Qwen3-4B base"][s] = (
        preferred if preferred.is_file() or preferred.with_suffix(".jsonl.metrics.json").is_file()
        else E / f"qwen3-4b{suffix}"
    )
for label, stem in (
    ("qwen3.8-27b base (FP8)", "qwen3.8-27b-fp8"),
    ("qwen3.8-27b base (INT4 default)", "qwen3.8-27b-int4"),
    ("qwen3.8-27b-ft s1 (INT4 default)", "qwen3.8-27b-ft-int4"),
    ("qwen3.8-27b-ft s2 (INT4 default)", "qwen3.8-27b-ft-stage2-int4"),
):
    MODELS[label] = {s: E / (f"{stem}-think.preds.jsonl" if s == "pilot" else f"{stem}.{s}.preds.jsonl")
                     for s in ("pilot", "grpo_dev", "test_long", "hard_inss")}

SAMPLE_SRC = {
    "pilot": ("data/pilot/samples.jsonl",), "grpo_dev": ("data/stage_2_RL_GRPO/samples_he.jsonl", "data/stage_2_RL_GRPO/samples_fa.jsonl"),
    "test_long": ("data/test_long/samples_he.jsonl", "data/test_long/samples_fa.jsonl"),
    "hard_inss": ("data/hard_inss/pool.jsonl",),
}
EVAL_IDS = {"pilot": "data/pilot/export/pilot_all.jsonl", "grpo_dev": "data/stage_2_RL_GRPO/grpo_dev.jsonl",
           "test_long": "data/test_long/test_long.jsonl", "hard_inss": "data/hard_inss/dev.jsonl"}


def read_jsonl(p):
    return [json.loads(l) for l in open(resolve_path(p), encoding="utf-8") if l.strip()]  # preds/outputs pass through


def samples_for(set_name: str) -> list[dict]:
    pool = {s["id"]: s for f in SAMPLE_SRC[set_name] for s in read_jsonl(ROOT / f)}
    ids = [r["id"] for r in read_jsonl(ROOT / EVAL_IDS[set_name])]
    return [pool[i] for i in ids if i in pool]


def truncated_ids(path: Path) -> set[str]:
    """Doc ids in a test_long preds file whose chunked output(s) never close <think> or whose last chunk isn't
    valid JSON at the end -- the model ran out of tokens."""
    bad = set()
    for r in read_jsonl(path):
        chunks = r.get("chunks") or [r["raw"]]
        if isinstance(chunks, str):
            import ast
            chunks = ast.literal_eval(chunks)
        if any("</think>" not in c or not c.rstrip().endswith("}") for c in chunks):
            bad.add(r["id"])
    return bad


def slot_f1(samples: list[dict], preds_path: Path, keep_ids: set[str] | None = None) -> float | None:
    preds = load_preds(preds_path)
    if keep_ids is not None:
        samples = [s for s in samples if s["id"] in keep_ids]
    res = score_preds(samples, preds)
    if not res:
        return None
    return aggregate(list(res.values())).get("slot_f1")


def metrics_slot_f1(path: Path, model_id: str | None = None, *, group="all") -> float | None:
    mp = path.with_suffix(path.suffix + ".metrics.json")
    if mp.exists():
        report = json.loads(mp.read_text(encoding="utf-8")).get("report", {})
        return (report.get(group) or report.get(model_id, {}).get(group, {})).get("slot_f1")
    return None


def training_runs_table() -> str:
    """Render docs/reproduce.md's "## 3. Training runs" markdown table as HTML, so the report stays in sync with
    the single source of truth (no hand-duplicated hyperparams)."""
    text = (ROOT / "docs/reproduce.md").read_text(encoding="utf-8")
    m = re.search(r"## 3\. Training runs\n+(\|.*\n)+", text)
    if not m:
        return ""
    lines = [l for l in m.group(0).splitlines()[1:] if l.strip().startswith("|")]
    header = [c.strip() for c in lines[0].strip("|").split("|")]
    rows = []
    for l in lines[2:]:  # skip the --- separator row
        cells = [c.strip() for c in l.strip("|").split("|")]
        rows.append(cells)
    thead = "".join(f"<th>{html.escape(h)}</th>" for h in header)

    def cell(c: str) -> str:
        c = html.escape(c)
        return re.sub(r"`([^`]+)`", r"<code>\1</code>", c)

    tbody = "".join("<tr>" + "".join(f"<td>{cell(c)}</td>" for c in r) + "</tr>" for r in rows)
    return (
        "<h2 id='train-runs'>Training runs</h2>"
        "<p class=muted>Source of truth: <code>docs/reproduce.md</code> &sect;3 (regenerate this section by re-running "
        "<code>eval/build_summary.py</code> after editing that file).</p>"
        f"<table class=small><tr>{thead}</tr>{tbody}</table>")


def verifier_comparison(table: dict, path: Path = VERIFIER_RESULTS) -> str:
    if not path.is_file():
        return ""
    arms = json.loads(path.read_text(encoding="utf-8"))["end_to_end"]
    before, after = (arms[key] for key in VERIFIER_ARMS)
    if before["n"] != after["n"]:
        raise ValueError("Verifier comparison must use the same held-out documents")
    rows = []
    for key, label in VERIFIER_ARMS.items():
        arm = arms[key]
        table[label] = dict.fromkeys(SETS) | {VERIFIED_22: arm["slot_f1"]}
        cells = "".join(f"<td>{arm[metric]:.4f}</td>" for metric in ("slot_p", "slot_r", "slot_f1"))
        rows.append(f"<tr><td>{html.escape(label)}</td>{cells}</tr>")
    return (
        "<h2 id='verifier-eval'>Verifier evaluation</h2>"
        f"<p>Same {before['n']} verified INSS 3 documents and frozen OpenRouter Llama candidates in both arms. "
        "The verifier keeps accepted claims only; rejects and abstentions are dropped. "
        f"Slot-F1 change: {after['slot_f1'] - before['slot_f1']:+.4f}.</p>"
        "<table><tr><th>Model</th><th>Slot precision</th><th>Slot recall</th><th>Slot F1</th></tr>"
        + "".join(rows) + "</table>"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(ROOT / "outputs/report/pilot_compare.html"))
    a = ap.parse_args()

    cache = {s: samples_for(s) for s in ("pilot", "grpo_dev", "test_long", "hard_inss")}
    trunc_ids = truncated_ids(E / "qwen3-4b-ft-stage2-awq.test_long.preds.jsonl")
    keep70 = {s["id"] for s in cache["test_long"]} - trunc_ids
    print(f"test_long: excluding {len(trunc_ids)} truncated docs -> {len(keep70)} kept")

    archived = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    archived_cells = set()
    table = {}
    for label, by_set in MODELS.items():
        row = {}
        for s in ("pilot", "grpo_dev", "test_long", "hard_inss"):
            p = by_set.get(s)
            if not p:
                row[s] = None
                continue
            v = metrics_slot_f1(p, METRIC_MODEL_IDS.get(label))
            if v is None and p.exists():  # not pre-scored (Llama/Sonnet on most sets)
                v = slot_f1(cache[s], p)
            row[s] = v
        p = by_set.get("test_long")
        row["test_long (70, no trunc)"] = slot_f1(cache["test_long"], p, keep70) if p and p.exists() else None
        for s in (VERIFIED_22, VERIFIED_36, VERIFIED_ALL):
            p = by_set.get(s)
            row[s] = metrics_slot_f1(p) if p else None
        if (p := by_set.get(VERIFIED_36)) and row[VERIFIED_22] is None:
            row[VERIFIED_22] = metrics_slot_f1(p, group="original")
        for s, value in archived["models"].get(label, {}).items():
            if row[s] is None:
                row[s] = value
                archived_cells.add((label, s))
        table[label] = row
    verifier = verifier_comparison(table)

    def fmt(v):
        return f"{v:.3f}" if v is not None else "&ndash;"

    best = {s: max((table[l][s] for l in table if table[l][s] is not None), default=None) for s in SETS}
    rows = ""
    for label, row in table.items():
        cells = "".join(
            f"<td{' class=best' if row[s] == best[s] and row[s] is not None else ''}>{fmt(row[s])}"
            f"{'<sup>&dagger;</sup>' if (label, s) in archived_cells else ''}</td>" for s in SETS)
        rows += f"<tr><td class=g>{html.escape(label)}</td>{cells}</tr>"
        "Llama's 22-row score comes from its historical run; its 36-row score comes from a fresh run. "
    summary = (
        "<h2 id='summary'>Summary: slot-F1 per model &times; eval set</h2>"
        "<p class=muted>pilot = 298 synthetic samples (all tiers/langs); grpo_dev = 60 held-out hard docs (never trained on); "
        "test_long = 80 held-out long realistic docs, he+fa (never trained on); <b>test_long (70, no trunc)</b> = the same "
        "set minus the 10 docs where qwen3-4b-ft (s2) hit the token limit, so every model is compared on the identical 70 docs; "
        f"{HARD_INSS_LABEL} uses the 39-row Hard 2 dev split (38 prediction IDs). "
        f"{VERIFIED_22} is the original benchmark; {VERIFIED_36} is the current test split "
        "(22 originals + 14 verified repairs). "
        f"{VERIFIED_ALL} combines 61 train and 36 test rows and is not a held-out metric. "
        "Sonnet 5.5 uses historical OpenRouter results on pilot, grpo_dev, and test_long, and Copilot on the historical INSS sets. "
        "Bold/shaded = best in that column. &ndash; = no score available in the report inputs. "
        f"&dagger; = {html.escape(archived['source'])}; prediction-level analysis requires the original predictions.</p>"
        "<table><tr><th>model</th>" + "".join(f"<th>{html.escape(HARD_INSS_LABEL if s == 'hard_inss' else s)}</th>"
                                            for s in SETS) + "</tr>" + rows + "</table>")

    nav_targets = [("summary", "Summary"), ("train-runs", "Training runs"), ("", "Pilot overview"),
                   ("err-" + "qwen3.8-27b-ft-int4", "Pilot errors (27B-ft-s1)"),
                   ("err35_pilot", "Pilot errors (9B s2 vs s1)"),
                   ("grpo_dev", "grpo_dev"), ("err27_grpo_dev", "grpo_dev errors (27B-ft-s1)"),
                   ("err35_grpo_dev", "grpo_dev errors (9B s2 vs s1)"), ("test_long", "test_long"),
                   ("err27_test_long", "test_long errors (27B-ft-s1)"), ("err4b_test_long", "test_long errors (4B-ft-s2)"),
                   ("err35_test_long", "test_long errors (9B s2 vs s1)"),
                   ("hard_inss", HARD_INSS_LABEL), ("err27_hard_inss", "hard_inss errors (27B-ft-s1)"),
                   ("err4b_hard_inss", "hard_inss errors (4B-ft-s2)"), ("err35_hard_inss", "hard_inss errors (9B s2 vs s1)"),
                   ("gap27", "Strong-gap (27B wrong, Sonnet+Llama right)")]
    if verifier:
        nav_targets.insert(1, ("verifier-eval", "Verifier evaluation"))
    h = a.report if isinstance(a.report, str) else str(a.report)
    doc = Path(h).read_text(encoding="utf-8")
    if "<!--sec:err_qwen4_pilot-->" in doc:
        nav_targets.insert(1, ("err_qwen4_pilot", "Pilot errors (Qwen4-35B)"))
    new_inss = [("err4b_inss3_verified", f"{VERIFIED_22}: errors"),
                ("err4b_inss3_diagnostic", "Hard INSS 3: diagnostic errors (unverified)")]
    nav_targets[-1:-1] = [(key, title) for key, title in new_inss if f"<!--sec:{key}-->" in doc]
    nav_targets.extend((key, title) for key, title in (*QWEN4_SECTIONS, FULL_SECTION) if f"<!--sec:{key}-->" in doc)
    nav = ("<nav style='margin:8px 0'><label>Jump to: <select onchange=\"if(this.value) location.hash=this.value\">"
           + "".join(f"<option value='{html.escape(t)}'>{html.escape(n)}</option>" for t, n in nav_targets)
           + "</select></label></nav>")
    if Path(a.report).with_name("inss_synth_comparison.html").is_file():
        nav += '<p><a href="inss_synth_comparison.html">Hard INSS generation comparison: Qwen 27B vs Llama 70B</a></p>'
    nav += f'<p><a href="{VERIFIER_DATASET}">Verifier datasets (HF login required)</a></p>'
    train_runs = training_runs_table()

    doc = re.sub(r"<!--sec:top-summary-->.*?<!--/sec:top-summary-->", "", doc, flags=re.S)
    block = f"<!--sec:top-summary-->{nav}{summary}{verifier}{train_runs}{VIEWER_LINKS}<!--/sec:top-summary-->"
    m = re.search(r"</h1>", doc)
    doc = doc[:m.end()] + block + doc[m.end():] if m else block + doc
    if "td.best{" not in doc:
        doc = doc.replace("</style>", "td.best{background:#dcfce7;font-weight:600}nav select{font-size:13px;padding:2px}"
                                       "table.small{font-size:12px}table.small td,table.small th{max-width:260px}</style>")
    Path(h).write_text(doc, encoding="utf-8")
    print(f"summary -> {h}")
    for label, row in table.items():
        print(f"  {label:<32}" + " ".join(f"{s}={fmt(row[s])}" for s in SETS))


if __name__ == "__main__":
    main()
