"""Verifier CLI: export SFT data, score+calibrate on dev, evaluate on test vs no-verifier baseline.

  python eval/verifier_eval.py export-sft --train train.jsonl [--out data/verification/sft_train.jsonl] [--with-reason]
  python eval/verifier_eval.py run --backend qwen [--model Qwen/Qwen3-4B] [--adapter outputs/verifier-sft] \
      --dev dev.jsonl --test test.jsonl --out outputs/verifier_eval [--target-precision .9 --target-npv .9 --with-reason]
  python eval/verifier_eval.py run --backend encoder --model outputs/verifier-encoder --dev ... --test ...
Calibration (low/high band + Platt) is fit on dev only, then frozen for test. Verdict true/false/maybe(abstain).
Writes report.json, calibration.json, all_candidates.jsonl (every candidate + verdict/reason), accepted.jsonl.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from re_synth import verifier_model as vm  # noqa: E402

log = logging.getLogger("verifier_eval")


def make_scorer(args):
    """Build scorer from CLI args. Args: args with backend ('qwen'|'encoder'), model, adapter, max_length.
    Returns callable rows -> scores."""
    if args.backend == "qwen":
        return vm.QwenVerifier(args.model, args.adapter, args.max_length)
    return vm.EncoderVerifier(args.model, min(args.max_length, 512))


def run(args, scorer=None) -> dict:
    """Fit calibration on dev, score test, and write reports and candidate verdicts.
    For a complete frozen test run, optionally reconstruct and score filtered records.

    Args:
        args: CLI namespace with split paths, model options, and target thresholds.
        scorer: Optional callable returning one score per candidate.
    """
    dev, test = vm.read_rows(args.dev), vm.read_rows(args.test)
    dev_docs = {r.get("family") or r.get("document_id") or r["id"] for r in dev}
    test_docs = {r.get("family") or r.get("document_id") or r["id"] for r in test}
    if dev_docs & test_docs:
        raise ValueError("Dev and test share document families; fit calibration on a disjoint split")
    dres = [r for r in dev if r.get("label") is not None]
    if len({r["label"] for r in dres}) != 2:
        raise ValueError("Dev calibration requires resolved examples of both classes")
    scorer = scorer or make_scorer(args)
    log.info("scoring dev=%d test=%d", len(dres), len(test))
    cal = vm.calibrate(scorer(dres), [bool(r["label"]) for r in dres], args.target_precision, args.target_npv)
    start = time.perf_counter()
    ts = scorer(test)
    seconds = time.perf_counter() - start
    reasons = None
    if args.with_reason and hasattr(scorer, "explain"):  # encoder has no rationale; reasons stay None
        reasons = scorer.explain(test, [cal.verdict(s) for s in ts])
    allc = vm.annotate_rows(test, ts, cal, reasons)
    accepted = vm.filter_rows(allc)
    report = {"calibration": cal.to_dict(), "n_candidates": len(allc), "n_accepted": len(accepted),
              "test_scoring_seconds": seconds, "test_scoring_ms_per_candidate": 1000 * seconds / len(test) if test else 0,
              **vm.evaluate(test, ts, cal)}
    if args.end_to_end:
        from re_synth.verification import score_extractions

        manifest_path = Path(args.test).with_suffix(".manifest.json")
        frozen = json.loads(manifest_path.read_text(encoding="utf-8"))
        report["end_to_end"] = score_extractions(frozen["source"], frozen["predictions"], allc)
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    with open(os.path.join(args.out, "calibration.json"), "w", encoding="utf-8") as f:
        json.dump(cal.to_dict(), f)
    for name, rs in (("all_candidates.jsonl", allc), ("accepted.jsonl", accepted)):
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    log.info("no_verifier=%s verifier=%s coverage=%.3f pr_auc=%.3f", report["no_verifier"], report["verifier"],
             report["coverage"], report["pr_auc"])
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export-sft")
    e.add_argument("--train", required=True)
    e.add_argument("--out", default=vm.SFT_DIR + "/sft_train.jsonl")
    e.add_argument("--with-reason", dest="with_reason", action="store_true",
                   help="append '\\nReason: <row.reason>' after the class word in the SFT target")
    r = sub.add_parser("run")
    r.add_argument("--backend", choices=["qwen", "encoder"], default="qwen")
    r.add_argument("--model", default=vm.DEFAULT_QWEN)
    r.add_argument("--adapter", default=None)
    r.add_argument("--dev", required=True)
    r.add_argument("--test", required=True)
    r.add_argument("--out", default="outputs/verifier_eval")
    r.add_argument("--target-precision", dest="target_precision", type=float, default=0.9)
    r.add_argument("--target-npv", dest="target_npv", type=float, default=0.9)
    r.add_argument("--with-reason", dest="with_reason", action="store_true",
                   help="qwen only: generate a short source-grounded reason after the verdict")
    r.add_argument("--max-length", dest="max_length", type=int, default=8192)
    r.add_argument("--end-to-end", action="store_true", help="score source slot/record F1 using the frozen test manifest")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "export-sft":
        log.info("wrote %d rows", vm.export_sft(vm.read_rows(args.train), args.out, args.with_reason))
    else:
        run(args)


if __name__ == "__main__":
    main()
