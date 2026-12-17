"""Use the same INSS 3 prediction manifests for the viewer and report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIEWS = (
    ("verified", "hard_inss3_verified_test", "22 original verified test documents"),
    ("diagnostic", "hard_inss3_distance_diagnostic", "15 distance-only diagnostics; unverified labels"),
)
FULL_VIEW = "inss_hard_3_verified"
VERIFIED_22 = "INSS 3 verified (22)"
VERIFIED_36 = "INSS 3 verified (36)"
FOCUS_MODELS = ("Qwen3-4B stage 2 + INSS 3", "Qwen3-4B base")
QWEN4_SECTIONS = (
    ("err_qwen4_hard_inss", "Hard INSS errors (Qwen4-35B)"),
    ("err_qwen4_inss3_original", f"{VERIFIED_22}: errors (Qwen4-35B)"),
)
FULL_SECTION = ("err_inss3_verified_36", f"{VERIFIED_36}: OpenRouter errors")


def load_view(dataset: str) -> dict:
    return json.loads((ROOT / "data" / dataset / "viewer_sources.json").read_text(encoding="utf-8"))


def append_qwen4(report: Path, viewer_url: str) -> None:
    from eval.append_errors import main as append_errors
    from eval.predict_qwen4_inss import LABEL, SETS, prediction_path

    legacy_preds = load_view("hard_inss")["preds"]
    cases = (
        ("hard_inss", "hard_inss", "39 legacy rows, 38 prediction IDs (last row per ID)", None,
         {label: legacy_preds[label] for label in ("llama-3.3-70b", "Sonnet 5.5", "GLM-5.3 (OpenRouter)")}),
        ("inss3-fixed", FULL_VIEW, "22 unchanged original documents", "",
         load_view("hard_inss3_verified_test")["preds"]),
    )
    for (section, title), (name, dataset, description, method, refs) in zip(QWEN4_SECTIONS, cases):
        path = prediction_path(name)
        if not path.is_file():
            continue
        args = [
            "--report", str(report), "--id", section, "--title", f"{title} — {description}",
            "--rows", str(ROOT / SETS[name][0]), "--lenient-scores", "--em", LABEL,
            "--model", f"{LABEL}={path}", "--viewer_url", viewer_url, "--viewer_dataset", dataset,
        ]
        if method is not None:
            args.extend(("--verification-method", method))
        for label, ref in refs.items():
            args.extend(("--model", f"{label}={ROOT / ref}", "--ref", label))
        append_errors(args)


def append_full_verified(report: Path, viewer_url: str) -> None:
    from eval.append_errors import main as append_errors

    view = load_view(FULL_VIEW)
    models = {label: ROOT / path for label, path in view["preds"].items() if (ROOT / path).is_file()}
    if not models:
        return
    focus = next(iter(models))
    section, title = FULL_SECTION
    args = [
        "--report", str(report), "--id", section, "--title", title,
        "--rows", str(ROOT / view["eval_rows"]), "--lenient-scores", "--em", focus,
        "--model", f"{focus}={models.pop(focus)}", "--viewer_url", viewer_url, "--viewer_dataset", FULL_VIEW,
    ]
    for label, path in models.items():
        args.extend(("--model", f"{label}={path}", "--ref", label))
    append_errors(args)


def main() -> None:
    from eval.append_errors import main as append_errors

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", type=Path, required=True)
    p.add_argument("--viewer-url", required=True)
    a = p.parse_args()
    report = a.report.read_text(encoding="utf-8")
    after = next((name for name in ("err35_hard_inss", "err4b_hard_inss", "err27_hard_inss", "hard_inss")
                  if f"<!--/sec:{name}-->" in report), "hard_inss")
    for subset, dataset, description in VIEWS:
        view = load_view(dataset)
        models = {label: ROOT / path for label, path in view["preds"].items() if (ROOT / path).is_file()}
        if not models:
            continue
        focus = next((label for label in FOCUS_MODELS if label in models), next(iter(models)))
        section = f"err4b_inss3_{subset}"
        args = [
            "--report", str(a.report), "--id", section, "--after", after,
            "--title", f"Hard INSS 3: Error Analysis ({description})",
            "--rows", str(ROOT / view["eval_rows"]), "--verification-status", view["verification_status"],
            "--lenient-scores", "--em", focus, "--model", f"{focus}={models.pop(focus)}",
            "--viewer_url", a.viewer_url, "--viewer_dataset", dataset,
        ]
        for label, path in models.items():
            args.extend(("--model", f"{label}={path}", "--ref", label))
        append_errors(args)
        after = section
    append_qwen4(a.report, a.viewer_url)
    append_full_verified(a.report, a.viewer_url)


if __name__ == "__main__":
    main()
