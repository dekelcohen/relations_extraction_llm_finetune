"""Use the same INSS 3 prediction manifests for the viewer and report."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

VIEWS = (
    ("verified", "hard_inss3_verified_test", "22 verified test documents"),
    ("diagnostic", "hard_inss3_distance_diagnostic", "15 distance-only diagnostics; unverified labels"),
)
FOCUS_MODELS = ("Qwen3-4B stage 2 + INSS 3", "Qwen3-4B base")


def load_view(dataset: str) -> dict:
    return json.loads((ROOT / "data" / dataset / "viewer_sources.json").read_text(encoding="utf-8"))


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


if __name__ == "__main__":
    main()
