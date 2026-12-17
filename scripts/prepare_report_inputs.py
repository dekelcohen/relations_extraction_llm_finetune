"""Restore only the private, pinned gold files needed to rebuild the report."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from train.hf_data import DataSourceError, resolve_path  # noqa: E402

GOLD_FILES = (
    "data/hard_inss/pool.jsonl",
    "data/hard_inss/dev.jsonl",
    "data/hard_inss3_distance_mix/test.jsonl",
)


def main() -> None:
    gold_files = GOLD_FILES
    if (ROOT / "outputs/eval/qwen4-35b-a3b.inss3-fixed.preds.jsonl").is_file():
        gold_files += ("data/inss_hard_3_verified/test.jsonl",)
    for relative in gold_files:
        target = ROOT / relative
        if target.is_file():
            continue
        if os.environ.get("RE_DATA_SOURCE") == "local":
            raise SystemExit(f"Missing report input: {relative}. Unset RE_DATA_SOURCE to fetch it from the pinned HF dataset.")
        try:
            cached = Path(resolve_path(target))
            if not cached.is_file() or cached == target:
                raise DataSourceError(f"No downloadable dataset file for {relative}")
        except DataSourceError as exc:
            raise SystemExit(f"{exc}\nReport rebuild requires read access to the private dataset; run `hf auth login`.") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, target)
        print(f"Restored {relative}")


if __name__ == "__main__":
    main()
