import json

import pytest

from eval.predict_inss_sonnet import assistant_text
from scripts import prepare_report_inputs


def test_prepare_report_inputs_restores_only_missing_files(tmp_path, monkeypatch):
    root = tmp_path / "checkout"
    first, *missing = prepare_report_inputs.GOLD_FILES
    existing = root / first
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b"existing")
    cache = tmp_path / "cached"
    cache.write_bytes(b"pinned")
    requested = []

    def resolve(path):
        requested.append(path.relative_to(root).as_posix())
        return cache

    monkeypatch.setattr(prepare_report_inputs, "ROOT", root)
    monkeypatch.setattr(prepare_report_inputs, "resolve_path", resolve)
    monkeypatch.delenv("RE_DATA_SOURCE", raising=False)
    prepare_report_inputs.main()
    assert requested == missing
    assert existing.read_bytes() == b"existing"
    assert all((root / path).read_bytes() == b"pinned" for path in missing)


def test_prepare_report_inputs_stays_offline_when_requested(tmp_path, monkeypatch):
    monkeypatch.setattr(prepare_report_inputs, "ROOT", tmp_path)
    monkeypatch.setenv("RE_DATA_SOURCE", "local")
    with pytest.raises(SystemExit, match="Missing report input"):
        prepare_report_inputs.main()


def test_any_full_verified_baseline_requires_full_gold(tmp_path, monkeypatch):
    manifest = tmp_path / prepare_report_inputs.VERIFIED_VIEW
    manifest.parent.mkdir(parents=True)
    preds = "llama.preds.jsonl"
    (tmp_path / preds).touch()
    gold = "data/inss_hard_3_verified/test.jsonl"
    manifest.write_text(json.dumps({"eval_rows": gold, "preds": {"Llama": preds}}))
    monkeypatch.setattr(prepare_report_inputs, "ROOT", tmp_path)
    monkeypatch.setattr(prepare_report_inputs, "GOLD_FILES", ())
    monkeypatch.setenv("RE_DATA_SOURCE", "local")
    with pytest.raises(SystemExit, match=gold):
        prepare_report_inputs.main()


def test_assistant_text_extracts_unwrapped_message():
    message = json.dumps({"records": [{"entity": "long text " * 20}]})
    stdout = "\n".join(json.dumps(event) for event in (
        {"type": "user.message", "data": {"content": "not the prediction"}},
        {"type": "assistant.message", "data": {"content": message}},
        {"type": "result", "exitCode": 0},
    ))
    assert assistant_text(stdout) == message
