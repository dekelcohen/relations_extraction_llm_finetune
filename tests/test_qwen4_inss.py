import json

import pytest

from eval import predict_qwen4_inss as qwen4


def eval_row(sid, *, repaired=False):
    meta = {"verification_status": "verified"}
    if repaired:
        meta["verification_method"] = qwen4.REPAIR
    return {"id": sid, "meta": meta, "text": "sample", "prompt": [], "gt": '{"records":[]}',
            "decoys": "[]", "slot_types": "{}"}


def test_resume_preserves_cached_predictions_and_legacy_row_weighting(tmp_path, monkeypatch):
    gold = tmp_path / "gold.jsonl"
    rows = [eval_row("fresh") | {"text": "first"}, eval_row("cached"), eval_row("fresh")]
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    output = tmp_path / "preds.jsonl"
    cached = {"id": "cached", "model": qwen4.MODEL, "raw": '{"records":[]}'}
    output.with_suffix(".partial.jsonl").write_text(json.dumps(cached) + "\n", encoding="utf-8")
    monkeypatch.setitem(qwen4.SETS, "hard_inss", (gold, 3, 2))
    monkeypatch.setattr(qwen4, "prediction_path", lambda *_: output)
    monkeypatch.setattr(qwen4, "predict", lambda row, key, model: cached | {"id": row["id"], "raw": row["text"]})

    qwen4.run("hard_inss", "unused", 1)

    preds = qwen4.read_jsonl(str(output))
    assert preds == [cached, cached | {"id": "fresh", "raw": "sample"}]
    assert not output.with_suffix(".partial.jsonl").exists()
    report = json.loads(output.with_suffix(".jsonl.metrics.json").read_text())["report"]
    assert (report["all"]["n"], report["unique_ids"]["n"]) == (3, 2)


def test_fixed_cohorts_reject_old_unverified_rows():
    original = [eval_row(f"original-{i}") for i in range(22)]
    repaired = [eval_row(f"repaired-{i}", repaired=True) for i in range(14)]
    assert qwen4.cohort_rows(repaired + original) == (original, repaired)
    repaired[0]["meta"]["verification_status"] = "distance_only_reject"
    with pytest.raises(ValueError, match="only verified"):
        qwen4.cohort_rows(repaired + original)


def test_full_verified_scores_union_and_reuses_matching_test_predictions(tmp_path, monkeypatch):
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    train = [eval_row(f"train-{i}") for i in range(61)]
    test = [eval_row(f"test-{i}", repaired=i >= 22) for i in range(36)]
    train_file, test_file = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    write_rows(train_file, train)
    write_rows(test_file, test)
    monkeypatch.setattr(qwen4, "TRAIN_PATH", train_file)
    monkeypatch.setitem(qwen4.SETS, "inss3-fixed", (test_file, 36, 36))
    monkeypatch.setattr(qwen4, "prediction_path", lambda name, model: tmp_path / f"{name}.jsonl")
    model = qwen4.LLAMA_MODEL

    def predict(row, key, model):
        assert row["id"].startswith("train-")
        return {"id": row["id"], "model": model, "raw": '{"records":[]}'}

    cached = [{"id": row["id"], "model": model, "raw": '{"records":[]}\n'} for row in test]
    write_rows(qwen4.prediction_path("inss3-fixed", model), cached)
    monkeypatch.setattr(qwen4, "predict", predict)
    qwen4.run(qwen4.ALL_SET, "unused", 1, model)
    output = qwen4.prediction_path(qwen4.ALL_SET, model)
    preds = qwen4.read_jsonl(str(output))
    assert len(preds) == 97 and {r["id"] for r in preds} == {r["id"] for r in train + test}
    assert preds[:36] == cached
    report = json.loads(output.with_suffix(".jsonl.metrics.json").read_text())["report"]
    assert [report[group]["n"] for group in ("all", "train", "test")] == [97, 61, 36]


@pytest.mark.parametrize(("model_id", "budget"), [(qwen4.DEEPSEEK_MODEL, 16384), (qwen4.QWEN27_MODEL, 12288)])
def test_reasoning_models_use_explicit_completion_budgets(monkeypatch, model_id, budget):
    def extract(messages, key, *, model, max_tokens, reasoning_effort):
        assert (model, max_tokens, reasoning_effort) == (model_id, budget, "medium")
        return '{"records":[]}'

    monkeypatch.setattr(qwen4, "extract", extract)
    result = qwen4.predict(eval_row("test"), "unused", model_id)
    assert result["model"] == model_id
