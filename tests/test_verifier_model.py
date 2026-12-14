import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "eval"))

from re_synth import verifier_model as vm  # noqa: E402
import verifier_eval  # noqa: E402


def _row(i, label, kind="relation"):
    return {"id": str(i), "document_id": "d", "text": "Doc text", "lang": "pt", "kind": kind, "entity": "E",
            "entity_type": "PER", "slot": "s", "value": "v", "value_type": "str", "label": label,
            "reason": "SECRET_REASON"}


def test_prompt_has_no_label_or_reason():
    s = json.dumps(vm.build_messages(_row(1, True)))
    assert "SECRET_REASON" not in s and "Doc text" in s and "slot=s" in s


def test_context_keeps_distant_candidate_mentions_without_gold_offsets():
    r = _row(1, True) | {"entity": "early entity", "value": "distant slot",
                         "text": "heading\n" + "x " * 90 + "early entity" + " z" * 300 + " distant slot",
                         "evidence": {"entity": [0, 9]}}
    excerpt = vm.context_text(r, 160)
    assert len(excerpt) <= 160
    assert excerpt.startswith("heading")
    assert "early entity" in excerpt and "distant slot" in excerpt


def test_export_sft_skips_unresolved(tmp_path):
    p = tmp_path / "o.jsonl"
    assert vm.export_sft([_row(1, True), _row(2, False), _row(3, None)], str(p)) == 2
    last = [json.loads(l)["messages"][-1]["content"] for l in p.read_text().splitlines()]
    assert last == ["true", "false"]


def test_export_sft_with_reason_keeps_class_prefix(tmp_path):
    p = tmp_path / "o.jsonl"
    vm.export_sft([_row(1, True)], str(p), with_reason=True)
    ans = json.loads(p.read_text())["messages"][-1]["content"]
    assert ans.startswith("true\nReason: ") and "SECRET_REASON" in ans
    assert "SECRET_REASON" not in json.dumps(vm.build_messages(_row(1, True)))


def test_band_abstains_and_calibration_metrics():
    # overlap in the middle: scores 0..1 ambiguous
    sc = [-3, -2, -1, 0.5, -0.5, 1, 2, 3]
    y = [False, False, False, False, True, True, True, True]
    cal = vm.calibrate(sc, y, target_precision=1.0, target_npv=1.0)
    assert cal.low < cal.high
    assert cal.verdict(3) == "true" and cal.verdict(-3) == "false" and cal.verdict((cal.low + cal.high) / 2) == "maybe"
    rows = [_row(i, v) for i, v in enumerate(y)]
    rep = vm.evaluate(rows, sc, cal)
    assert rep["verifier"]["precision"] == 1.0 and rep["false_npv"] == 1.0
    assert 0 < rep["coverage"] < 1 and abs(rep["coverage"] + rep["abstention"] - 1) < 1e-9
    assert vm.pr_auc(sc, y) < 1.0 and 0 <= rep["ece"] <= 1 and rep["brier"] < 0.25


def test_pr_auc_imperfect():
    assert vm.pr_auc([3, 2, 1], [False, True, True]) < 1.0


def test_tied_pr_auc_and_unattainable_thresholds():
    assert vm.pr_auc([1, 1], [True, False]) == vm.pr_auc([1, 1], [False, True]) == 0.5
    cal = vm.calibrate([0, 0], [False, True], target_precision=1.0, target_npv=1.0)
    assert cal.verdict(100) == cal.verdict(-100) == "maybe"


def test_calibration_and_eval_improves_precision():
    rows = [_row(i, i % 2 == 0) for i in range(10)] + [_row(99, None)]
    scores = [3.0 if i % 2 == 0 else -3.0 for i in range(10)] + [5.0]
    cal = vm.calibrate(scores[:10], [r["label"] for r in rows[:10]], 1.0, 1.0)
    rep = vm.evaluate(rows, scores, cal)
    assert rep["unresolved"] == 1
    assert rep["verifier"]["precision"] == 1.0 > rep["no_verifier"]["precision"]
    assert rep["no_verifier"]["recall"] == 1.0
    assert cal.prob(3.0) > 0.5 > cal.prob(-3.0)


def test_run_with_mock_scorer(tmp_path):
    rows = [_row(i, i % 2 == 0) for i in range(8)]
    for n in ("dev", "test"):
        (tmp_path / f"{n}.jsonl").write_text("\n".join(json.dumps(r | {"document_id": n}) for r in rows))
    args = argparse.Namespace(dev=str(tmp_path / "dev.jsonl"), test=str(tmp_path / "test.jsonl"),
                              out=str(tmp_path / "out"), target_precision=0.9, target_npv=0.9, with_reason=True,
                              end_to_end=False)

    class Mock:
        def __call__(self, rs):
            return [1.0 if r["label"] else -1.0 for r in rs]

        def explain(self, rs, verdicts):
            return [f'"Doc text" -> {v}' for v in verdicts]

    rep = verifier_eval.run(args, scorer=Mock())
    assert rep["verifier"]["f1"] == 1.0 and rep["n_candidates"] == 8
    out = tmp_path / "out"
    allc = [json.loads(l) for l in (out / "all_candidates.jsonl").read_text().splitlines()]
    assert len(allc) == 8 and len((out / "accepted.jsonl").read_text().splitlines()) == 4
    assert allc[0]["verifier_reason"].startswith('"Doc text"')

    args.with_reason = True  # scorer without explain (encoder-like): no rationale
    verifier_eval.run(args, scorer=lambda rs: [1.0 if r["label"] else -1.0 for r in rs])
    assert json.loads((out / "all_candidates.jsonl").read_text().splitlines()[0])["verifier_reason"] is None
