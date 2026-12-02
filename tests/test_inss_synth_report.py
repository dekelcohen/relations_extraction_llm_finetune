import json

import pytest

from scripts.build_inss_synth_report import candidate, collect, render


def test_candidate_distinguishes_gold_presence_from_blind_score():
    actual = candidate({
        "status": "judge_fail", "blind_f1": 0.6,
        "output": {"text": "Sara lives in Tehran.", "records": [
            {"main_entity": "Sara", "loc_now": "Tehran", "loc_was": "Shiraz", "loc_future": None},
        ]},
    })
    assert (actual["verbatim_spans"], actual["gold_spans"], actual["blind_f1"]) == (2, 3, 0.6)


def test_report_requires_complete_matched_attempts_and_reports_rejects(tmp_path):
    def write(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    plan = [{"id": f"case-{i}", "schema_id": "person_affiliation"} for i in range(50)]
    for arm in ("qwen", "llama"):
        root = tmp_path / arm
        root.mkdir()
        write(root / "plan.jsonl", plan)
        write(root / "ledger.jsonl", [{"id": r["id"], "kind": "gen_calls"} for r in plan])
        write(root / "attempts.jsonl", [{"id": r["id"], "status": "prog_fail", "issues": ["no_json"]} for r in plan])
    page = render(collect(tmp_path))
    assert page.count("<td>no_json</td><td>50</td>") == 2
    assert 'href="pilot_compare.html"' in page
    (tmp_path / "qwen" / "ledger.jsonl").unlink()
    pending = render(collect(tmp_path, allow_incomplete=True))
    assert "<td>Pending</td>" in pending
    assert pending.count("<td>no_json</td><td>50</td>") == 1
    write(tmp_path / "llama" / "ledger.jsonl", [])
    with pytest.raises(ValueError, match="exactly one generation call per spec"):
        collect(tmp_path, allow_incomplete=True)
