import argparse
import copy
import importlib.util
import json
import sys
from pathlib import Path

from re_synth import inss_multi as M
from re_synth.schemas import INSS_V3_SCHEMAS, SCHEMAS, schema_of
from re_synth.score import slot_types_for
from scripts.build_hard_inss_distance_mix import DISTANCE_ISSUES, build, read, repair_doc

ROOT = Path(__file__).resolve().parent.parent
spec_ = importlib.util.spec_from_file_location("b3", ROOT / "scripts" / "build_hard_inss3.py")
B3 = importlib.util.module_from_spec(spec_)
sys.modules["b3"] = B3
spec_.loader.exec_module(B3)


def test_schemas_isolated_and_resolvable():
    assert not set(INSS_V3_SCHEMAS) & set(SCHEMAS)
    s = schema_of({"schema_id": "person_affiliation"})
    assert {"employed_by_org", "employed_by_state", "loc_was", "loc_now", "loc_future"} <= {x.name for x in s.slots}
    assert slot_types_for("supply_relation")["supplier_org"] == "org"


def test_plan_split_deterministic_and_varied():
    p = M.plan(100)
    assert p == M.plan(100)
    assert abs(sum(s["split"] == "eval" for s in p) - 30) <= 1
    assert len({s["dup_key"] for s in p}) == 100
    assert {s["schema_id"] for s in p} == set(INSS_V3_SCHEMAS)


def _good(tmp_spec):
    return B3.mock_generate(tmp_spec)


def test_check_doc_accepts_mock_and_rejects_defects():
    spec = M.plan(10)[0]
    o = _good(spec)
    assert M.check_doc(spec, o) == []
    bad = copy.deepcopy(o)
    bad["records"][1]["loc_now"] = "جایی که در متن نیست"
    assert any("not_in_text" in i for i in M.check_doc(spec, bad))
    bad = copy.deepcopy(o)
    bad["text"] += " " + M.SEEDS["real_people"][0]
    assert "real_person_name" in M.check_doc(spec, bad)
    bad = copy.deepcopy(o)
    for r in bad["records"]:
        r["loc_future"] = None
    assert "few_loc_future" in M.check_doc(spec, bad)


def test_novelty_flags_copy_only():
    a, b = _good(M.plan(10)[0])["text"], _good(M.plan(10)[1])["text"]
    corpus = {"x": M.shingles(a)}
    assert M.novelty_issues(a, corpus) and not M.novelty_issues(b, corpus)


def test_distance_repair_only_inserts_and_keeps_gold():
    spec = next(s for s in M.plan(10) if s["schema_id"] == "person_affiliation")
    output = _good(spec)
    parts = output["text"].split("\n\n")
    parts[2] = parts[2][:500]
    parts.insert(3, parts.pop(-2))
    output["text"] = "\n\n".join(parts) + "\n\n" + " بازخوانی" * 460
    issues = set(M.check_doc(spec, output))
    assert issues and issues <= DISTANCE_ISSUES

    repaired, issues = repair_doc(spec, output, spec["id"], {})
    assert not issues and not M.check_doc(spec, repaired)
    assert {k: v for k, v in repaired.items() if k != "text"} == {k: v for k, v in output.items() if k != "text"}
    remaining = iter(repaired["text"])
    assert all(c in remaining for c in output["text"])
    assert len(repaired["text"]) > len(output["text"])

    broken = {**output, "records": []}
    assert repair_doc(spec, broken, spec["id"], {}) == (None, ["no_json"])


def test_inss3_cli_judge_default_rejects_point_eight_nine(monkeypatch, tmp_path):
    def check_gate(args):
        spec = M.plan(1)[0]
        monkeypatch.setattr(B3, "sample_f1", lambda _: 0.8999)
        assert B3.judge_doc(spec, _good(spec), args)["status"] == "judge_fail"
        monkeypatch.setattr(B3, "sample_f1", lambda _: 0.900)
        assert B3.judge_doc(spec, _good(spec), args)["status"] == "ok"

    monkeypatch.setattr(B3, "cmd_run", check_gate)
    monkeypatch.setattr(sys, "argv", ["build_hard_inss3.py", "run", "--mock", "--out", str(tmp_path)])
    B3.main()


def test_distance_mix_marks_selected_rows_without_changing_eval(tmp_path):
    a, b, c, d = M.plan(10)[:4]
    a["split"], b["split"], c["split"] = "train", "train", "eval"
    a_doc, b_doc, c_doc, d_doc = map(_good, (a, b, c, d))
    train = {"id": a["id"], "text": a_doc["text"], "meta": {"tier": "unknown"}}
    evaluation = {"id": c["id"], "text": c_doc["text"], "meta": {"tier": "unknown"}}

    def failed(s, n, doc, *issues):
        return {"id": s["id"], "attempt": n, "output": doc, "status": "prog_fail", "issues": issues}

    attempts = [
        failed(b, 0, c_doc, "few_far_employer"),  # Eval text under a train ID.
        failed(b, 1, b_doc, "few_far_employer", "length:4210"),
        failed(b, 2, b_doc, "few_far_employer"),
        failed(b, 3, d_doc, "few_far_employer"),
        failed(a, 0, a_doc, "few_far_employer"),  # Already in verified train.
        failed(c, 0, b_doc, "few_far_employer"),
    ]
    for name, rows in {"plan": [a, b, c], "attempts": attempts, "train": [train], "eval": [evaluation]}.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    out = tmp_path / "mix"
    assert build(tmp_path, out, holdout_counts={}) == (1, 1, 1, 0)
    verified, reject = read(out / "train.jsonl")
    assert verified["meta"]["verification_status"] == "verified"
    assert reject["id"] == f"{b['id']}-a2"
    expected = {"verification_status": "distance_only_reject", "source_id": b["id"],
                "source_attempt": 2, "rejection_reasons": ["few_far_employer"]}
    assert {k: reject["meta"][k] for k in expected} == expected
    assert reject["prompt"] and read(tmp_path / "eval.jsonl") == [evaluation]
    assert build(tmp_path, out, holdout_counts={b["schema_id"]: 1}) == (1, 0, 1, 1)
    assert read(out / "train.jsonl") == [verified]
    original_test, supplemental = read(out / "test.jsonl")
    assert original_test["id"] == evaluation["id"] and original_test["text"] == evaluation["text"]
    assert original_test["meta"]["verification_status"] == "verified"
    assert supplemental == reject


def test_corpus_covers_pool_and_all_hard_inss_files(tmp_path):
    d = tmp_path / "hard_inss"
    d.mkdir()
    long_text = "מילה " * 80
    for name in ("pool.jsonl", "cand_x.jsonl", "train.jsonl"):
        (d / name).write_text(json.dumps({"id": name, "text": long_text + name}) + "\n", encoding="utf-8")
    c = B3.corpus_of_existing(tmp_path)
    assert {k.split(":")[0] for k in c} == {"pool.jsonl", "cand_x.jsonl", "train.jsonl"}


def test_real_names_only_as_source_referenced_lines():
    spec = M.plan(10)[0]
    o = _good(spec)
    name = M.SEEDS["references"][0]["names"][0]
    ok = copy.deepcopy(o)
    ok["text"] += f"\nمطالعه بیشتر: {name}، {M.SEEDS['references'][0]['fact']} — iranintl.com\n"
    assert "real_name_without_source" not in M.check_doc(spec, ok)
    bad = copy.deepcopy(o)
    bad["text"] += f"\n{name} در تهران مشغول به کار است.\n"
    assert "real_name_without_source" in M.check_doc(spec, bad)
    gold = copy.deepcopy(ok)
    gold["records"][0]["main_entity"] = name
    assert "real_name_in_gold" in M.check_doc(spec, gold)


def test_email_meta_and_far_title_required():
    spec = M.plan(10)[0]
    o = _good(spec)
    bad = copy.deepcopy(o)
    bad["email_meta"]["from"]["dept"] = "واحد ناموجود"
    assert "from_dept_not_in_header" in M.check_doc(spec, bad)
    bad = copy.deepcopy(o)
    del bad["email_meta"]
    assert "no_email_meta" in M.check_doc(spec, bad)
    bad = copy.deepcopy(o)  # title right next to the entity name -> not long-distance
    r = bad["records"][0]
    bad["text"] += f"\n{r['main_entity']} {r['role']}\n" + f"\n{bad['records'][1]['main_entity']} {bad['records'][1]['role']}\n"
    bad["text"] = bad["text"].replace(r["main_entity"] + "\n", r["main_entity"] + " " + r["role"] + "\n")
    assert M.check_doc(spec, bad) != []


def test_role_repeated_near_fact_mention_is_not_far():
    spec = next(s for s in M.plan(10) if s["schema_id"] == "person_affiliation")
    o = _good(spec)
    assert "few_far_role" not in M.check_doc(spec, o)
    bad = copy.deepcopy(o)
    for r in bad["records"][:2]:  # signature-style repeat right before the later fact sentence
        bad["text"] = bad["text"].replace(f"{r['main_entity']} اکنون", f"{r['role']}\n\n{r['main_entity']} اکنون")
    assert "few_far_role" in M.check_doc(spec, bad)

def test_provider_errors_are_recorded_counted_and_recovered(tmp_path, monkeypatch):
    out = tmp_path / "o"
    a = argparse.Namespace(out=str(out), n=2, seed=1, limit=0, ids=None, model="m", judge="j",
                           reasoning_effort="medium", workers=1, min_f1=0.7, max_attempts=1, max_judge_calls=200,
                           max_gen_calls=5, confirm_live=True, mock=False)
    B3.cmd_plan(a)
    good = json.dumps(B3.mock_generate(M.plan(2, 1)[0]), ensure_ascii=False)
    calls = {"n": 0}

    def fake_chat(messages, model, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("boom")  # provider failure on first generation
        if model == "j":
            raise RuntimeError("judge boom") if calls["n"] == 3 else RuntimeError("never")
        return good

    monkeypatch.setattr(B3, "chat", fake_chat)
    B3.cmd_run(argparse.Namespace(**{**vars(a), "limit": 1}))
    rows = B3.read(out / "attempts.jsonl")
    assert rows[0]["status"] == "provider_error"
    assert B3.ledger(out)["gen_calls"] == 1  # the failed call still counted
    B3.cmd_run(argparse.Namespace(**{**vars(a), "limit": 1}))  # retry regenerates; judge fails -> judge_error, still counted
    assert B3.read(out / "attempts.jsonl")[-1]["status"] == "judge_error"
    led = B3.ledger(out)
    assert led["gen_calls"] == 2 and led["judge_calls"] == 1
    n_gen = led["gen_calls"]
    B3.cmd_run(argparse.Namespace(**{**vars(a), "limit": 1}))  # recovery re-judges without regenerating
    assert B3.ledger(out)["gen_calls"] == n_gen and B3.ledger(out)["judge_calls"] == 2


def test_judge_budget_cap(tmp_path):
    state = {"gen_calls": 0, "judge_calls": 0}
    assert B3.reserve(tmp_path, "judge_calls", "x", state, 1)
    assert not B3.reserve(tmp_path, "judge_calls", "y", state, 1)
    assert B3.ledger(tmp_path)["judge_calls"] == 1


def test_pregenerated_candidate_uses_the_same_gold_validation(tmp_path, monkeypatch):
    a = argparse.Namespace(mock=False, max_attempts=1, max_gen_calls=1, max_judge_calls=1,
                           model="external",
                           generation_responses={"case": '{"text": "short", "records": [{"main_entity": "Sara"}]}'})
    spec = {**M.plan(1)[0], "id": "case"}
    monkeypatch.setattr(B3, "chat", lambda *args, **kwargs: pytest.fail("unexpected provider call"))
    B3.run_one(spec, a, tmp_path, {}, B3.ledger(tmp_path))
    [attempt] = B3.read(tmp_path / "attempts.jsonl")
    assert attempt["status"] == "prog_fail"
    assert "length:5" in attempt["issues"]


def test_pilot_resumable_and_budget(tmp_path):
    out = tmp_path / "o"
    a = type("A", (), dict(out=str(out), n=6, seed=1, limit=0, ids=None, model="m", judge="j", reasoning_effort="medium",
                           workers=1, min_f1=0.7, max_attempts=1, max_judge_calls=200, confirm_live=False, mock=True))()
    B3.cmd_plan(a)
    B3.cmd_run(a)
    n1 = len(B3.read(out / "attempts.jsonl"))
    B3.cmd_run(a)  # resume: nothing new
    assert n1 == 6 and len(B3.read(out / "attempts.jsonl")) == 6
    B3.cmd_export(a)
    rows = B3.read(out / "train.jsonl") + B3.read(out / "eval.jsonl")
    assert len(rows) == 6 and json.loads(rows[0]["gt"])["records"]


def test_rejudge_row_overrides_acceptance():
    ok = {"id": "x", "status": "ok", "judge": "terra"}
    assert B3.accepted([ok]) == {"x": ok}
    assert B3.accepted([ok, {"id": "x", "status": "judge_fail", "rejudge": True}]) == {}
    rj = {"id": "x", "status": "ok", "rejudge": True, "judge": "sol"}
    assert B3.accepted([ok, rj]) == {"x": rj}
    assert B3.accepted([ok, {"id": "x", "status": "judge_fail"}]) == {"x": ok}  # plain later attempt does not revoke


def test_enrich_is_deterministic_and_reaches_prompt_and_checks():
    pools = M.load_pools()
    if pools is None:
        import pytest
        pytest.skip("seed_pools.json not present")
    spec = next(s for s in M.plan(10) if s["schema_id"] == "supply_relation")
    e = M.enrich(spec, pools)
    assert e == M.enrich(spec, pools) and len(e["places"]) == 7 and len(e["products"]) == 3
    p = M.build_prompt({**e, "tags": e["tags"] + ["public_ref"]})
    assert e["real_org_pool"][0] in p and e["refs"][0]["names"][0] in p and "fictional organizations" not in p
    ref = e["refs"][0]
    bad = _good(e)
    bad["text"] += f"\n{ref['names'][0]} گفت.\n"
    assert "real_name_without_source" in M.check_doc(e, bad)


def test_near_id_pair_requires_second_id_next_to_gold_id():
    recs = [{"main_entity": f"علی رضایی{i}", "id_number": f"EMP-77{i}1"} for i in range(3)]
    near = "\n".join(f"{r['main_entity']} با شمارهٔ پرسنلی {r['id_number']} ساکن کد پستی 1439{i}55 است." for i, r in enumerate(recs))
    alone = "\n".join(f"{r['main_entity']} با شمارهٔ پرسنلی {r['id_number']} آمد." + " متن" * 80 for r in recs)
    assert M.near_id_pairs(near, recs, "id_number") == 3
    assert M.near_id_pairs(alone, recs, "id_number") == 0


def test_asset_schema_mock_far_employer_and_rules():
    p = M.plan(100)
    asset = next(s for s in p if s["schema_id"] == "asset_custody")
    assert M.check_doc(asset, B3.mock_generate(asset)) == []
    M.ensure_tags(p)
    assert sum("far_heading_org" in s["tags"] for s in p if s["schema_id"] == "person_affiliation") >= 35
    pers = next(s for s in p if s["schema_id"] == "person_affiliation" and "far_heading_org" in s["tags"])
    o = B3.mock_generate(pers)
    assert "few_far_employer" not in M.check_doc(pers, o)
    o["text"] = o["text"].replace(o["records"][1]["employed_by_org"], "X", 1)  # drop the far heading employer
    assert "few_far_employer" in M.check_doc(pers, o)
    from re_synth import prompting
    u = prompting.render_user(INSS_V3_SCHEMAS["asset_custody"].to_prompt_dict({"owner_state": "state_owner"}), "t")
    assert "## Schema-specific rules" in u and "state_owner='Tehran" in u and '"instructions"' not in u
