"""Verify that extraction candidates retain grounded, split-safe binary labels."""
import json

from re_synth.verification import (
    _candidate, _document, _families, _gold_candidates, _predicted, _sample, build, freeze, score_extractions,
)


def _sample_row(sid="fa-demo", text=None):
    """Build a compact synthetic document with two different vehicle records.
    Include an explicit decoy and one unknown location to test incomplete labels.

    Args:
        sid: Document identifier.
        text: Optional replacement for the source.
    """
    return {
        "id": sid, "lang": sid.split("-")[0], "schema_id": "vehicle",
        "text": text or "Truck One belongs to Alder and parks in Raleigh.\nTruck Two belongs to Birch. Cedar is a broker.",
        "gt": {"records": [{"main_entity": "Truck One", "owner_org": "Alder", "location": "Raleigh"},
                           {"main_entity": "Truck Two", "owner_org": "Birch"}]},
        "decoys": [{"record": 0, "slot": "owner_org", "type": "org", "value": "Cedar"}],
    }


def test_gold_pairs_bind_value_to_entity_and_role():
    doc = _document(_sample_row(), "synthetic")
    rows = _gold_candidates(doc)
    owner = {(r["entity"], r["value"]): r["label"] for r in rows if r["slot"] == "owner_org"}
    assert owner == {("Truck One", "Alder"): True, ("Truck Two", "Birch"): True,
                     ("Truck One", "Birch"): False, ("Truck Two", "Alder"): False, ("Truck One", "Cedar"): False}
    p = next(r for r in rows if r["entity"] == "Truck One" and r["value"] == "Alder")
    assert p["distance_chars"] > 0
    assert doc.text[slice(*p["evidence"]["entity"])] == "Truck One"
    assert {r["label"] for r in rows if r["kind"] == "entity"} == {True, False}


def test_same_type_supplier_and_client_are_not_interchangeable():
    """Keep distinct semantic roles even when both accept organizations.
    A valid value in one role is a negative claim for the other role.
    """
    doc = _document({
        "id": "fa-contract", "lang": "fa", "schema_id": "contract",
        "text": "Under Contract Alpha, Alder supplies Birch.",
        "gt": {"records": [{"main_entity": "Contract Alpha", "supplier_org": "Alder", "client_org": "Birch"}]},
    }, "synthetic")
    labels = {(r["slot"], r["value"]): (r["label"], r["origin"]) for r in _gold_candidates(doc) if r["slot"]}
    assert labels == {("supplier_org", "Alder"): (True, "gold"), ("client_org", "Birch"): (True, "gold"),
                      ("supplier_org", "Birch"): (False, "wrong_role"), ("client_org", "Alder"): (False, "wrong_role")}


def test_prediction_keeps_incomplete_and_duplicate_identity_unresolved():
    row = _sample_row()
    row["gt"]["records"].append({"main_entity": "Truck One", "owner_org": "Cedar"})
    doc = _document(row, "synthetic")
    raw = json.dumps({"records": [{"main_entity": "Truck One", "owner_org": "Alder"},
                                  {"main_entity": "Truck Two", "location": "Raleigh"},
                                  {"main_entity": "Unknown Ship", "owner_org": None}]})
    rows, state = _predicted(doc, raw, "extractor-a")
    assert state == "valid"
    by_claim = {(r["entity"], r["value"]): r["label"] for r in rows}
    assert by_claim == {("Truck One", None): True, ("Truck One", "Alder"): None,
                        ("Truck Two", None): True, ("Truck Two", "Raleigh"): None,
                        ("Unknown Ship", None): False}
    assert _predicted(doc, "<think>incomplete", "extractor-a") == ([], "invalid_prediction")


def test_family_and_content_links_are_transitive():
    docs = [_document(_sample_row(), "train"),
            _document(_sample_row("he-demo", "A translated source"), "heldout"),
            _document(_sample_row("he-unrelated", "A translated source"), "other")]
    assert len(set(_families(docs))) == 1


def test_sampling_is_repeatable_and_keeps_quota():
    rows = []
    for lang in ("fa", "he"):
        for i in range(10):
            doc = _document(_sample_row(f"{lang}-test-{i}"), "fixture")
            rows.append(_candidate(doc, "Truck One", None, None, bool(i % 2), "fixture", "gold"))
    selected = _sample(rows, 0.75, 12, 9)
    assert selected == _sample(list(reversed(rows)), 0.75, 12, 9)
    assert sum(r["lang"] == "fa" for r in selected) == 9
    assert len(selected) == 12


def test_freeze_preserves_empty_and_missing_predictions(tmp_path):
    gold, pred, output = (tmp_path / f"{n}.jsonl" for n in ("gold", "pred", "frozen"))
    gold.write_text("\n".join(json.dumps(_sample_row(f"fa-{n}")) for n in range(3)), encoding="utf-8")
    pred.write_text("\n".join(json.dumps(r) for r in [
        {"id": "fa-0", "raw": '{"records":[]}'},
        {"id": "fa-1", "raw": '{"records":[{"main_entity":"Truck Two","owner_org":"Birch"}]}'},
    ]), encoding="utf-8")
    manifest = freeze(str(gold), str(pred), "fixture-extractor", output)
    assert manifest["prediction_status"] == {"valid": 2, "valid_empty": 1, "missing_prediction": 1}
    candidates = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert {r["document_id"] for r in candidates} == {"fa-1"}
    assert len(candidates) == 2
    assert manifest["candidate_recall_ceiling"]["entity"] == 1 / 6
    before_after = score_extractions(str(gold), str(pred), [
        r | {"verifier_verdict": "true" if r["kind"] == "entity" else "false"} for r in candidates
    ])
    assert before_after["no_verifier"]["n"] == before_after["verifier"]["n"] == 3
    assert before_after["no_verifier"]["slot_r"] > before_after["verifier"]["slot_r"] == 0
    assert before_after["no_verifier"]["rec_f1"] == before_after["verifier"]["rec_f1"]


def test_build_keeps_holdout_variants_out_and_mines_train_failures(tmp_path):
    """Keep translated holdouts out of every generated split.
    Mined positives must also come only from the training partition.
    """
    src, holdout, failures = (tmp_path / f"{n}.jsonl" for n in ("pool", "heldout", "failures"))
    docs = []
    for i in range(32):
        lang = "fa" if i % 4 else "he"
        docs.append(_sample_row(f"{lang}-doc-{i}", f"Report{i} starts. " + " "
                                .join(f"footnote{i}-{j}" for j in range(28 + i)) +
                                " Truck One belongs to Alder and parks in Raleigh. Truck Two belongs to Birch."))
    src.write_text("".join(json.dumps(r) + "\n" for r in docs), encoding="utf-8")
    holdout.write_text(json.dumps(_sample_row("fa-doc-0", "Its translation is a different text.")), encoding="utf-8")
    failures.write_text("".join(json.dumps({"id": r["id"], "raw": '{"records":[]}'}) + "\n" for r in docs),
                        encoding="utf-8")
    out = tmp_path / "out"
    report = build([str(src)], [str(holdout)], out, 0, 0.75, 120, str(failures))
    splits = {name: [json.loads(line) for line in (out / f"phase1_{name}.jsonl").read_text().splitlines()]
              for name in ("train", "dev", "test")}
    assert all(r["family"] != "doc-0" for rows in splits.values() for r in rows)
    heldout_families = {r["family"] for split in ("dev", "test") for r in splits[split]}
    phase2 = [json.loads(line) for line in (out / "phase2_train.jsonl").read_text().splitlines()]
    assert not heldout_families.intersection(r["family"] for r in phase2)
    assert report["phase2_train"]["difficulty"]["4b_missed_positive"] > 0
    assert all(r["label"] is True for r in phase2 if r["difficulty"] == "4b_missed_positive")
