import json

import pytest

from eval.build_summary import VERIFIER_ARMS, verifier_comparison


def test_verifier_comparison_adds_both_matched_arms(tmp_path):
    results = tmp_path / "summary.json"
    results.write_text(json.dumps({"end_to_end": {
        "no_verifier": {"n": 22, "slot_p": 0.8, "slot_r": 0.8, "slot_f1": 0.8},
        "verifier": {"n": 22, "slot_p": 0.9, "slot_r": 0.6, "slot_f1": 0.72},
    }}))
    table = {}
    section = verifier_comparison(table, results)
    assert table[VERIFIER_ARMS["no_verifier"]]["INSS 3 verified (22)"] == 0.8
    assert table[VERIFIER_ARMS["verifier"]]["INSS 3 verified (22)"] == 0.72
    assert table[VERIFIER_ARMS["verifier"]]["INSS 3 verified (36)"] is None
    assert table[VERIFIER_ARMS["verifier"]]["INSS 3 diagnostic"] is None
    assert "Same 22 verified" in section
    assert "Slot-F1 change: -0.0800" in section


def test_verifier_comparison_omits_missing_results_and_rejects_mismatched_counts(tmp_path):
    results = tmp_path / "summary.json"
    table = {}
    assert not verifier_comparison(table, results)
    results.write_text(json.dumps({"end_to_end": {"no_verifier": {"n": 22}, "verifier": {"n": 21}}}))
    with pytest.raises(ValueError, match="same held-out documents"):
        verifier_comparison(table, results)
    assert not table
