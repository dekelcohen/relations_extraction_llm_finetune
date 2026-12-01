import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "train"))

import hf_data  # noqa: E402
from data import read_jsonl  # noqa: E402

MANAGED = "data/pilot/export/sft_train.jsonl"


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    calls = []
    cached = tmp_path / "cached.jsonl"
    cached.write_text('{"id": "hf"}\n{"id": "hf2"}\n', encoding="utf-8")

    def fake_download(repo, filename, **kw):
        calls.append((repo, filename, kw))
        return str(cached)

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=fake_download))
    monkeypatch.delenv("RE_DATA_SOURCE", raising=False)
    return calls


def test_managed_path_resolves_via_hf_by_default(fake_hub):
    rows = read_jsonl(MANAGED)
    assert [r["id"] for r in rows] == ["hf", "hf2"]
    repo, fname, kw = fake_hub[0]
    assert repo == "Shani123/re-pilot-hefa-eval-sft" and fname == "export/sft_train.jsonl"
    assert kw["repo_type"] == "dataset"
    assert hf_data.resolve_path(str(ROOT / MANAGED)) != str(ROOT / MANAGED)  # absolute spelling is also managed


def test_custom_and_output_paths_stay_local(fake_hub, tmp_path):
    p = tmp_path / "mine.jsonl"
    p.write_text('{"id": "local"}\n', encoding="utf-8")
    assert read_jsonl(str(p))[0]["id"] == "local"
    assert hf_data.resolve_path("outputs/eval/x.preds.jsonl") == "outputs/eval/x.preds.jsonl"
    assert hf_data.resolve_path("data/pilot/preds_strong.jsonl") == "data/pilot/preds_strong.jsonl"
    assert fake_hub == []


def test_explicit_local_source_never_touches_hf(fake_hub, monkeypatch):
    monkeypatch.setenv("RE_DATA_SOURCE", "local")
    assert hf_data.resolve_path(MANAGED) == MANAGED
    assert hf_data.data_exists(MANAGED) == Path(MANAGED).exists()
    assert fake_hub == []


def test_hf_failure_raises_without_silent_fallback(monkeypatch):
    def boom(*a, **k):
        raise OSError("offline")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(hf_hub_download=boom))
    monkeypatch.delenv("RE_DATA_SOURCE", raising=False)
    with pytest.raises(hf_data.DataSourceError, match="RE_DATA_SOURCE=local"):
        read_jsonl(MANAGED)


def test_bad_source_value(monkeypatch):
    monkeypatch.setenv("RE_DATA_SOURCE", "bogus")
    with pytest.raises(hf_data.DataSourceError):
        hf_data.resolve_path(MANAGED)


def test_pinned_revision_is_passed(fake_hub, monkeypatch):
    monkeypatch.setattr(hf_data, "_index", lambda: {MANAGED: ("o/r", "export/sft_train.jsonl", "abc123")})
    hf_data.resolve_path(MANAGED)
    assert fake_hub[0][2]["revision"] == "abc123"


def _fake_api(monkeypatch, private, uploads):
    class Api:
        def __init__(self, token=None):
            pass

        def create_repo(self, *a, **k):
            pass

        def repo_info(self, repo, repo_type=None):
            return types.SimpleNamespace(private=private)

        def upload_folder(self, **k):
            uploads.append(k)
            return types.SimpleNamespace(oid="sha1")

    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(HfApi=Api))
    monkeypatch.setattr(hf_data, "MANIFEST", ROOT / "hf_datasets.json")
    monkeypatch.setattr(hf_data, "_groups", lambda names: names)


def test_push_aborts_on_public_repo(monkeypatch):
    uploads = []
    _fake_api(monkeypatch, private=False, uploads=uploads)
    with pytest.raises(SystemExit, match="PUBLIC"):
        hf_data.push(["test_long"])
    assert uploads == []


def test_push_private_repo_uploads_and_pins(monkeypatch, tmp_path):
    uploads = []
    _fake_api(monkeypatch, private=True, uploads=uploads)
    man = tmp_path / "m.json"
    man.write_text((ROOT / "hf_datasets.json").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(hf_data, "MANIFEST", man)
    hf_data.push(["test_long"])
    assert len(uploads) == 1
    assert hf_data.json.loads(man.read_text(encoding="utf-8"))["groups"]["test_long"]["revision"] == "sha1"


def test_selfdistill_eval_sets_managed():
    for f in ("selfdistill_src.jsonl", "selfdistill_src2.jsonl"):
        assert hf_data.managed(f"data/sft_stage2/{f}")


def test_missing_huggingface_hub_is_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    monkeypatch.delenv("RE_DATA_SOURCE", raising=False)
    with pytest.raises(hf_data.DataSourceError, match="pip install huggingface_hub"):
        hf_data.resolve_path(MANAGED)


def test_import_as_package():
    import importlib
    m = importlib.import_module("train.data")
    assert m.read_jsonl
