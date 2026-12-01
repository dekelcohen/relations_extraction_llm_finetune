"""Resolve train/eval input datasets from private HF dataset repos (manifest: hf_datasets.json) with the HF cache.

  resolve_path("data/pilot/export/sft_train.jsonl") -> local cached file (downloaded on first use, pinned revision)
  Any path NOT listed in the manifest (custom files, outputs/, preds, absolute paths elsewhere) is returned unchanged.

Source selection (env RE_DATA_SOURCE):
  hf     (default) managed files come from HF; no silent fallback - a failure raises DataSourceError.
  local  explicit offline fallback: read the repo's local data/<group>/... files, never touches the network.
Offline with a warm cache: set HF_HUB_OFFLINE=1 (cached files resolve, uncached ones raise).
RE_DATA_CACHE overrides the HF cache dir. Token: HF_TOKEN env, repo-root .env, or `hf auth login`.

Several groups may share one repo via per-group "path_in_repo" (sub-folder); manifest "cards" {repo: local .md} is
uploaded as that repo's README.md (dataset card, HF `configs:` for load_dataset(repo, config)).

CLI: python train/hf_data.py status | pull [group...] | push [group...] [--dry_run]
     python train/hf_data.py prune [group...] [--dry_run]   # delete local copies identical to pinned HF files
     python train/hf_data.py restore [group...]             # copy pinned HF files back into data/<group>/
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "hf_datasets.json"


class DataSourceError(RuntimeError):
    pass


def _manifest() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["groups"]


def _index() -> dict[str, tuple[str, str, str | None]]:
    """repo-relative posix path -> (repo, filename in repo, revision)."""
    idx = {}
    for g, cfg in _manifest().items():
        pre = cfg.get("path_in_repo", "").strip("/")
        for f in cfg["files"]:
            idx[f"data/{g}/{f}"] = (cfg["repo"], f"{pre}/{f}" if pre else f, cfg.get("revision"))
    return idx


def source() -> str:
    s = os.environ.get("RE_DATA_SOURCE", "hf").strip().lower()
    if s not in ("hf", "local"):
        raise DataSourceError(f"RE_DATA_SOURCE must be 'hf' or 'local', got {s!r}")
    return s


def _token() -> str | None:
    env = ROOT / ".env"
    if not os.environ.get("HF_TOKEN") and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                os.environ["HF_TOKEN"] = line.split("=", 1)[1].strip()
    return os.environ.get("HF_TOKEN")


def _rel(path) -> str | None:
    """Repo-relative posix path if `path` is inside ROOT (relative paths are tried against cwd, then ROOT)."""
    p = Path(path)
    for cand in ([p] if p.is_absolute() else [Path.cwd() / p, ROOT / p]):
        try:
            return cand.resolve().relative_to(ROOT).as_posix()
        except ValueError:
            continue
    return None


def managed(path) -> bool:
    rel = _rel(path)
    return rel is not None and rel in _index()


def resolve_path(path) -> str:
    """Local file to read for `path` (HF cache file for managed datasets, `path` itself otherwise)."""
    path = str(path)
    rel = _rel(path)
    entry = _index().get(rel) if rel else None
    if entry is None or source() == "local":
        return path
    repo, fname, rev = entry
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as e:
        raise DataSourceError(
            f"huggingface_hub is not installed but {rel} is served from HF. `pip install huggingface_hub`, "
            f"or set RE_DATA_SOURCE=local to read the local file {path}.") from e
    try:
        if rev is None:
            log.warning("hf_datasets.json: %s has no pinned revision (tracking main)", repo)
        return hf_hub_download(repo, fname, repo_type="dataset", revision=rev, token=_token(),
                               cache_dir=os.environ.get("RE_DATA_CACHE") or None)
    except Exception as e:  # network, auth, missing file/repo, offline+uncached
        raise DataSourceError(
            f"cannot load {rel} from HF dataset {repo}@{rev or 'main'} ({type(e).__name__}: {e}). "
            f"Offline? set RE_DATA_SOURCE=local to use the local file {path}, or pull with "
            f"`python train/hf_data.py pull`.") from e


def data_exists(path) -> bool:
    """os.path.exists that treats managed HF datasets as present (they are fetched on read)."""
    if source() == "hf" and managed(path):
        return True
    return os.path.exists(path)


def read_text(path, **kw) -> str:
    return Path(resolve_path(path)).read_text(encoding="utf-8", **kw)


def read_json(path):
    return json.loads(read_text(path))


def _groups(names):
    m = _manifest()
    bad = [n for n in names if n not in m]
    if bad:
        raise SystemExit(f"unknown group(s) {bad}; known: {list(m)}")
    return names or list(m)


def push(groups: list[str], dry_run: bool = False) -> None:
    """Upload each group's listed files (private repo, same relative layout) and pin the resulting commit sha."""
    from huggingface_hub import HfApi
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    api = HfApi(token=_token())
    for g in _groups(groups):
        cfg = man["groups"][g]
        base = ROOT / "data" / g
        missing = [f for f in cfg["files"] if not (base / f).is_file()]
        if missing:
            raise SystemExit(f"{g}: missing local files {missing}; fix hf_datasets.json or restore them")
        print(f"{g} -> {cfg['repo']} ({len(cfg['files'])} files){' [dry run]' if dry_run else ''}")
        if dry_run:
            continue
        api.create_repo(cfg["repo"], repo_type="dataset", private=True, exist_ok=True)
        if not api.repo_info(cfg["repo"], repo_type="dataset").private:
            raise SystemExit(f"{g}: {cfg['repo']} is PUBLIC; refusing to upload. Make it private first.")
        card = man.get("cards", {}).get(cfg["repo"])
        if card:  # dataset card (README.md with HF `configs:` YAML) shared by all groups in the repo
            api.upload_file(path_or_fileobj=str(ROOT / card), path_in_repo="README.md", repo_id=cfg["repo"],
                            repo_type="dataset", commit_message="dataset card")
        info = api.upload_folder(folder_path=str(base), repo_id=cfg["repo"], repo_type="dataset",
                                 path_in_repo=cfg.get("path_in_repo") or None,
                                 allow_patterns=cfg["files"], commit_message=f"upload data/{g}")
        cfg["revision"] = info.oid
        MANIFEST.write_text(json.dumps(man, indent=1) + "\n", encoding="utf-8")
        print(f"  pinned {info.oid}")


def pull(groups: list[str]) -> None:
    os.environ["RE_DATA_SOURCE"] = "hf"
    for g in _groups(groups):
        for f in _manifest()[g]["files"]:
            print(resolve_path(f"data/{g}/{f}"))


def status() -> None:
    for g, cfg in _manifest().items():
        have = sum((ROOT / "data" / g / f).is_file() for f in cfg["files"])
        print(f"{g}: {cfg['repo']} rev={cfg.get('revision')} files={len(cfg['files'])} local={have} source={source()}")


def _sha(p) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def prune(groups: list[str], dry_run: bool = False) -> None:
    """Delete local data/<group>/ copies that are byte-identical to the pinned HF file (HF = single source of truth).
    Files that differ, are unpinned or cannot be downloaded are kept and reported."""
    os.environ["RE_DATA_SOURCE"] = "hf"
    m = _manifest()
    for g in _groups(groups):
        if not m[g].get("revision"):
            print(f"{g}: no pinned revision -> skipped")
            continue
        for f in m[g]["files"]:
            loc = ROOT / "data" / g / f
            if not loc.is_file():
                continue
            try:
                same = _sha(resolve_path(f"data/{g}/{f}")) == _sha(loc)
            except DataSourceError as e:
                print(f"  KEEP {loc.relative_to(ROOT)} (HF unavailable: {e})")
                continue
            if not same:
                print(f"  KEEP {loc.relative_to(ROOT)} (differs from HF {m[g]['revision'][:8]}; push first)")
                continue
            print(f"  {'would delete' if dry_run else 'deleted'} {loc.relative_to(ROOT)} (== HF)")
            if not dry_run:
                loc.unlink()


def restore(groups: list[str]) -> None:
    """Copy the pinned HF files back into data/<group>/ (e.g. to resume a generation run on another machine)."""
    import shutil
    os.environ["RE_DATA_SOURCE"] = "hf"
    for g in _groups(groups):
        for f in _manifest()[g]["files"]:
            dst = ROOT / "data" / g / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resolve_path(f"data/{g}/{f}"), dst)
            print("restored", dst.relative_to(ROOT))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["status", "pull", "push", "prune", "restore"])
    ap.add_argument("groups", nargs="*")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    {"status": lambda: status(), "pull": lambda: pull(a.groups),
     "push": lambda: push(a.groups, a.dry_run), "prune": lambda: prune(a.groups, a.dry_run),
     "restore": lambda: restore(a.groups)}[a.cmd]()


if __name__ == "__main__":
    main()
