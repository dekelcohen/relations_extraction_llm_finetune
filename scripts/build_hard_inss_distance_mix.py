"""Build or repair a split Hard INSS distance-reject variant."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from re_synth import inss_multi as M  # noqa: E402
from re_synth import prompting  # noqa: E402
from re_synth.export import export_eval  # noqa: E402
from scripts import build_hard_inss3 as B3  # noqa: E402
from train.hf_data import resolve_path  # noqa: E402


DISTANCE_ISSUES = {"no_long_distance_fact", "few_far_employer"} | {
    f"few_far_{'_'.join(slots)}" for slots in M.FAR_SLOTS.values()
}
HOLDOUT_COUNTS = {"person_affiliation": 8, "supply_relation": 4, "asset_custody": 3}
NEUTRAL_PHRASES = (
    ("برای خوانایی بیشتر", "در بازخوانی نهایی", "هنگام مرور متن", "به منظور خوانش روان‌تر",
     "در تنظیم این بخش", "برای مرور دوباره", "پیش از بازبینی", "در خوانش پیوسته"),
    ("کوشیده شد", "ترجیح داده شد", "در نظر گرفته شد", "بهتر است", "می‌توان", "جا دارد"),
    ("ترتیب بندها", "شیوه جدا کردن بندها", "فاصله میان جمله‌ها", "آهنگ جمله‌های پیوسته",
     "پیوستگی بندها", "یکدستی نشانه‌گذاری", "چینش سطرهای متن", "شیوه بندبندی متن",
     "شکل نمایش نوشته", "خوانایی جمله‌های بلند"),
    ("با دقت بیشتری", "با نگاهی تازه", "به شکلی ساده", "بدون شتاب", "با توجه به خوانایی",
     "به صورتی یکدست", "دور از پیچیدگی", "با درنگی کوتاه"),
    ("بررسی شود", "دوباره خوانده شود", "بازبینی شود", "از نو مرور شود", "سنجیده شود", "در کانون توجه بماند"),
)


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def select_attempts(plan, attempts, train, eval_rows):
    specs = {s["id"]: s for s in plan}
    eval_ids = {row["id"] for row in eval_rows}
    corpus = {row["id"]: M.shingles(row["text"]) for row in (*train, *eval_rows)}
    eligible = [
        r for r in attempts if r["status"] == "prog_fail" and not r.get("rejudge")
        and r["issues"] and set(r["issues"]) <= DISTANCE_ISSUES
        and r["id"] in specs and specs[r["id"]]["split"] == "train" and r["id"] not in eval_ids
        and r.get("output", {}).get("text")
    ]
    selected = {}
    for r in sorted(eligible, key=lambda r: (len(r["issues"]), r["id"], r["attempt"])):
        if r["id"] in selected or M.novelty_issues(r["output"]["text"], corpus):
            continue
        selected[r["id"]] = r
        corpus[attempt_id(r)] = M.shingles(r["output"]["text"])
    return list(selected.values())


def attempt_id(row):
    return f"{row['id']}-a{row['attempt']}"


def split_holdout(rejected, verified, counts):
    verified_ids = {row["id"] for row in verified}
    holdout = []
    for schema, count in counts.items():
        candidates = sorted(
            (row for row in rejected if row["meta"]["schema_id"] == schema
             and row["meta"]["source_id"] not in verified_ids),
            key=lambda row: hashlib.sha256(row["meta"]["source_id"].encode()).hexdigest(),
        )
        if len(candidates) < count:
            raise ValueError(f"{schema}: cannot reserve {count} rejects from {len(candidates)} eligible rows")
        holdout.extend(candidates[:count])
    ids = {row["id"] for row in holdout}
    return [row for row in rejected if row["id"] not in ids], holdout


def build(source: Path, out: Path, holdout_counts=None) -> tuple[int, int, int, int]:
    plan, attempts, train, eval_rows = (
        read(source / f"{name}.jsonl") for name in ("plan", "attempts", "train", "eval")
    )
    specs = {s["id"]: s for s in plan}
    selected = select_attempts(plan, attempts, train, eval_rows)
    if not selected:
        raise ValueError("No eligible distance-only rejects")
    samples = [{**M.to_sample(specs[r["id"]], r["output"]), "id": attempt_id(r)} for r in selected]
    with TemporaryDirectory() as tmp:
        rendered = Path(tmp) / "train.jsonl"
        export_eval(samples, rendered)
        rejected = read(rendered)
    for row in train + eval_rows:
        row["meta"].update(verification_status="verified", source_id=row["id"],
                           source_attempt=None, rejection_reasons=[])
    for row, attempt in zip(rejected, selected, strict=True):
        row["meta"].update(verification_status="distance_only_reject", source_id=attempt["id"],
                           source_attempt=attempt["attempt"], rejection_reasons=attempt["issues"])
    remaining, holdout = split_holdout(rejected, train, HOLDOUT_COUNTS if holdout_counts is None else holdout_counts)
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train + remaining), ("test", eval_rows + holdout)):
        with (out / f"{split}.jsonl").open("w", encoding="utf-8", newline="\n") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return len(train), len(remaining), len(eval_rows), len(holdout)


def neutral_padding(seed: str, budget: int) -> list[str]:
    """Offer deterministic Persian prose at a few lengths, always ending at a sentence boundary."""
    rng = random.Random(seed)
    text = "\n\n"
    choices = []
    for target in sorted({min(budget, size) for size in (240, 480, 820, 1200, 1600)}):
        while len(text) < target:
            sentence = " ".join(rng.choice(group) for group in NEUTRAL_PHRASES) + ". "
            if len(text) + len(sentence) + 2 > budget:
                break
            text += sentence
        if text.strip():
            choices.append(text.rstrip() + "\n\n")
    return list(dict.fromkeys(choices))


def repair_doc(spec: dict, output: dict, key: str, corpus: dict) -> tuple[dict | None, list[str]]:
    """Find a safe insertion at one or two prose breaks without editing original characters.
    Prefer shorter single insertions; keep gold, decoys, and contextual metadata unchanged.
    """
    original = output["text"]
    issues = M.check_doc(spec, output)
    if not issues or not set(issues) <= DISTANCE_ISSUES:
        return None, issues or ["not_a_distance_failure"]
    records = output["records"]
    values = {v for r in records for v in r.values() if isinstance(v, str) and v}
    values.update(d["value"] for d in output["decoys"] if d.get("value"))
    normalized = M.norm(original)
    counts = [(v, original.count(v), nv, normalized.count(nv)) for v in values if (nv := M.norm(v))]
    lines = list(re.finditer(r"(?m)^.*$", original))
    para = {m.start() for m in re.finditer(r"\n[ \t]*\n", original)}
    cuts = sorted({m.end() for ln in lines[6:] if len(ln.group()) > 100 and not re.search(r"[|│]", ln.group())
                   for m in re.compile(r"[.!؟](?=\s+\S)").finditer(original, ln.start(), ln.end())}
                  | {p for p in para if len(lines) > 6 and p > lines[6].end()})
    base = sum(M.distance_deficits(spec, original, records).values())
    beam = []
    blockers = set()

    def try_cut(text, cut, budget, seed):
        for added in neutral_padding(seed, budget):
            candidate = text[:cut] + added + text[cut:]
            cost = sum(M.distance_deficits(spec, candidate, records).values())
            if cost == 0:
                norm = M.norm(candidate)
                if any(candidate.count(v) != n or norm.count(nv) != nn for v, n, nv, nn in counts):
                    blockers.add("changed_gold_or_decoy_occurrences")
                    continue
                patched = {**output, "text": candidate}
                failed = M.check_doc(spec, patched) or M.novelty_issues(candidate, corpus)
                if not failed:
                    yield cost, candidate
                else:
                    blockers.update(x.split(":")[0] for x in failed)
            elif cost < base:
                yield cost, candidate

    for cut in cuts:
        for cost, candidate in try_cut(original, cut, M.DOC_MAX - len(original), f"{key}:{cut}"):
            added = len(candidate) - len(original)
            if not cost and (not beam or beam[0][0] or added < beam[0][1]):
                beam = [(0, added, cut, candidate)]
            elif not beam or beam[0][0]:
                beam = sorted([*beam, (cost, added, cut, candidate)])[:4]
    if beam and not beam[0][0]:
        return {**output, "text": beam[0][3]}, []
    for _, added, first_cut, text in beam:
        for cut in cuts:
            if cut == first_cut:
                continue
            for cost, candidate in try_cut(text, cut + (added if cut > first_cut else 0),
                                           M.DOC_MAX - len(text), f"{key}:{first_cut}:{cut}"):
                if not cost:
                    return {**output, "text": candidate}, []
    return None, sorted(blockers) or ["no_safe_distance_insertion"]


def read_input(directory: Path, name: str) -> list[dict]:
    """Prefer a supplied local snapshot; otherwise resolve the project's pinned HF file."""
    path = directory / name
    return read(path if path.is_file() else Path(resolve_path(path)))


def repair(a) -> None:
    """Audit insertions against the pinned mix, then judge passing edits and export only accepted repairs."""
    splits = {split: read_input(a.mix, f"{split}.jsonl") for split in ("train", "test")}
    specs = {s["id"]: s for s in read_input(a.source, "plan.jsonl")}
    attempts = {attempt_id(r): r for r in read_input(a.source, "attempts.jsonl")
                if r["status"] == "prog_fail" and not r.get("rejudge")}
    corpus = {
        r["id"]: M.shingles(r["text"]) for rows in splits.values() for r in rows
        if r["meta"]["verification_status"] == "verified"
    }
    for directory, name in ((ROOT / "data" / "hard_inss", "pool.jsonl"),
                            (ROOT / "data" / "raw" / "inss", "articles_hf.jsonl"),
                            (ROOT / "data" / "raw" / "inss", "articles.jsonl")):
        corpus.update({f"{name}:{i}": M.shingles(r["text"]) for i, r in enumerate(read_input(directory, name))
                       if r.get("text")})
    targets = [(split, row) for split, rows in splits.items() for row in rows
               if row["meta"]["verification_status"] == "distance_only_reject"]
    print("Checking insertion-only repairs:", Counter(split for split, _ in targets), flush=True)
    checked = []
    for split, row in targets:
        key = row["id"]
        source = attempts[key]["output"]
        if row["text"] != source["text"] or json.loads(row["gt"]) != {"records": source["records"]}:
            raise ValueError(f"{key}: mix row does not match its original attempt")
        spec = specs[row["meta"]["source_id"]]
        patched, issues = repair_doc(spec, source, key, corpus)
        print(split, key, f"+{len(patched['text']) - len(source['text'])} chars" if patched else issues, flush=True)
        if patched:
            corpus[key] = M.shingles(patched["text"])
        checked.append((split, row, spec, patched, issues))

    def verdict(item):
        split, row, spec, patch, issues = item
        key = row["id"]
        result = (B3.judge_doc(spec, patch, a) if a.confirm_live else {"status": "ready"}) if patch else {
            "status": "repair_fail", "issues": issues,
        }
        audit = {"id": key, "split": split, "added_chars": len(patch["text"]) - len(row["text"]) if patch else 0,
                 **result}
        print(split, key, result["status"], result.get("blind_f1"), flush=True)
        if not patch:
            return audit, None
        text = patch["text"]
        prompt = prompting.messages(M.INSS_V3_SCHEMAS[spec["schema_id"]].to_prompt_dict(), text)
        meta = {**row["meta"], "verification_status": "distance_repaired" if result["status"] == "ok" else result["status"],
                **{k: audit[k] for k in ("added_chars", "judge", "blind_f1", "min_f1") if k in audit}}
        return audit, {**row, "text": text, "prompt": prompt, "meta": meta}

    a.out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.workers) as ex:
        results = list(ex.map(verdict, checked))
    files = {"verdicts.jsonl": [audit for audit, _ in results],
             "proposals.jsonl": [row for _, row in results if row is not None]}
    if a.confirm_live:
        files.update({f"{split}.jsonl": [row for row in rows if row["meta"]["verification_status"] == "verified"] +
                      [row for audit, row in results if audit["split"] == split and audit["status"] == "ok"]
                      for split, rows in splits.items()})
    for name, rows in files.items():
        (a.out / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("Repair outcomes:", Counter((r["split"], r["status"]) for r, _ in results), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data" / "hard_inss3")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--mix", type=Path, default=ROOT / "data" / "hard_inss3_distance_mix")
    parser.add_argument("--repair", action="store_true")
    parser.add_argument("--confirm-live", action="store_true")
    parser.add_argument("--judge", default=B3.DEFAULT_JUDGE)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.out = args.out or (ROOT / "outputs" / "hard_inss3_distance_repaired" if args.repair else args.mix)
    if args.source.resolve() == args.out.resolve() or (args.repair and args.mix.resolve() == args.out.resolve()):
        parser.error("--out must not overwrite either input dataset")
    if args.repair:
        args.min_f1, args.mock, args.reasoning_effort = B3.DEFAULT_MIN_F1, False, B3.DEFAULT_REASONING_EFFORT
        repair(args)
        return
    train_verified, train_rejected, test_verified, test_rejected = build(args.source, args.out)
    print(f"Train: {train_verified} verified + {train_rejected} distance-only rejects. "
          f"Test: {test_verified} verified + {test_rejected} distance-only rejects.")


if __name__ == "__main__":
    main()
