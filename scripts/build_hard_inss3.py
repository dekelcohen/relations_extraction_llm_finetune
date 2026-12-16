"""INSS-hard v3: 100 long original Persian docs (employed-by-org/state, supplier-org, loc-was/now/future). Resumable.

  python scripts/build_hard_inss3.py plan                        # data/hard_inss3/plan.jsonl (deterministic, 70/30)
  python scripts/build_hard_inss3.py pilot                       # OFFLINE end-to-end smoke run (mock LLM + judge), no network/cost
  python scripts/build_hard_inss3.py run --limit 2 --confirm-live   # LIVE: Sonnet 5.5 generation + GPT Sol 6.2 blind judge
  python scripts/build_hard_inss3.py rejudge --confirm-live     # re-judge accepted docs judged by another model (stored output)
  python scripts/build_hard_inss3.py status | export

Next batch (same rules): --out data/hard_inss4 (ids "inss4-NNN" derived from the folder; --prefix / --pools override).
Agent playbook with every generation rule: docs/datasets/inss_hard_generation.md

`run` without --confirm-live only prints the prompt and the number of calls (dry run). All state lives in
attempts.jsonl (one row per generation attempt, append-only); re-running skips accepted / exhausted specs, and the
call ledger (gen / judge calls, --max-judge-calls) is derived from it.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from re_synth import inss_multi as M  # noqa: E402
from re_synth import prompting  # noqa: E402
from re_synth.export import export_eval  # noqa: E402
from re_synth.llm import DEFAULT_MODEL, DEFAULT_REASONING_EFFORT, chat, parse_json_obj  # noqa: E402
from re_synth.schemas import INSS_V3_SCHEMAS  # noqa: E402
from re_synth.score import parse_prediction_lenient, sample_f1, score_sample, slot_types_for  # noqa: E402

DEFAULT_OUT = Path("data/hard_inss3")
DEFAULT_MIN_F1 = 0.90
DEFAULT_JUDGE = "copilot-gpt-6.2-sol"
EXISTING = [Path("data/hard_inss/train.jsonl"), Path("data/hard_inss/dev.jsonl")]
_lock = threading.RLock()


def read(p):
    p = Path(p)
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def append(p, row):
    with _lock, Path(p).open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def accepted(rows) -> dict[str, dict]:
    """id -> accepted row. An "ok" row accepts; a later `rejudge` row (new judge on the stored output) overrides it."""
    acc = {}
    for r in rows:
        if r["status"] == "ok":
            acc[r["id"]] = r
        elif r.get("rejudge"):
            acc.pop(r["id"], None)
    return acc


def corpus_of_existing(root: Path = Path("data")) -> dict[str, set]:
    """Shingles of EVERY existing INSS text: all data/hard_inss/*.jsonl (train/dev/pool/cand/verified/cot...) and
    raw articles/chunks when present. Rows are deduplicated by text."""
    c, seen = {}, set()
    dirs = [d for d in sorted(root.glob("hard_inss*")) if d.is_dir() and "pilot" not in d.name]  # every INSS batch
    files = [f for d in dirs for f in sorted(d.glob("*.jsonl"))] + sorted((root / "raw" / "inss").glob("*.jsonl"))
    try:  # files pruned locally (HF = single source) are read from the HF cache
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
        import hf_data
        for g in [g for g in hf_data._manifest() if g.startswith("hard_inss")] + ["raw/inss"]:
            for f in hf_data._manifest()[g]["files"]:
                if f.endswith(".jsonl") and not (root / g / f).exists():
                    files.append(Path(hf_data.resolve_path(f"data/{g}/{f}")))
    except Exception as e:  # noqa: BLE001
        print("WARN novelty corpus: HF files unavailable:", repr(e)[:150])
    for p in files:
        for r in read(p):
            t = r.get("text")
            if isinstance(t, str) and len(t) > 200 and hash(t) not in seen:
                seen.add(hash(t))
                c[f"{p.name}:{r.get('id', len(c))}"] = M.shingles(t)
    return c


def ledger(out: Path) -> dict:
    """Persistent call ledger: one line is appended BEFORE every provider call, so crashes / exceptions still count."""
    rows = read(out / "ledger.jsonl")
    old = read(out / "attempts.jsonl")  # rows written before ledger.jsonl existed carry call flags
    return {"gen_calls": sum(r["kind"] == "gen_calls" for r in rows) + sum(bool(r.get("gen_called")) for r in old),
            "judge_calls": sum(r["kind"] == "judge_calls" for r in rows) + sum(bool(r.get("judge_called")) for r in old),
            "attempts": len(old)}


def reserve(out: Path, kind: str, sid: str, state: dict, cap: int | None) -> bool:
    with _lock:
        if cap is not None and state[kind] >= cap:
            return False
        state[kind] += 1
        append(out / "ledger.jsonl", {"kind": kind, "id": sid})
        return True


def batch_prefix(a) -> str:
    """Spec-id prefix: --prefix, else from the folder name (data/hard_inss4 -> "inss4"), else "inss3"."""
    m = re.search(r"hard_(inss\d+)", Path(a.out).name)
    return getattr(a, "prefix", None) or (m.group(1) if m else "inss3")


def pools_path(a) -> Path:
    """Seed pools: --pools, else <out>/seed_pools.json, else data/hard_inss3/seed_pools.json."""
    own = Path(a.out) / "seed_pools.json"
    return Path(getattr(a, "pools", None) or (own if own.exists() else M.POOLS_PATH))


def cmd_plan(a):
    """Deterministic plan; specs are enriched with data/hard_inss3/seed_pools.json samples. Rows of specs that already have
    attempts are kept as they are (their prompts / outputs must stay consistent)."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    old = {s["id"]: s for s in read(out / "plan.jsonl")}
    tried = {r["id"] for r in read(out / "attempts.jsonl")}
    pools = None if a.mock else M.load_pools(pools_path(a))
    specs = [old[s["id"]] if s["id"] in tried and s["id"] in old else (M.enrich(s, pools, a.seed) if pools else s)
             for s in M.plan(a.n, a.seed, prefix=batch_prefix(a))]
    M.ensure_tags([s for s in specs if s["id"] not in tried], a.seed)
    (out / "plan.jsonl").write_text("".join(json.dumps(s, ensure_ascii=False) + "\n" for s in specs), encoding="utf-8")
    seeds = {**M.SEEDS, "pools": {"file": "seed_pools.json", "sources": pools["sources"]} if pools else None}
    (out / "seeds.json").write_text(json.dumps(seeds, ensure_ascii=False, indent=1), encoding="utf-8")
    n_eval = sum(s["split"] == "eval" for s in specs)
    print(f"plan: {len(specs)} specs, train {len(specs) - n_eval} / eval {n_eval}, kept {len(tried & set(old))}, "
          f"enriched {sum('real_org_pool' in s for s in specs)} -> {out / 'plan.jsonl'}")


# ------------------------------------------------------------------ offline mock (pilot only)
def mock_generate(spec: dict) -> dict:
    """Deterministic fake candidate satisfying every programmatic check; exercises the pipeline without any LLM."""
    rng = random.Random(spec["id"])
    person = spec["schema_id"] == "person_affiliation"
    pl = spec["places"]
    n = spec["n_records"]
    recs, parts = [], []
    sid3 = spec["id"][-3:]
    em = {"from": {"name": f"مریم نمونه {sid3}", "dept": f"واحد هماهنگی {sid3}", "org": f"مؤسسه نمونه {sid3}"},
          "to": {"name": f"رضا نمونه {sid3}", "dept": f"واحد پشتیبانی {sid3}", "org": f"شرکت گیرنده {sid3}"}}
    hdr = (f"From: {em['from']['name']} – {em['from']['dept']}, {em['from']['org']} <a{sid3}@example.org>\n"
           f"To: {em['to']['name']} – {em['to']['dept']}, {em['to']['org']} <b{sid3}@example.net>\n"
           f"Date: 2026-11-0{rng.randint(1, 9)}\n"
           f"Subject: Re: {spec['id']}\nMessage-ID: <{rng.randint(10 ** 6, 10 ** 7)}@example.org>\n\n")
    orgs = [f"شرکت نمونه {chr(0x0627 + i)}{spec['id'][-3:]}" for i in range(4)]
    for i in range(n):
        tag = f"{spec['id'][-3:]}{i}"
        main = f"شخص آزمایشی {tag}" if person else f"محموله آزمایشی {tag}"
        r = {"main_entity": main}
        if person:
            r |= {"id_number": f"EMP-{tag}-{rng.randint(100, 999)}", "role": f"سرپرست بخش {tag}",
                  "employed_by_org": None if i % 3 == 0 else (f"مؤسسه سرفصل {tag}" if i < 2 else orgs[i % 4]),
                  "employed_by_state": f"وزارت نمونه {tag}" if i % 3 == 0 else None,
                  "loc_was": pl[0] if i % 2 else None, "loc_now": pl[1], "loc_future": pl[2] if i % 2 else None}
        elif spec["schema_id"] == "asset_custody":
            r |= {"asset_id": f"VIN-{tag}-{rng.randint(100, 999)}", "owner_org": None if i % 3 == 0 else orgs[i % 4],
                  "owner_state": f"شهرداری نمونه {tag}" if i % 3 == 0 else None,
                  "operator_org": f"اپراتور سرفصل {tag}" if i < 2 else orgs[(i + 1) % 4],
                  "loc_was": pl[0] if i % 2 else None, "loc_now": pl[1], "loc_future": pl[2] if i % 2 else None}
        else:
            r |= {"ref_id": f"PO-{tag}-{rng.randint(100, 999)}", "supplier_org": orgs[i % 4],
                  "buyer_org": f"سازمان خریدار {tag}", "loc_was": pl[0] if i % 2 else None, "loc_now": pl[1],
                  "loc_future": pl[2] if i % 2 else None}
        recs.append(r)
    head = " ".join(f"{k}: {v}" for r in recs[:2] for k, v in r.items() if v and k != "main_entity")
    parts.append(hdr + "عنوان و سرفصل: " + head)
    vocab = "گزارش برنامه جلسه پیگیری هماهنگی بودجه نامه پیوست بازبینی تأیید زمان‌بندی تحویل مأموریت دفتر فهرست رایزنی".split()
    filler = " ".join(" ".join(rng.choice(vocab) for _ in range(14)) + f" {pl[3]} {pl[4]} شمارهٔ {rng.randint(1, 10 ** 6)}."
                      for _ in range(40))
    parts.append(filler)
    for r in recs[2:]:
        parts.append(" ".join(f"{k}: {v}" for k, v in r.items() if v) + f" کد پستی {rng.randint(10 ** 9, 10 ** 10)} ."
                     + filler[:300])
    text = ("\n\n".join(parts) + "\n\nیادداشت پایانی: " + " ".join(f"{r['main_entity']} اکنون در {r['loc_now']} است."
                                                                   for r in recs[:2]) + "\n" + hdr)
    dec = [{"slot": "loc_now", "value": pl[3], "role": "distractor", "record": 0}] * 1 + \
          [{"slot": "loc_now", "value": pl[4], "role": "distractor", "record": 1}] * 1 + \
          [{"slot": "loc_now", "value": pl[3], "role": "distractor", "record": 2}, {"slot": "loc_now", "value": pl[4],
                                                                                    "role": "distractor", "record": 3}]
    return {"text": text, "email_meta": em, "records": recs, "decoys": dec, "features": {}}


def mock_judge(spec: dict, o: dict) -> dict:
    return {"records": o["records"]}


# ------------------------------------------------------------------ run
ERR = ("provider_error", "judge_error")


def run_one(spec, a, out, corpus, state):
    prior = [r for r in read(out / "attempts.jsonl") if r["id"] == spec["id"]]
    real = [r for r in prior if r["status"] not in ERR and not r.get("rejudge")]
    if spec["id"] in accepted(prior) or len(real) >= a.max_attempts or len(prior) - len(real) >= getattr(a, "max_errors", 3):
        return
    attempt = len(real)
    row = {"id": spec["id"], "attempt": attempt, "model": a.model}
    pending = prior[-1] if prior and prior[-1]["status"] == "judge_error" else None  # recover: re-judge, no regeneration
    try:
        if pending:
            o = pending["output"]
        elif a.mock:
            o = mock_generate(spec)
        else:
            if not reserve(out, "gen_calls", spec["id"], state, a.max_gen_calls):
                return
            responses = getattr(a, "generation_responses", None)
            if responses is None:
                raw = chat([{"role": "user", "content": M.build_prompt(spec)}], a.model, temperature=0.9, max_tokens=16000,
                           salt=f"{spec['id']}-a{attempt}-e{len(prior) - len(real)}", reasoning_effort=a.reasoning_effort)
            else:
                raw = responses[spec["id"]]
            o = parse_json_obj(raw) or {}
    except Exception as e:  # provider failure: log, keep going; does not consume an attempt
        append(out / "attempts.jsonl", {**row, "status": "provider_error", "error": repr(e)[:300]})
        print(spec["id"], "provider_error", repr(e)[:120])
        return
    iss = M.check_doc(spec, o) if o else ["no_json"]
    if not iss:
        with _lock:
            iss = M.novelty_issues(o["text"], corpus)
            if not iss:
                corpus[spec["id"]] = M.shingles(o["text"])
    row |= {"issues": iss, "n_chars": len(o.get("text") or ""), "output": o}
    if iss:
        row["status"] = "prog_fail"
    elif not a.mock and not reserve(out, "judge_calls", spec["id"], state, a.max_judge_calls):
        row["status"] = "judge_budget_exhausted"
    else:
        row |= judge_doc(spec, o, a)
    if row["status"] != "ok":
        corpus.pop(spec["id"], None)
    append(out / "attempts.jsonl", row)
    print(spec["id"], f"a{attempt}", row["status"], row.get("blind_f1"), iss[:6])


def judge_doc(spec, o, a) -> dict:
    """Blind extraction by the judge model, scored against the gold -> status ok / judge_fail / judge_error."""
    try:
        sd = INSS_V3_SCHEMAS[spec["schema_id"]].to_prompt_dict()
        if a.mock:
            recs, valid = mock_judge(spec, o)["records"], True
        else:
            raw = chat(prompting.messages(sd, o["text"]), a.judge, temperature=0.0, salt="blind3",
                       reasoning_effort=a.reasoning_effort)
            recs, valid, _ = parse_prediction_lenient(raw)
        s = M.to_sample(spec, o)
        m = score_sample(recs, valid, s["gt"], s["decoys"], s["text"], slot_types_for(s["schema_id"]))
        f1 = sample_f1(m)
        return {"blind_f1": round(f1, 3), "blind_pred": recs, "judge": "mock" if a.mock else a.judge,
                "min_f1": a.min_f1, "status": "ok" if f1 >= a.min_f1 else "judge_fail"}
    except Exception as e:
        return {"status": "judge_error", "error": repr(e)[:300]}


def cmd_rejudge(a):
    """Re-judge accepted docs whose judge != --judge (stored output, no regeneration). A failing verdict un-accepts the
    doc, so a later `run` regenerates it (rejudge rows do not consume generation attempts)."""
    out = Path(a.out)
    specs = {s["id"]: s for s in read(out / "plan.jsonl")}
    todo = [r for i, r in sorted(accepted(read(out / "attempts.jsonl")).items())
            if r.get("judge") != a.judge and (not a.ids or i in a.ids)]
    if not a.confirm_live:
        print(f"DRY RUN: would re-judge {len(todo)} docs with {a.judge}. Add --confirm-live.")
        return
    state = ledger(out)

    def one(r):
        if not reserve(out, "judge_calls", r["id"], state, a.max_judge_calls):
            return
        v = judge_doc(specs[r["id"]], r["output"], a)
        if v["status"] == "judge_error":  # keep the old verdict; retry later
            print(r["id"], "judge_error", v["error"][:120])
            return
        append(out / "attempts.jsonl", {**{k: r[k] for k in ("id", "attempt", "model", "issues", "n_chars", "output")},
                                        **v, "rejudge": True, "prev_judge": r.get("judge"), "prev_f1": r.get("blind_f1")})
        print(r["id"], r.get("judge"), r.get("blind_f1"), "->", a.judge, v["blind_f1"], v["status"])

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    print("ledger", ledger(out))


def cmd_run(a):
    out = Path(a.out)
    if not (out / "plan.jsonl").exists():
        cmd_plan(a)
    specs = read(out / "plan.jsonl")
    if a.ids:
        specs = [s for s in specs if s["id"] in a.ids]
    specs = specs[:a.limit] if a.limit else specs
    if getattr(a, "generation_responses", None):
        rows = read(Path(a.generation_responses))
        a.generation_responses = {r["id"]: r["raw"] for r in rows}
        if (a.max_attempts != 1 or len(rows) != len(a.generation_responses)
                or not {s["id"] for s in specs} <= a.generation_responses.keys()
                or any(not isinstance(raw, str) for raw in a.generation_responses.values())):
            raise SystemExit("Pre-generated responses require --max-attempts 1 and one response per selected ID.")
    if not a.mock and not a.confirm_live:
        print("DRY RUN (no LLM calls). Would run", len(specs), "specs, <=", len(specs) * a.max_attempts, "generation calls "
              f"({a.model}, effort {a.reasoning_effort}) and <= {a.max_judge_calls} judge calls ({a.judge}). Add --confirm-live.")
        print("---- prompt for", specs[0]["id"], "----\n" + M.build_prompt(specs[0]))
        return
    corpus = corpus_of_existing()
    for r in accepted(read(out / "attempts.jsonl")).values():
        corpus[r["id"]] = M.shingles(r["output"]["text"])
    state = ledger(out)
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda s: run_one(s, a, out, corpus, state), specs))
    print("ledger", ledger(out))


def cmd_status(a):
    out = Path(a.out)
    rows = read(out / "attempts.jsonl")
    acc = accepted(rows)
    best = {r["id"]: r for r in rows}
    best |= acc
    from collections import Counter
    print(ledger(out), Counter(r["status"] for r in best.values()), "judges", Counter(r.get("judge") for r in acc.values()),
          "planned", len(read(out / "plan.jsonl")))


def cmd_export(a):
    out = Path(a.out)
    specs = {s["id"]: s for s in read(out / "plan.jsonl")}
    ok = accepted(read(out / "attempts.jsonl"))
    pool_src = (json.loads((out / "seeds.json").read_text(encoding="utf-8")).get("pools") or {}).get("sources", []) \
        if (out / "seeds.json").exists() else []
    meta = []
    for sp in ("train", "eval"):
        samples = [M.to_sample(specs[i], r["output"]) for i, r in ok.items() if specs[i]["split"] == sp]
        n = export_eval(samples, out / f"{sp}.jsonl")
        print(sp, n)
    for i, r in ok.items():
        s = specs[i]
        meta.append({"id": i, "split": s["split"], "schema_id": s["schema_id"], "tags": s["tags"], "genre": s["genre"],
                     "domain": s["domain"], "gen_model": r["model"], "judge": r.get("judge"), "blind_f1": r.get("blind_f1"),
                     "n_chars": r["n_chars"], "seed_sources": [x["url"] for x in M.SEEDS["sources"]] + (
                         [x["url"] for x in pool_src] if "real_org_pool" in s else []),
                     "accessed": M.ACCESSED})
    (out / "meta.jsonl").write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in meta), encoding="utf-8")
    qa = quality_report(out)
    for md in (out / "README.md", card_path(out)):
        put_section(md, qa, *qa_markers(out.name))
    print(qa)


QA_BEGIN, QA_END = "<!-- QA:BEGIN (auto: build_hard_inss3.py export) -->", "<!-- QA:END -->"  # hard_inss3 (legacy)


def qa_markers(name: str) -> tuple[str, str]:
    """Per-batch markers, so several batches' QA sections can live in the one shared HF card."""
    return (QA_BEGIN, QA_END) if name == "hard_inss3" else (f"<!-- QA:BEGIN {name} -->", f"<!-- QA:END {name} -->")


def card_path(out: Path) -> Path:
    """The HF dataset card of the batch's repo (hf_datasets.json "cards"), else <out>/HF_CARD.md."""
    try:
        man = json.loads(Path("hf_datasets.json").read_text(encoding="utf-8"))
        repo = man["groups"][out.name]["repo"]
        return Path(man["cards"][repo])
    except (OSError, KeyError, ValueError):
        return out / "HF_CARD.md"
CHECKS = [
    "Gold values must occur character-for-character in the text (no normalisation, no attached prepositions).",
    "Each slot needs its minimum count of non-null values; distinct orgs per doc; ≥1 null slot next to a tempting value; ≥4 verbatim decoys "
    "(none equal to gold); no duplicate entities or ids.",
    "Long distance: ≥1 fact ≥1200 chars from its entity's other facts, and ≥2 records whose title / org / employer sits ≥1500 chars "
    "away (heading / roster).",
    "Tag features are enforced where measurable (e.g. adjacent id pair: ≥3 records with true id + another id-like number close by).",
    "E-mail metadata (From/To with dept + org) is verified against the text. No leakage words ('fictional', 'فرضی'). Length 4.5k-14k chars, "
    "Persian script ratio ≥0.5.",
    "Real public figures only as cited distractors (name + fact + host on one line); INSS / Iran International never gold.",
    "Novelty: 6-gram containment <0.08 against all INSS articles, hard_inss2 texts and the other accepted docs.",
    "Blind judge: a different model family (GPT Sol 6.2; generator = Sonnet 5.5) extracts from the text alone, with the "
    "production prompt and no gold. The doc is accepted only if strict F1 vs gold meets the threshold recorded for that verdict.",
]


def _issue_kind(s: str) -> str:
    s = re.sub(r"^r\d+\.", "", s.split(":")[0])
    return re.sub(r"^r\d+_", "", s)


def quality_report(out: Path) -> str:
    """Markdown QA section: rejection funnel, issue histogram and blind-judge agreement of the accepted docs."""
    from collections import Counter
    rows = read(out / "attempts.jsonl")
    specs = {s["id"]: s for s in read(out / "plan.jsonl")}
    acc = accepted(rows)
    gens = [r for r in rows if not r.get("rejudge") and r["status"] not in ERR]
    prov = sum(r["status"] == "provider_error" for r in rows)
    st = Counter(r["status"] for r in gens)
    novelty = sum(any(i.startswith("dup_of") for i in r.get("issues", [])) for r in gens)
    kinds = Counter(k for r in gens if r["status"] == "prog_fail" for k in {_issue_kind(i) for i in r["issues"]})
    jf = [r["blind_f1"] for r in gens if r["status"] == "judge_fail"]
    thresholds = sorted({r.get("min_f1", 0.70) for r in rows if "blind_f1" in r})
    threshold_note = ", ".join(f"{v:.2f}" for v in thresholds) or "-"
    f1 = sorted(r["blind_f1"] for r in acc.values())
    rej = [r for r in rows if r.get("rejudge")]
    by_schema = Counter(specs[i]["schema_id"] for i in acc if i in specs)
    split = Counter(specs[i]["split"] for i in acc if i in specs)
    pct = lambda a, b: f"{100 * a / b:.0f}%" if b else "-"  # noqa: E731
    beg, end = qa_markers(out.name)
    L = [beg, f"## Quality / reliability ({out.name})", "",
         f"Accepted **{len(acc)}** / {len(specs)} planned docs ({dict(split)}; {dict(by_schema)}). "
         f"These came from {len(gens)} generation attempts, so **{pct(len(gens) - len(acc), len(gens))} of candidates were "
         f"rejected** ({prov} provider errors were retried and are not counted).", "",
         "| stage | candidates rejected | share of attempts |", "|---|---|---|",
         f"| programmatic checks | {st['prog_fail']} | {pct(st['prog_fail'], len(gens))} |",
         f"| of which novelty (overlap with sources) | {novelty} | {pct(novelty, len(gens))} |",
         f"| blind judge F1 below threshold | {st['judge_fail']} | {pct(st['judge_fail'], len(gens))} |", "",
         f"Recorded blind-judge F1 thresholds: {threshold_note}.", ""]
    if f1:
        L += [f"**Blind judge agreement on accepted docs** (independent model re-extracts, strict F1 vs gold): "
              f"mean **{sum(f1) / len(f1):.3f}**, min {f1[0]:.3f}, median {f1[len(f1) // 2]:.3f}, "
              f"F1 = 1.0 on {pct(sum(x == 1.0 for x in f1), len(f1))}, ≥ 0.9 on {pct(sum(x >= 0.9 for x in f1), len(f1))}. "
              f"Judge-rejected candidates scored {('mean %.3f' % (sum(jf) / len(jf))) if jf else '-'}.", ""]
    if rej:
        L += [f"Re-judge with GPT Sol 6.2 of docs first judged by Terra: {len(rej)} re-judged, "
              f"{sum(r['status'] == 'ok' for r in rej)} confirmed.", ""]
    L += ["Generator of accepted docs: " + ", ".join(f"`{k}` {n}" for k, n in Counter(r["model"] for r in acc.values())
                                                      .most_common()) + " (Bedrock Sonnet 5.5 is the primary; "
          "`copilot-gpt-6.2-sol` is the fallback used only during Bedrock outages, so judge independence is weaker for "
          "those docs).", ""]
    if kinds:
        L += ["Top programmatic reject reasons: " + ", ".join(f"`{k}` {n}" for k, n in kinds.most_common(10)) + ".", ""]
    L += ["Every accepted doc passed all of these checks:", ""] + [f"- {c}" for c in CHECKS] + ["", end]
    return "\n".join(L)


def put_section(p: Path, sec: str, beg: str = QA_BEGIN, end: str = QA_END):
    t = p.read_text(encoding="utf-8") if p.exists() else ""
    if beg in t and end in t:
        t = t[:t.index(beg)] + sec + t[t.index(end) + len(end):]
    else:
        t = t.rstrip() + "\n\n" + sec + "\n"
    p.write_text(t, encoding="utf-8")


def cmd_preview(a):
    """Latest attempt per generated doc -> <out>/samples.jsonl + preds_judge.jsonl for viewer/server.py."""
    out = Path(a.out)
    specs = {s["id"]: s for s in read(out / "plan.jsonl")}
    rows = read(out / "attempts.jsonl")
    last = {r["id"]: r for r in rows if r.get("output")}
    last |= accepted(rows)
    samples, preds = [], []
    for i, r in sorted(last.items()):
        s = M.to_sample(specs[i], r["output"])
        s["genre"] = f"{specs[i]['genre']} | {specs[i]['domain']} | {r['status']} f1={r.get('blind_f1')} " \
                     f"{' '.join(r.get('issues') or [])}"
        samples.append(s)
        if r.get("blind_pred") is not None:
            preds.append({"id": i, "raw": json.dumps({"records": r["blind_pred"]}, ensure_ascii=False)})
    for name, rows in (("samples.jsonl", samples), ("preds_judge.jsonl", preds)):
        (out / name).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print("preview", len(samples), "->", out / "samples.jsonl")


def cmd_pilot(a):
    a.out, a.mock, a.n, a.limit = "data/hard_inss3_pilot_mock", True, 10, 10
    a.max_attempts = 1
    out = Path(a.out)
    for f in ("attempts.jsonl",):
        (out / f).unlink(missing_ok=True)
    cmd_plan(a)
    cmd_run(a)
    cmd_export(a)
    cmd_status(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "rejudge", "status", "export", "pilot", "preview"])
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--prefix", help="spec id prefix (default from --out: hard_inss4 -> inss4)")
    ap.add_argument("--pools", help="seed_pools.json (default <out>/seed_pools.json, else data/hard_inss3/)")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--judge", default=DEFAULT_JUDGE)
    ap.add_argument("--reasoning-effort", default=DEFAULT_REASONING_EFFORT)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-f1", type=float, default=DEFAULT_MIN_F1, dest="min_f1")
    ap.add_argument("--max-attempts", type=int, default=2, dest="max_attempts")
    ap.add_argument("--max-errors", type=int, default=3, dest="max_errors", help="provider errors per spec before it is skipped")
    ap.add_argument("--max-judge-calls", type=int, default=200, dest="max_judge_calls")
    ap.add_argument("--max-gen-calls", type=int, default=250, dest="max_gen_calls")
    ap.add_argument("--generation-responses", help="JSONL of pre-generated {id, raw} responses; requires --max-attempts 1")
    ap.add_argument("--confirm-live", action="store_true", dest="confirm_live")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    {"plan": cmd_plan, "run": cmd_run, "rejudge": cmd_rejudge, "status": cmd_status, "export": cmd_export, "pilot": cmd_pilot,
     "preview": cmd_preview}[a.cmd](a)


if __name__ == "__main__":
    main()
