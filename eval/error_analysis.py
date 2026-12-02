"""Slot-level error taxonomy for extraction predictions (uses the scorer's own record alignment + match()).

Every gold/pred slot disagreement is assigned exactly one category (first rule that fires, in this order):

  no_answer          output not parseable even after tolerant repair (e.g. thinking ran out of tokens)
  missed_record      a gold record has no aligned prediction (all its gold values are lost)
  extra_record       predicted record not aligned to any gold record (decoy entity / split / invented)
  decoy_value        predicted value equals a planted distractor (near date/org/location, old status, quoted email date)
  cross_record       predicted value belongs to ANOTHER gold record (bleeding / swapping between entities)
  missed_value       gold has a value, prediction is null
  spurious_value     gold is null (slot not stated), prediction fills it anyway (value is in the text)
  hallucinated       predicted value does not occur in the document (invented, translated, re-formatted)
  date_mismatch      date slot: both sides parse but resolve to different dates (calendar/format conversion)
  span_boundary      same value with a longer/shorter span than allowed (token overlap, below match leniency)
  wrong_value        any other in-text value of the right slot that is simply the wrong one
"""
from __future__ import annotations

from collections import Counter, defaultdict

from re_synth.hardcases import HARD_CASES
from re_synth.score import align, compact, in_text, match, norm, parse_date, parse_prediction_lenient, slot_types_for

HC_DESC = {**HARD_CASES, "H7c": "H7 variant: the shared org is stated only in the table caption"}

CATS = ["no_answer", "missed_record", "extra_record", "decoy_value", "cross_record", "missed_value", "spurious_value",
        "hallucinated", "date_mismatch", "span_boundary", "wrong_value"]
CAT_DESC = {c: line.split(None, 1)[1].strip() for c in CATS for line in __doc__.splitlines()
            if line.strip().startswith(c + " ")}


def _overlap(a, b) -> bool:
    ta, tb = set(norm(a).split()), set(norm(b).split())
    return bool(ta & tb)


def classify_sample(s: dict, raw: str) -> list[dict]:
    st = slot_types_for(s["schema_id"], inline=s.get("schema"))
    gold = s["gt"].get("records", [])
    decoys = s.get("decoys", [])
    tn, tc = norm(s["text"]), compact(s["text"])
    recs, valid, repair = parse_prediction_lenient(raw)
    errs = []

    def add(cat, slot=None, gold_v=None, pred_v=None, rec=None):
        errs.append({"id": s["id"], "lang": s["lang"], "schema": s["schema_id"], "hc": s.get("hard_cases", []),
                     "cat": cat, "slot": slot, "type": st.get(slot) if slot else None, "gold": gold_v, "pred": pred_v,
                     "record": rec, "repair": repair})

    if not valid:
        add("no_answer", gold_v=f"{sum(1 for g in gold for k in st if g.get(k) is not None)} gold values")
        return errs
    preds = recs or []
    pairs = align(preds, gold, st)
    used_p, used_g = {i for i, _ in pairs}, {j for _, j in pairs}

    def is_decoy(v, typ):
        return any(d.get("type") == typ and match(v, d.get("value"), typ) for d in decoys)

    for j, g in enumerate(gold):
        if j not in used_g:
            add("missed_record", gold_v=g.get("main_entity"), rec=j)
    for i, p in enumerate(preds):
        if i not in used_p:
            add("extra_record", pred_v=p.get("main_entity"), rec=i)
    for i, j in pairs:
        p, g = preds[i], gold[j]
        for k, typ in st.items():
            gv, pv = g.get(k), p.get(k)
            if gv is None and pv is None:
                continue
            if gv is not None and pv is not None and match(pv, gv, typ):
                continue
            if pv is None:
                add("missed_value", k, gv, pv, j)
            elif is_decoy(pv, typ):
                add("decoy_value", k, gv, pv, j)
            elif any(match(pv, o.get(k), typ) for jj, o in enumerate(gold) if jj != j and o.get(k) is not None):
                add("cross_record", k, gv, pv, j)
            elif gv is None:
                add("spurious_value" if in_text(pv, tn, tc) else "hallucinated", k, gv, pv, j)
            elif not in_text(pv, tn, tc):
                add("hallucinated", k, gv, pv, j)
            elif typ == "date" and parse_date(str(pv)) and parse_date(str(gv)):
                add("date_mismatch", k, gv, pv, j)
            elif _overlap(pv, gv):
                add("span_boundary", k, gv, pv, j)
            else:
                add("wrong_value", k, gv, pv, j)
    return errs


def analyze(samples: list[dict], preds: dict[str, str]) -> list[dict]:
    out = []
    for s in samples:
        if s["id"] in preds:
            out.extend(classify_sample(s, preds[s["id"]]))
    for e in out:
        e["root"] = root_cause(e)
    return out


# Root-cause groups (first matching rule), derived from manual review of the fine-tuned Qwen3-4B errors.
ROOTS = {
    "no_answer": "No final answer: thinking hit the token budget (looping), nothing to parse.",
    "list_header_propagation": "List/table header states the org once ('the following X belong to Y', table caption); "
                               "the model must copy it into every row (H6/H7c) but leaves it null or takes the "
                               "distractor column/caption instead.",
    "copy_error": "Value not copied verbatim: misspelling/transliteration of a name or place, foreign-script tokens "
                  "leaking in, or a value invented outright.",
    "span_convention": "Right value, wrong span: includes descriptive context ('returned to the warehouse fully', "
                       "'the conference center in Lod') or trims it; mostly an annotation-convention mismatch.",
    "multi_entity_bleeding": "Two+ entities in one document (H4): values swapped between records or bled into the "
                             "record that should stay null; or records split/merged/missed.",
    "distractor_or_role": "Took a nearby same-type distractor (other org/date/location, earlier status, quoted email "
                          "date) or swapped roles (supplier vs client).",
    "long_range_or_coref": "Value stated far from the entity, via pronoun/alias, or in the email header/quoted "
                           "thread (H2/H3/H5/H11) and the model left it null.",
    "null_slot_filled": "Slot not stated for this entity (H9) but the model filled it from elsewhere in the text.",
    "other_miss": "Other missed value.",
}


def root_cause(e: dict) -> str:
    c, hc = e["cat"], set(e["hc"])
    if c == "no_answer":
        return "no_answer"
    if c == "hallucinated":
        return "copy_error"
    if hc & {"H6", "H7c"} and e["type"] == "org" and c in ("missed_value", "decoy_value", "wrong_value"):
        return "list_header_propagation"
    if c == "span_boundary":
        return "span_convention"
    if c in ("cross_record", "missed_record", "extra_record"):
        return "multi_entity_bleeding"
    if c in ("decoy_value", "wrong_value", "date_mismatch"):
        return "distractor_or_role"
    if c == "spurious_value":
        return "null_slot_filled"
    if c == "missed_value":
        return "long_range_or_coref" if hc & {"H2", "H3", "H5", "H11"} else "other_miss"
    return "other_miss"


def summarize(errs: list[dict]) -> dict:
    by = lambda key: {c: dict(Counter(e[key] for e in errs if e["cat"] == c)) for c in CATS}  # noqa: E731
    hc = defaultdict(Counter)
    for e in errs:
        for h in e["hc"]:
            hc[e["cat"]][h] += 1
    return {"total": len(errs), "by_cat": dict(Counter(e["cat"] for e in errs)), "by_lang": by("lang"),
            "by_slot_type": by("type"), "by_hc": {c: dict(v) for c, v in hc.items()},
            "samples_with_errors": len({e["id"] for e in errs})}


# ---- adjudication layer: manual/LLM audit verdicts (outputs/audit/label_noise_audit.jsonl, see outputs/audit/adjudicate.py)
ADJ = {
    "gold_wrong": "(a) The gold value is wrong (e.g. a cancelled-event travel date, a previous location); the model may be right.",
    "gold_incomplete": "(b) Gold left the slot null although the text states a value.",
    "ambiguous": "(c) Slot definition / text allow both readings; not a model error.",
    "scorer_issue": "(e) Equivalent value judged wrong by the scorer (span boundary, placeholder dash as null).",
    "true_model_error": "(d) Real model error after reading the document; subtypes below.",
}
ADJ_SUB = ("missed", "wrong_value", "decoy", "normalization_format", "main_entity_mismatch")


def load_audit(path, set_name: str = "pilot") -> dict | None:
    """{(id, record, slot): [audit entries]} for one eval set, or None when there is no audit file."""
    import json
    from pathlib import Path
    p = Path(path) if path else None
    if not p or not p.exists():
        return None
    out = defaultdict(list)
    for line in p.open(encoding="utf-8"):
        o = json.loads(line)
        if o.get("set") == set_name:
            out[(o["id"], o.get("rec"), o["slot"])].append(o)
    return dict(out) or None


def audit_verdict(e: dict, model: str, audit: dict | None) -> dict | None:
    """Audit entry for one error: the same model's verdict, else a gold-side/scorer verdict (a/b/c/e) given for the
    same predicted value by another model's audit."""
    if not audit or not e.get("slot"):
        return None
    cands = audit.get((e["id"], e.get("record"), e["slot"]), [])
    same = [o for o in cands if o["model"] == model]
    if same:
        return same[0]
    pv = norm(e["pred"]) if e.get("pred") is not None else None
    for o in cands:
        if o["category"] in "abce" and (norm(o["pred"]) if o.get("pred") is not None else None) == pv:
            return o
    return None


def verdict_label(o: dict | None) -> str | None:
    if o is None:
        return None
    if o["category"] == "d":
        return f"true_model_error/{o.get('subtype') or 'other'}"
    return o["category_name"]


# ---- HTML error-analysis section for one model (used for the 27B-ft sections of every eval set)
def _key(e):
    return (e["id"], e["record"], e["slot"], e["cat"])


def render_model_errors(labels, errors, em, refs, link, hc_desc, audit=None, title="", lang_of=None, n_ex=12):
    """errors: {label: [error dict with 'root']}. em = model under analysis, refs = base labels to compare against."""
    import html
    esc = html.escape
    labels = [l for l in labels if l in errors]
    refs = [r for r in refs if r in errors]
    root_cnt = lambda l, r: sum(1 for e in errors[l] if e["root"] == r)  # noqa: E731
    h = f"<h3>{esc(title)}: root causes (slot errors; lower is better)</h3><table><tr><th>root cause</th>"
    highlight = ' style="background:#dbeafe"'
    h += "".join(f"<th{highlight if l == em else ''}>{esc(l)}</th>" for l in labels)
    h += "".join(f"<th>{esc(em)} &minus; {esc(r)}</th>" for r in refs) + "<th>he / fa / en</th><th>meaning</th></tr>"
    for r in ROOTS:
        if not any(root_cnt(l, r) for l in labels):
            continue
        cells = "".join(f"<td>{root_cnt(l, r)}</td>" for l in labels)
        for ref in refs:
            d = root_cnt(em, r) - root_cnt(ref, r)
            col = "#b91c1c" if d > 0 else "#15803d" if d < 0 else "#666"
            cells += f"<td style='color:{col};font-weight:600'>{d:+d}</td>"
        langs = " / ".join(str(sum(1 for e in errors[em] if e["root"] == r and e["lang"] == lg)) for lg in ("he", "fa", "en"))
        h += f"<tr><td class=g>{r}</td>{cells}<td>{langs}</td><td class=note>{esc(ROOTS[r])}</td></tr>"
    tot = "".join(f"<td><b>{len(errors[l])}</b></td>" for l in labels)
    dt = "".join(f"<td><b>{len(errors[em]) - len(errors[r]):+d}</b></td>" for r in refs)
    h += f"<tr><td class=g>total</td>{tot}{dt}<td></td><td></td></tr></table>"

    def rows(es, extra=None):
        out = ""
        for e in es[:n_ex]:
            v = audit_verdict(e, em, audit) if audit else None
            out += (f"<tr><td>{link(e['id'])}</td><td>{e['lang']}</td><td>{e['cat']}</td><td>{e['slot'] or ''}</td>"
                    f"<td class='v notranslate' translate=no>{esc(str(e['gold']))}</td>"
                    f"<td class='v notranslate' translate=no>{esc(str(e['pred']))}</td>"
                    + (f"<td class='v notranslate' translate=no>{esc(str(extra(e)))}</td>" if extra else "")
                    + f"<td>{' '.join(e['hc'])}</td>" + (f"<td>{esc(verdict_label(v) or '')}</td>" if audit else "") + "</tr>")
        return out
    hdr = lambda x="": ("<tr><th>id</th><th>lang</th><th>category</th><th>slot</th><th>gold</th><th>pred</th>" + x  # noqa: E731
                        + "<th>hard cases</th>" + ("<th>audited verdict</th>" if audit else "") + "</tr>")

    for ref in refs:  # errors the fine-tune makes where the base is right on that very slot
        def covered(e, other):  # other model errs on the same slot, or has a record-level error in this sample
            return any(o["id"] == e["id"] and (o["slot"] is None or (o["slot"] == e["slot"] and o["record"] == e["record"])) for o in other)
        by_id = {}
        for l_ in (em, ref):
            by_id[l_] = {}
            for o in errors[l_]:
                by_id[l_].setdefault(o["id"], []).append(o)
        cov = lambda e, l_: covered(e, by_id[l_].get(e["id"], []))  # noqa: E731
        reg = [e for e in errors[em] if not cov(e, ref)]
        fixed = [e for e in errors[ref] if not cov(e, em)]
        h += (f"<h3>Where {esc(em)} loses vs {esc(ref)}</h3><p>{len(reg)} slot errors are new (slot correct in {esc(ref)}); "
              f"{len(fixed)} {esc(ref)} errors are fixed by the fine-tune.</p><table><tr><th>root cause</th><th>new errors</th>"
              f"<th>fixed</th><th>net</th></tr>")
        for r in ROOTS:
            a_, b_ = sum(1 for e in reg if e["root"] == r), sum(1 for e in fixed if e["root"] == r)
            if a_ or b_:
                h += f"<tr><td class=g>{r}</td><td>{a_}</td><td>{b_}</td><td style='color:{'#b91c1c' if a_ > b_ else '#15803d'};font-weight:600'>{a_ - b_:+d}</td></tr>"
        h += "</table>"
        for r in ROOTS:
            es = [e for e in reg if e["root"] == r]
            if es:
                h += (f"<details><summary><b>{r}</b> &mdash; {len(es)} new vs {esc(ref)}</summary><table>{hdr()}{rows(es)}</table></details>")

    h += f"<h3>Examples per root cause ({esc(em)})</h3>"
    for r in ROOTS:
        es = [e for e in errors[em] if e["root"] == r]
        if not es:
            continue
        if audit:
            es = sorted(es, key=lambda e: audit_verdict(e, em, audit) is None)
        h += (f"<details><summary><b>{r}</b> ({len(es)}) &mdash; {esc(ROOTS[r])}</summary><table>{hdr()}{rows(es)}</table></details>")

    h += "<details><summary>Mechanical error categories</summary><table><tr><th>category</th>" + "".join(f"<th>{esc(l)}</th>" for l in labels) + "<th>meaning</th></tr>"
    for c in CATS:
        cnt = {l: sum(1 for e in errors[l] if e["cat"] == c) for l in labels}
        if any(cnt.values()):
            h += f"<tr><td class=g>{c}</td>" + "".join(f"<td>{cnt[l]}</td>" for l in labels) + f"<td class=note>{esc(CAT_DESC[c])}</td></tr>"
    return h + "</table></details>"
