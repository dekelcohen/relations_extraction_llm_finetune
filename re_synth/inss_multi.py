"""INSS-hard v3: long ORIGINAL Persian documents with relation-style slots (employed-by-org / employed-by-state /
supplier-org / loc-was / loc-now / loc-future). Plan, prompt, validation and novelty checks (pure python, no LLM).

No source article prose is used: seeds are only public names/places/orgs (see SEEDS) used as setting inspiration.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path

from .inject import script_ratio
from .schemas import INSS_V3_SCHEMAS
from .score import norm

POOLS_PATH = Path(__file__).resolve().parent.parent / "data" / "hard_inss3" / "seed_pools.json"

ACCESSED = "2026-11-19"
SEEDS = {
    "sources": [
        {"url": "https://www.iranintl.com/en", "accessed": ACCESSED,
         "used_facts": ["Iran International (London-based Persian-language broadcaster)", "Tehran", "Riyadh",
                        "Hossein Mohebbi (named on homepage)"], "verified_on_page": True},
        {"url": "https://www.inss.org.il/", "accessed": ACCESSED,
         "used_facts": ["INSS (Institute for National Security Studies)", "Danny Citrinowicz", "Hannah Presken",
                        "Avishai Sober", "Beijing", "Cairo"], "verified_on_page": True},
        {"url": "https://www.iranintl.com/en", "accessed": ACCESSED, "used_facts": ["Baghdad", "Qeshm",
                                                                                      "Peyman Farahavar"],
         "verified_on_page": False, "note": "given by the user; not seen on the homepage snapshot"},
    ],
    "places": ["تهران", "ریاض", "بغداد", "قشم", "پکن", "قاهره", "لندن", "دبی", "استانبول", "مسقط", "اربیل", "تل‌آویو"],
    # Real names only as clearly identified public-source references (name + source-attested fact + source host on the
    # same line); never as an entity of the gold, never with invented claims. Peyman Farahavar was not verified on the
    # source page, so he stays blocked.
    "real_people": ["Peyman Farahavar", "پیمان فرهاوند"],
    "references": [
        {"names": ["حسین محبی", "Hossein Mohebbi"], "fact": "سخنگوی سپاه پاسداران (طبق خبر)", "host": "iranintl.com",
         "url": "https://www.iranintl.com/en"},
        {"names": ["دنی سیترینوویچ", "Danny Citrinowicz", "هانا پرسکن", "Hannah Presken", "آویشای سوبر", "Avishai Sober"],
         "fact": "از نویسندگان تحلیل «The Iranian Network in the United Kingdom» (INSS Insight)", "host": "inss.org.il",
         "url": "https://www.inss.org.il/"},
    ],
    # May appear only as neutral context (venue / publisher / cc), never as a gold employer / supplier / buyer.
    "real_orgs": ["ایران اینترنشنال", "مؤسسه مطالعات امنیت ملی", "INSS", "Iran International"],
}

TAGS = {
    "far_title": "FAR TITLE: a person's job title / a deal's item description appears only in a roster, signature or "
                 "heading at least 1500 characters before (or after) the sentences where the same entity's other "
                 "facts are given; the later mentions use only the name.",
    "far_heading_org": "FAR HEADING: a heading, mid-document sub-title or metadata line ('Division: ...', 'Owner: ...', "
                       "'Location: ...') names the employer, state body, supplier, buyer or owner that governs the entries "
                       "1500+ characters below; it is not repeated next to the entries.",
    "id_distractors": "ID DISTRACTORS: message-ids, ticket numbers, invoice / PO numbers, phone numbers, another "
                      "person's staff number that look like the real id; only one number per entity is its true id.",
    "near_id_pair": "ADJACENT ID PAIR: for at least 3 records, the true id and a second id-like number (zip / postal code, "
                    "phone, national-card no., badge, room / ticket / invoice no.) appear in the SAME sentence close to the "
                    "main entity name, e.g. '<name> ... staff no. <id> ... lives at postal code <zip>'; only one is the gold id.",
    "date_distractors": "DATE DISTRACTORS: email Date headers, Jalali vs Gregorian dates, earlier/proposed dates "
                        "around the facts, so a date-looking value is never the answer by itself (no date slot is extracted, "
                        "but dates must be tempting around the location changes).",
    "loc_distractors": "LOCATION DISTRACTORS: sender signature city, meeting venue, birthplace / billing address, "
                       "transit city that are NOT the was/now/future base of the entity.",
    "org_distractors": "ORG DISTRACTORS: sponsors, regulators, former employers, subcontractors, carriers, forwarded-from "
                       "organizations and email-domain names next to the true employer / supplier / buyer.",
    "loc_timeline": "LOCATION TIMELINE: for several entities the was / now / future bases are given at different places "
                    "of a forwarded thread (earlier mail says was, later mail says now, last mail says future).",
    "state_vs_org": "STATE vs ORG: some people are employed by a state body, some by a non-state organization, and "
                    "some non-state employees are seconded / consulting for a state body (employed_by_state must stay null).",
    "supplier_swap": "SUPPLIER SWAP: a supplier was replaced, a proposed supplier was rejected, a subcontractor "
                     "delivers for the real supplier; only the current supplier counts.",
    "owner_vs_operator": "OWNER vs OPERATOR: some assets are owned by a state body and leased to / operated by a company "
                         "(or the reverse); a former owner, a broker, an insurer or a maintenance contractor is neither "
                         "the owner nor the operator.",
    "quoted_chain": "QUOTED CHAIN: '>'-quoted replies and corrections; the latest message supersedes earlier ones.",
    "table_far_header": "TABLE: a pipe-delimited text table (| a | b |) with 6+ rows whose column header appears only at "
                        "the top, including a 'previous' column and some empty cells.",
    "negation": "NEGATION / HYPOTHETICAL: a cancelled, rejected, 'might be' or 'if approved' move / supply whose value "
                "must not be extracted.",
    "coref": "COREFERENCE: some values are stated only via 'the same company', 'his former office', 'the latter site'.",
    "alias_mixed": "ALIASES + MIXED SCRIPT: organizations appear by full name and by abbreviation / Latin name; Persian and "
                   "ASCII digits are mixed; gold uses the form written at the fact itself.",
    "interleaved": "INTERLEAVED: facts about 2-3 entities alternate inside the same paragraphs.",
    "public_ref": "PUBLIC-SOURCE REFERENCE: one forwarded reading-list / press-clip line mentions one real public name "
                  "from the PUBLIC REFERENCES list below, written with its attested description and the source host on "
                  "the SAME line, as a distractor next to a city or organization. That real person is never an entity "
                  "of the records, and no other claim about them is made.",
}
ALWAYS = {"person_affiliation": ["far_title", "loc_timeline", "state_vs_org"],
          "supply_relation": ["far_heading_org", "loc_timeline", "supplier_swap"],
          "asset_custody": ["far_heading_org", "loc_timeline", "owner_vs_operator"]}
SCHEMA_ONLY_TAGS = {"supplier_swap": "supply_relation", "owner_vs_operator": "asset_custody"}
MIX = {"person_affiliation": 0.45, "supply_relation": 0.30, "asset_custody": 0.25}
# forced onto new specs by ensure_tags: tag -> min docs overall, or (tag, schema) -> min docs of that schema
MIN_TAG_DOCS = {"near_id_pair": 30, ("far_heading_org", "person_affiliation"): 35}
FAR_SLOTS = {"person_affiliation": ["role"], "supply_relation": ["supplier_org", "buyer_org"],
             "asset_custody": ["owner_org", "owner_state", "operator_org"]}
ORG_SLOT = {"person_affiliation": "employed_by_org", "supply_relation": "supplier_org", "asset_custody": "operator_org"}
FAR_TEXT = {"person_affiliation": "job title (role)", "supply_relation": "supplier / buyer organization",
            "asset_custody": "owner / operator organization"}
ID_LIKE_RE = re.compile(r"[A-Za-z]{0,5}[-/]?[0-9۰-۹][0-9۰-۹\-/]{3,}")
NEAR_ID_CHARS, MIN_NEAR_ID_PAIRS = 120, 3
GENRES = ["forwarded email chain (3-5 messages)", "internal weekly digest e-mail", "minutes of a coordination meeting "
          "sent as e-mail", "staff / operations roster memo with cover e-mail", "shared-inbox export of several threads",
          "newsletter e-mail with an attached summary"]
DOMAINS = {
    "person_affiliation": ["newsroom staffing between bureaus", "think-tank fellowship rotation", "university exchange "
                           "programme", "NGO field-office reassignments", "municipal liaison offices", "regional "
                           "conference secretariat", "translation and research desk", "state-company engineering staff "
                           "rotation between provinces", "provincial governorate liaison officers", "port and free-zone "
                           "operations staff"],
    "supply_relation": ["medical consumables for clinics", "solar generators for offices", "IT servers and networking",
                        "subtitling / translation services", "relief kits for a charity", "printing and paper",
                        "satellite imagery subscriptions", "water pumps for a municipality", "vehicles and spare parts "
                        "for a fleet", "industrial machinery and turbine parts", "agricultural tractors and equipment",
                        "household appliances for staff housing"],
    "asset_custody": ["municipal vehicle fleet transfers between depots", "office building leases and relocations",
                      "warehouse and depot handovers", "diesel / solar generators moved between sites",
                      "construction machinery between project sites", "university buildings and labs reassignment",
                      "port cranes, tugboats and containers", "hospital ambulances and mobile clinics",
                      "city bus fleet between depots", "agricultural machinery of rural cooperatives",
                      "newsroom vans and broadcast trucks", "guest-houses and staff housing blocks"],
}
MIN_NONNULL = {
    "person_affiliation": {"employed_by_org": 3, "employed_by_state": 2, "loc_was": 3, "loc_now": 4, "loc_future": 2,
                           "role": 4, "id_number": 4},
    "supply_relation": {"supplier_org": 4, "buyer_org": 3, "loc_was": 2, "loc_now": 3, "loc_future": 2, "ref_id": 3},
    "asset_custody": {"owner_org": 2, "owner_state": 2, "operator_org": 3, "loc_was": 2, "loc_now": 4, "loc_future": 2,
                      "asset_id": 4},
}
MIN_DISTINCT_SUPPLIERS = 2
DOC_MIN, DOC_MAX = 4500, 14000
EMAIL_RE = re.compile(r"(From|Subject|Message-ID|Date|To)\s*:", re.I)
LEAK_WORDS = ["فرضی", "خیالی", "fictional", "synthetic"]


def plan(n: int = 100, seed: int = 20261119, eval_frac: float = 0.3, mix: dict | None = None,
         prefix: str = "inss3") -> list[dict]:
    """Deterministic plan: schema mix (ids grouped by schema in MIX order), 70/30 split stratified by schema, varied
    tag sets / genres / domains / places."""
    rng = random.Random(seed)
    mix = mix or MIX
    counts = {k: round(n * v) for k, v in mix.items()}
    counts[list(mix)[0]] += n - sum(counts.values())
    sids = [sid for sid, c in counts.items() for _ in range(c)]
    optional = list(TAGS)
    specs, used_sig = [], set()
    tag_use = {t: 0 for t in TAGS}
    for i, sid in enumerate(sids):
        for _ in range(200):
            pool = [t for t in optional if t not in ALWAYS[sid] and SCHEMA_ONLY_TAGS.get(t, sid) == sid]
            pool.sort(key=lambda t: (tag_use[t], rng.random()))  # keeps tag coverage balanced
            tags = ALWAYS[sid] + rng.sample(pool[:8], rng.choice([3, 4, 5]))
            genre, dom = rng.choice(GENRES), rng.choice(DOMAINS[sid])
            sig = (sid, genre, dom, tuple(sorted(tags)))
            if sig not in used_sig:
                break
        used_sig.add(sig)
        for t in tags:
            tag_use[t] += 1
        specs.append({"id": f"{prefix}-{i:03d}", "schema_id": sid, "genre": genre, "domain": dom, "tags": sorted(tags),
                      "places": rng.sample(SEEDS["places"], 5), "n_records": rng.randint(6, 9),
                      "target_chars": rng.choice([5500, 6500, 7500, 8500]), "dup_key": hashlib.md5(
                          repr(sig).encode()).hexdigest()[:8]})
    for sid in set(sids):  # stratified split
        grp = [s for s in specs if s["schema_id"] == sid]
        rng.shuffle(grp)
        k = round(len(grp) * eval_frac)
        for j, s in enumerate(grp):
            s["split"] = "eval" if j < k else "train"
    return specs


def ensure_tags(specs: list[dict], seed: int = 20261119) -> list[dict]:
    """Add MIN_TAG_DOCS tags to randomly chosen specs (deterministic) until each tag is on at least the minimum."""
    rng = random.Random(seed)
    for key, k in MIN_TAG_DOCS.items():
        tag, sid = key if isinstance(key, tuple) else (key, None)
        grp = [s for s in specs if sid in (None, s["schema_id"])]
        lack = [s for s in grp if tag not in s["tags"]]
        need = k - (len(grp) - len(lack))
        for s in rng.sample(lack, max(0, min(need, len(lack)))):
            s["tags"] = sorted(s["tags"] + [tag])
    return specs


def load_pools(path: Path = POOLS_PATH) -> dict | None:
    """data/hard_inss3/seed_pools.json (real Iran-related places / orgs / names / products / public figures)."""
    return json.loads(Path(path).read_text(encoding="utf-8")) if Path(path).exists() else None


def enrich(spec: dict, pools: dict, seed: int = 20261119) -> dict:
    """Per-spec diverse seed sample (deterministic per id), stored in the plan row so generation never needs the pools."""
    rng = random.Random(f"{seed}-{spec['id']}")
    supply = spec["schema_id"] != "person_affiliation"
    home = [p for p in pools["places"] if p["kind"] != "foreign_city"]
    abroad = [p for p in pools["places"] if p["kind"] == "foreign_city"]
    np_ = pools["name_pools"]
    groups = rng.sample(sorted(np_), 3)
    names = {g: {"first": rng.sample(np_[g]["first_m"], 3) + rng.sample(np_[g]["first_f"], 2),
                 "last": rng.sample(np_[g]["last"], 4)} for g in groups}
    refs = [p for p in pools["distractor_people"] if p.get("verified_on_page")]
    return {**spec,
            "places": [p["fa"] for p in rng.sample(home, 5) + rng.sample(abroad, 2)],
            "real_org_pool": [o["fa"] for o in rng.sample(pools["state_bodies"], 3) + rng.sample(pools["nonstate_orgs"], 3)],
            "name_hints": names,
            "products": [f"{p['fa']} ({p['maker_fa']})" for p in rng.sample(pools["products"], 3 if supply else 1)],
            "refs": [{"names": r["names"], "fact": r["fact"], "host": r["host"], "url": r["url"]}
                     for r in rng.sample(refs, 2)]}


def spec_refs(spec: dict) -> list[dict]:
    return spec.get("refs") or SEEDS["references"]


def _seed_block(spec: dict) -> str:
    """Prompt lines for the people / organization policy (enriched specs: real orgs mixed in; legacy: all fictional)."""
    if not spec.get("real_org_pool"):
        return ("Use fictional people and fictional organizations;\nreal cities and generic state bodies (ministries, "
                "municipalities) are fine.")
    hints = "; ".join(f"{g}: first names {'، '.join(v['first'])} / surnames {'، '.join(v['last'])}"
                      for g, v in spec["name_hints"].items())
    return f"""People are fictional: build their names by freely combining these first names and surnames from different Iranian
communities (mix them, add others of the same style; never a known public figure's full name): {hints}.
REAL ORGANIZATIONS: {', '.join(spec['real_org_pool'])}. Use real organizations (these, written exactly, or their usual
abbreviations) for about HALF of the employer / state-body / supplier / buyer / owner / operator values and as distractors; the other half are invented
but realistic Iranian organizations. Facts about real organizations stay routine (staff moves, deliveries, office locations).
Iranian-made products that may appear as supplied / used items: {', '.join(spec['products'])}."""


FAR_STYLES = [
    "TOP HEADING: a report title / letterhead / section heading at the start ('Report from <org>:', 'Staff of <body> - Q3 list') "
    "governs the entries far below it.",
    "MID-DOC SUB-TITLE: a sub-heading half-way through the document (in a later message or an attachment) opens a new "
    "section ('-- <org> / Bushehr site --') and governs the entries 20+ lines further down.",
    "TOP METADATA BLOCK: key-value lines at the top of a message or form ('Location: <place>', 'Division: <org unit>', "
    "'Owner: <org>', 'Project: ...') that apply to the entries listed much later in that message.",
    "MID-DOC METADATA BLOCK: a forwarded form / attachment header in the middle of the document with key-value lines "
    "('Division: ...', 'Site: ...', 'Operator: ...') applying to entries that come 20+ lines later.",
    "PLAIN FAR MENTION: no heading at all; the value appears once in running prose next to the entity name ('<name>, the "
    "procurement head at <org>, ...'), and the entity's other facts come many paragraphs later by name only.",
    "VALUE AFTER FACTS: the facts come first by name; the value appears only much later (closing roster, appendix table, "
    "signature list or a late correction).",
]


def _far_styles(spec: dict) -> str:
    """Two distance styles per doc (deterministic per id) so far values are not always a heading at the top."""
    rng = random.Random(f"far-{spec['id']}")
    return "\n".join(f"- {s}" for s in rng.sample(FAR_STYLES, 2))


def _far_employer_line(spec: dict) -> str:
    if spec["schema_id"] != "person_affiliation" or "far_heading_org" not in spec["tags"]:
        return ""
    return ("FAR EMPLOYER: for at least 2 people the employer (employed_by_org or employed_by_state) is named ONLY ONCE, in a\n"
            "heading / sub-title / metadata line ('Division: ...', 'Report from <org>:') or a single prose mention, and 20+ lines\n"
            "(1500+ characters) away the person's facts are given by name ('<name> said ... moved to ...') without repeating\n"
            "the employer near them.\n")


def build_prompt(spec: dict) -> str:
    sch = INSS_V3_SCHEMAS[spec["schema_id"]]
    slots = ", ".join(f'"{s.name}": ...' for s in sch.slots)
    tags = "\n".join(f"- {TAGS[t]}" for t in spec["tags"])
    refs = ""
    if "public_ref" in spec["tags"]:
        refs = "PUBLIC REFERENCES (use at most one; copy name, description and host exactly):\n" + "\n".join(
            f"- {r['names'][0]} | {r['fact']} | {r['host']}" for r in spec_refs(spec))
    return f"""You write ONE long, realistic, ORIGINAL Persian (Farsi) document used to test information extraction. It must look like a
real messy work document (think-tank / media / NGO / procurement office correspondence), NOT a toy example.
Everything is invented. Write it entirely yourself; do not quote or paraphrase any existing article.

Genre: {spec['genre']}. Topic: {spec['domain']}. Length: about {spec['target_chars']} Persian characters (at least 5000).
Settings (use these cities/places, plus others as distractors): {', '.join(spec['places'])}.
Start with e-mail-like metadata: From:, To:, Cc:, Date:, Subject:, Message-ID: (maybe X-Ticket:). The first From: and To: lines must each
contain the person's display name, their DEPARTMENT and their ORGANIZATION (e.g. "From: <name> – <department>, <org> <addr@example.org>").
Report them in "email_meta" copied verbatim. Later messages repeat such headers. {_seed_block(spec)}
Content must be routine and non-harmful (no violence, no
wrongdoing, no defamation, no operational security detail). Never use words like 'fictional'/'فرضی' inside the text.
Long-distance information: for at least 2 records the {FAR_TEXT[spec['schema_id']]}
is written exactly ONCE, 1500+ characters (20+ lines) away from every sentence that gives that entity's other facts (locations,
employer). Those other mentions use the name only: never repeat that value in a signature block, e-mail header, quoted reply or
parenthesis anywhere near them. Realise the distance in these ways (mix them; not only at the top of the document):
{_far_styles(spec)}
{_far_employer_line(spec)}{refs}

Schema (one record per distinct main entity of type "{sch.main_type}"; target {spec['n_records']} records):
{sch.main_definition}
""" + "\n".join(f"- {s.name} ({s.type}): {s.definition}" for s in sch.slots) + f"""

Multiplicity requirements (really occur in the text): at least {MIN_NONNULL[spec['schema_id']]} non-null values per slot
across the records, with several distinct organizations; at least one record has a null slot although a tempting same-type value
sits nearby; every slot value is stated for the entity it governs (inherited-from-heading values count).
Required difficulty features (all must occur, scattered across the whole document, not only near the start):
{tags}

Gold rules: values copied CHARACTER-BY-CHARACTER from the final text (no normalization, no attached prepositions such as
'در'/'به'/'از' or the suffix 'را'); "main_entity" is the entity's name exactly as written. Latest / confirmed facts only.
"decoys" = at least 6 tempting wrong values present verbatim (slot, value, role in English, record index).
Output ONLY one JSON object: {{"text": "...", "email_meta": {{"from": {{"name": ..., "dept": ..., "org": ...}}, "to": {{"name": ..., "dept": ..., "org": ...}}}}, "records": [{{"main_entity": ..., {slots}}}], "decoys": [{{"slot": ..., "value": ..., "role": ..., "record": <idx>}}], "features": {{"<tag>": "<where>"}}}}"""


def _pos(text: str, val) -> list[int]:
    return [m.start() for m in re.finditer(re.escape(val), text)] if isinstance(val, str) and val else []


def _far_gap(text: str, rec: dict, slot: str, fact_slots: list[str], pair: int = 60, near: int = 300) -> int | None:
    """Distance from `slot`'s value to the entity's fact mentions: name occurrences with another of the record's values
    within `near` chars. Name occurrences within `pair` chars of the value itself (the roster / signature / heading line
    that introduces it) are not fact mentions. None if the value or no fact mention is found."""
    vpos = _pos(text, rec.get(slot))
    fpos = [q for k in fact_slots if k != slot for q in _pos(text, rec.get(k))]
    anchors = [p for p in _pos(text, rec.get("main_entity"))
               if all(abs(p - v) > pair for v in vpos) and any(abs(p - q) <= near for q in fpos)]
    return min(abs(a - v) for a in anchors for v in vpos) if vpos and anchors else None


def distance_deficits(spec: dict, text: str, recs: list[dict]) -> dict[str, int]:
    """Measure how many characters short each distance requirement is.
    A missing qualifying anchor ranks worse than any measured gap.
    """
    sch = INSS_V3_SCHEMAS[spec["schema_id"]]
    facts = [s.name for s in sch.slots if s.name != sch.id_slot]
    gaps = [{k: _far_gap(text, r, k, facts) for k in facts if r.get(k)} for r in recs]

    def deficit(values, threshold, required):
        ordered = sorted((g for g in values if g is not None), reverse=True)
        return max(0, threshold - ordered[required - 1]) if len(ordered) >= required else threshold + 1

    def far_records(slots):
        return (max((r[k] for k in slots if r.get(k) is not None), default=None) for r in gaps)

    far_slots = FAR_SLOTS[spec["schema_id"]]
    deficits = {
        "no_long_distance_fact": deficit((g for r in gaps for g in r.values()), 1200, 1),
        f"few_far_{'_'.join(far_slots)}": deficit(far_records(far_slots), 1500, 2),
    }
    if _far_employer_line(spec):
        deficits["few_far_employer"] = deficit(far_records(("employed_by_org", "employed_by_state")), 1500, 2)
    return deficits


def check_doc(spec: dict, o: dict, doc_min: int = DOC_MIN) -> list[str]:
    """Programmatic validation of a generated candidate {text, records, decoys}. Empty list = pass."""
    sch = INSS_V3_SCHEMAS[spec["schema_id"]]
    t, recs = o.get("text"), o.get("records")
    if not isinstance(t, str) or not isinstance(recs, list) or not recs:
        return ["no_json"]
    iss, names = [], ["main_entity"] + [s.name for s in sch.slots]
    nt = norm(t)
    if not doc_min <= len(t) <= DOC_MAX:
        iss.append(f"length:{len(t)}")
    if script_ratio(t, "fa") < 0.5:
        iss.append("script_ratio")
    if len(EMAIL_RE.findall(t)) < 4:
        iss.append("no_email_metadata")
    if any(w in t.lower() for w in LEAK_WORDS):
        iss.append("fiction_leak")
    if any(p in t for p in SEEDS["real_people"]):
        iss.append("real_person_name")
    iss += reference_issues(t, recs, spec_refs(spec))
    iss += email_issues(t, o.get("email_meta"))
    for i, r in enumerate(recs):
        if not isinstance(r, dict) or set(r) != set(names):
            iss.append(f"r{i}_keys")
            continue
        for k in names:
            v = r[k]
            if v is None:
                continue
            if not isinstance(v, str) or not v.strip() or (v not in t and norm(v) not in nt):
                iss.append(f"r{i}.{k}_not_in_text")
            elif k in ("employed_by_org", "supplier_org", "buyer_org", "owner_org", "operator_org") and any(
                    ro.lower() in v.lower() for ro in SEEDS["real_orgs"]):
                iss.append(f"r{i}.{k}_real_org")
    if iss and any(i.endswith("_keys") for i in iss):
        return sorted(set(iss))
    if len({norm(r["main_entity"]) for r in recs}) < len(recs):
        iss.append("dup_main")
    ids = [norm(r.get(sch.id_slot)) for r in recs if r.get(sch.id_slot)]
    if len(set(ids)) < len(ids):
        iss.append("dup_id")
    if not any(any(r[s.name] is None for s in sch.slots) for r in recs):
        iss.append("no_null")
    for k, m in MIN_NONNULL[spec["schema_id"]].items():
        if sum(1 for r in recs if r.get(k)) < m:
            iss.append(f"few_{k}")
    org_slot = ORG_SLOT[spec["schema_id"]]
    if len({norm(r[org_slot]) for r in recs if r.get(org_slot)}) < MIN_DISTINCT_SUPPLIERS:
        iss.append(f"few_distinct_{org_slot}")
    if not 4 <= len(recs) <= 14:
        iss.append(f"n_records:{len(recs)}")
    dec = [d for d in o.get("decoys") or [] if isinstance(d, dict) and isinstance(d.get("value"), str)]
    ok_d = [d for d in dec if d["value"] in t or norm(d["value"]) in nt]
    if len(ok_d) < 4:
        iss.append("decoys<4")
    for d in ok_d:
        rr = d.get("record")
        if isinstance(rr, int) and 0 <= rr < len(recs) and isinstance(recs[rr], dict) \
                and norm(recs[rr].get(d.get("slot"))) == norm(d["value"]):
            iss.append("decoy_is_gold")
    iss.extend(k for k, gap in distance_deficits(spec, t, recs).items() if gap)
    if "near_id_pair" in spec.get("tags", []) and near_id_pairs(t, recs, sch.id_slot) < MIN_NEAR_ID_PAIRS:
        iss.append("few_near_id_pairs")
    return sorted(set(iss))


def near_id_pairs(text: str, recs: list, id_slot: str) -> int:
    """Records whose gold id has another id-like number within NEAR_ID_CHARS and the main entity within 300 chars."""
    n = 0
    for r in recs:
        gid, name = r.get(id_slot), r.get("main_entity")
        if not gid or not name:
            continue
        for p in _pos(text, gid):
            win = text[max(0, p - NEAR_ID_CHARS): p + len(gid) + NEAR_ID_CHARS]
            others = [m.group() for m in ID_LIKE_RE.finditer(win) if m.group() not in gid and gid not in m.group()]
            if others and any(abs(q - p) <= 300 for q in _pos(text, name)):
                n += 1
                break
    return n


def reference_issues(text: str, recs: list, refs: list[dict] | None = None) -> list[str]:
    """Real names are allowed only on a line that carries the source host and the attested description."""
    iss = []
    lines = text.split("\n")
    gold = " ".join(str(v) for r in recs if isinstance(r, dict) for v in r.values() if v)
    for ref in refs or SEEDS["references"]:
        for nm in ref["names"]:
            if nm in gold:
                iss.append("real_name_in_gold")
            for ln in lines:
                if nm in ln and ref["host"] not in ln:
                    iss.append("real_name_without_source")
    return sorted(set(iss))


def email_issues(text: str, meta) -> list[str]:
    """Sender / recipient name, department and org must be given and appear in the first From: / To: lines."""
    if not isinstance(meta, dict):
        return ["no_email_meta"]
    iss = []
    for key, hdr in (("from", "From"), ("to", "To")):
        m = meta.get(key)
        line = next((ln for ln in text[:3000].split("\n") if re.match(rf"\s*{hdr}\s*:", ln, re.I)), None)
        if not isinstance(m, dict) or line is None:
            iss.append(f"no_{key}_line")
            continue
        for f in ("name", "dept", "org"):
            if not isinstance(m.get(f), str) or not m[f].strip() or m[f] not in line:
                iss.append(f"{key}_{f}_not_in_header")
    return iss


def shingles(text: str, n: int = 6) -> set[int]:
    w = norm(text).split()
    return {hash(" ".join(w[i:i + n])) for i in range(max(0, len(w) - n + 1))}


def containment(a: set[int], b: set[int]) -> float:
    return len(a & b) / max(1, min(len(a), len(b)))


def novelty_issues(text: str, corpus: dict[str, set[int]], thr: float = 0.08) -> list[str]:
    """Reject docs whose word 6-grams overlap an existing doc (existing INSS or an earlier v3 doc)."""
    sh = shingles(text)
    return [f"dup_of:{k}:{c:.2f}" for k, v in corpus.items() if (c := containment(sh, v)) >= thr]


def to_sample(spec: dict, o: dict) -> dict:
    sch = INSS_V3_SCHEMAS[spec["schema_id"]]
    names = {s.name: s.type for s in sch.slots}
    dec = [{"slot": d.get("slot"), "type": names.get(d.get("slot"), "text"), "value": d["value"],
            "role": d.get("role", ""), "record": d.get("record", 0), "placement": "near"}
           for d in o.get("decoys") or [] if isinstance(d, dict) and d.get("value")]
    return {"id": spec["id"], "lang": "fa", "format": "text", "schema_id": spec["schema_id"], "text": o["text"],
            "gt": {"records": o["records"]}, "decoys": dec, "email_meta": o.get("email_meta"),
            "hard_cases": ["INSS", "INSS_v3"] + spec["tags"]}
