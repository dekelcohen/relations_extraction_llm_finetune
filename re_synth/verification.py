"""Build offline verification data from typed record GT and saved extractor outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import chain
from pathlib import Path

from .schemas import schema_of
from .score import aggregate, match, match_strength, norm, parse_prediction_lenient, prf, score_sample

ROOT = Path(__file__).resolve().parents[1]
SOURCES = ("data/synth_hefa/samples_fa.jsonl", "data/synth_hefa/samples_he.jsonl",
           "data/stage_2_RL_GRPO/grpo_train.jsonl")
EXCLUSIONS = ("data/pilot/samples_corrected.jsonl", "data/stage_2_RL_GRPO/grpo_dev.jsonl",
              "data/test_long/test_long.jsonl")
OPTIONAL_EXCLUSIONS = ("data/hard_inss/dev.jsonl", "data/hard_inss3/eval.jsonl",
                       "data/hard_inss3_distance_mix/test.jsonl")
UNSAFE_FAMILIES = {"pilot", "test_long", "hard_inss", "hard_inss3", "raw"}
_normalized_text = lru_cache(maxsize=32)(norm)


@dataclass
class Document:
    """Canonical source record used for candidate construction.

    Attributes:
        id: Source document ID.
        family: Known grouping key for variants or translations.
        source: Input artifact name.
        text: Original document used as evidence.
        lang: Language code.
        schema: Schema identifier.
        entity_type: Expected main entity type.
        slots: Mapping from semantic roles to scalar value types.
        aliases: Accepted extractor keys mapped to canonical roles.
        records: Ground-truth entity records.
        decoys: Labeled distractors with target record and role.
        usable: Whether upstream quality checks passed.
    """

    id: str
    family: str
    source: str
    text: str
    lang: str
    schema: str
    entity_type: str
    slots: dict
    aliases: dict
    records: list
    decoys: list
    usable: bool


def _digest(*parts) -> str:
    """Hash structured keys for deterministic grouping and opaque candidate IDs.
    Serialize with stable separators so adjacent fields cannot collide by concatenation.

    Args:
        *parts: JSON-serializable components of the key.
    """
    return hashlib.sha256(json.dumps(parts, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _jsonl(path: str) -> list[dict]:
    """Read an existing local input without downloading missing data.
    Resolve registered paths through the repository's local-source resolver.

    Args:
        path: Local fixture path or repo-relative managed dataset path.
    """
    from train.hf_data import resolve_path, source

    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    if not p.is_file():
        raise FileNotFoundError(p)
    if source() == "local":
        p = Path(resolve_path(p))
    with p.open(encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def _document(row: dict, source: str) -> Document:
    """Normalize native sample rows and GRPO exports to one document schema.
    Derive a conservative grouping key when only synthetic IDs are available.

    Args:
        row: Source JSONL object with text and GT records.
        source: Artifact path retained as provenance.
    """
    meta = row.get("meta") or {}
    sid = str(row["id"])
    parent = (meta.get("chunk") or {}).get("parent") or sid.split("#", 1)[0]
    family = (row.get("family_id") or meta.get("family_id") or row.get("source_id")
              or meta.get("source_id") or re.sub(r"^(?:fa|he|en)-", "", parent))
    spec = schema_of({**meta, **row})
    gt = row["gt"]
    decoys = row.get("decoys") or []
    return Document(sid, str(family), source, row["text"], row.get("lang") or meta["lang"], spec.id,
                    spec.main_type, {slot.name: slot.type for slot in spec.slots},
                    {key: slot.name for slot in spec.slots for key in [slot.name, *slot.aliases]},
                    (json.loads(gt) if isinstance(gt, str) else gt)["records"],
                    json.loads(decoys) if isinstance(decoys, str) else decoys,
                    (row.get("qc") or {}).get("status") not in {"fail", "ambiguous"})


def _features(text: str) -> set[str]:
    """Represent a document as normalized four-token shingles for leakage screening.
    Remove superficial case and punctuation differences without translating content.

    Args:
        text: Original document including formatting markup where present.
    """
    words = norm(text).split()
    return {" ".join(words[i:i + 4]) for i in range(max(1, len(words) - 3))}


def _simhash(features: set[str]) -> int:
    """Summarize shingles for cheap near-duplicate candidate lookup.
    Exact Jaccard similarity is checked separately before joining families.

    Args:
        features: Normalized token shingles from one document.
    """
    scores = [0] * 64
    for shingle in features:
        key = int(_digest(shingle)[:16], 16)
        for i in range(64):
            scores[i] += 1 if key & (1 << i) else -1
    return sum(1 << i for i, count in enumerate(scores) if count > 0)


def _families(docs: list[Document]) -> list[int]:
    """Union known families, exact duplicates, and high-overlap duplicate candidates.
    Index SimHash bands to avoid a quadratic comparison of all source documents.

    Args:
        docs: Training and excluded documents considered together.
    """
    parent = list(range(len(docs)))

    def find(i: int) -> int:
        """Find the representative for a document.
        Compress the traversed path to keep repeated lookups cheap.

        Args:
            i: Index in the document list.
        """
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    known, exact, bands = {}, {}, defaultdict(list)
    features = []
    for i, doc in enumerate(docs):
        shingles = _features(doc.text)
        features.append(shingles)
        normalized = _digest(norm(doc.text))
        related = {known.setdefault(doc.family, i), exact.setdefault(normalized, i)}
        hashed = _simhash(shingles)
        candidates = set()
        for b in range(8):
            bucket = bands[b, (hashed >> (8 * b)) & 255]
            candidates.update(bucket)
            bucket.append(i)
        for j in candidates:
            if len(shingles & features[j]) >= 0.9 * len(shingles | features[j]):
                related.add(j)
        for j in related:
            a, b = sorted((find(i), find(j)))
            parent[b] = a
    return [find(i) for i in range(len(docs))]


def _values(value) -> list:
    """Expand a potentially multivalued slot into individual candidate values.
    Null and blank values are not candidate claims.

    Args:
        value: Source field value or list of field values.
    """
    return [v for v in (value if isinstance(value, list) else [value])
            if isinstance(v, (str, int, float)) and not isinstance(v, bool) and norm(v)]


@lru_cache(maxsize=128)
def _span(text: str, value) -> list[int] | None:
    """Locate a unique verbatim mention in the original document.
    Leave offsets unset when a mention is repeated or only matches after normalization.

    Args:
        text: Original source text.
        value: Candidate scalar to locate.
    """
    if value is None:
        return None
    hits = re.finditer(r"(?<!\w)" + re.escape(str(value)) + r"(?!\w)", text, re.IGNORECASE)
    first = next(hits, None)
    return list(first.span()) if first is not None and next(hits, None) is None else None


def _find_entity(doc: Document, entity) -> list[dict]:
    """Find gold records independently of candidate slot agreement.
    Only exact normalized scalar identity can establish a known main entity.

    Args:
        doc: Ground-truth source document.
        entity: Extracted or gold main-entity mention.
    """
    return [rec for rec in doc.records if norm(entity) in {norm(v) for v in _values(rec.get("main_entity"))}]


def _grounded(text: str, value) -> bool:
    """Check for a contiguous normalized mention without loose token scattering.
    Use boundary-delimited normalized text to avoid matching substrings of other names.

    Args:
        text: Original document text.
        value: Nonempty candidate scalar.
    """
    phrase = norm(value)
    return bool(phrase and f" {phrase} " in f" {_normalized_text(text)} ")


def _verdict(doc: Document, entity, slot: str | None, value) -> tuple[bool | None, str]:
    """Label one claim using entity identity and typed slot membership.
    Leave ambiguous entity aliases, repeated identities, and incomplete slots unresolved.

    Args:
        doc: Document with known records and slot types.
        entity: Candidate main-entity mention.
        slot: Canonical slot role, or None for an entity-only check.
        value: Candidate relation value, ignored for entity-only checks.
    """
    records = _find_entity(doc, entity)
    if not records:
        fuzzy = any(match(entity, v) or match(v, entity)
                    for r in doc.records for v in _values(r.get("main_entity")))
        if not fuzzy and not _grounded(doc.text, entity):
            return False, "The proposed entity is not stated in the source."
        return None, "The proposed entity could not be tied to a unique gold identity."
    if not _grounded(doc.text, entity):
        return None, "The gold identity could not be grounded in the source."
    if slot is None:
        return True, "The source identifies this entity as the subject of a record."
    gold = [_values(rec.get(slot)) for rec in records]
    typ = doc.slots[slot]
    matches = [any(match_strength(value, v, typ) == 1 for v in vals) for vals in gold]
    if all(matches):
        return True, "The source associates this value with the entity in the specified role."
    if (any(matches) or len(records) != 1
            or any(match(value, v, typ) or match(v, value, typ) for vals in gold for v in vals)):
        return None, "The candidate may refer to another mention of this entity or a variant of the annotated value."
    if not _grounded(doc.text, value):
        return False, "The proposed slot value is not stated in the source."
    if not gold[0]:
        return None, "The annotation does not establish whether the in-source value fills this slot."
    return False, "The source associates a different value with this entity in the specified role."


def _candidate(doc: Document, entity, slot: str | None, value, label: bool | None, reason: str,
               origin: str, entity_type: str | None = None) -> dict:
    """Serialize a candidate with provenance, evidence offsets, and distance.
    Compute distance only when both mentions have unique verbatim anchors.

    Args:
        doc: Original document and ground truth.
        entity: Candidate subject mention.
        slot: Semantic slot role, or None for an entity check.
        value: Candidate relation value.
        label: Binary GT, or None for an unresolved frozen candidate.
        reason: Brief evidence-based reason or unresolved status.
        origin: Candidate generation channel.
        entity_type: Optional proposed entity type for type checks.
    """
    ep, vp = _span(doc.text, entity), _span(doc.text, value)
    gap = max(ep[0] - vp[1], vp[0] - ep[1], 0) if ep and vp else None
    section_gap = None
    if gap is not None:
        left, right = sorted((ep, vp))
        section_gap = doc.text[left[1]:right[0]].count("\n")
    et = entity_type or doc.entity_type
    return {
        "id": _digest(doc.source, doc.id, et, entity, slot, value)[:24],
        "document_id": doc.id, "source": doc.source, "text": doc.text, "lang": doc.lang, "schema": doc.schema,
        "kind": "entity" if slot is None else "relation", "entity": entity, "entity_type": et,
        "slot": slot, "value": value, "value_type": doc.slots.get(slot), "label": label, "reason": reason,
        "evidence": {"entity": ep, "value": vp}, "distance_chars": gap, "distance_lines": section_gap,
        "origin": origin,
    }


def _gold_candidates(doc: Document) -> list[dict]:
    """Construct verified positives and difficult negatives from explicit annotations.
    Keep label generation offline and guard against cross-record or multivalue collisions.

    Args:
        doc: Source document with typed records and planted decoys.
    """
    rows = []
    for i, rec in enumerate(doc.records):
        for name in _values(rec.get("main_entity")):
            if not _grounded(doc.text, name):
                continue
            rows.append(_candidate(doc, name, None, None, True,
                                   "The source identifies this entity as a record subject.", "gold"))
            wrong_type = {"person": "vehicle", "vehicle": "person"}.get(doc.entity_type)
            if wrong_type and _span(doc.text, name):
                rows.append(_candidate(doc, name, None, None, False,
                                       f"The source describes this entity as {doc.entity_type}, not {wrong_type}.",
                                       "type_swap", wrong_type))
            for role, typ in doc.slots.items():
                for value in _values(rec.get(role)):
                    label, reason = _verdict(doc, name, role, value)
                    if label is True and _grounded(doc.text, value):
                        rows.append(_candidate(doc, name, role, value, True, reason, "gold"))
                if len(_find_entity(doc, name)) != 1:
                    continue
                negatives = [(v, "decoy") for d in doc.decoys if d.get("record") == i
                             and d.get("slot") == role and d.get("type") == typ for v in _values(d.get("value"))]
                if _values(rec.get(role)):
                    negatives += [(v, "cross_record") for j, other in enumerate(doc.records) if i != j
                                  for v in _values(other.get(role))]
                    negatives += [(v, "wrong_role") for other, other_type in doc.slots.items()
                                  if other != role and other_type == typ for v in _values(rec.get(other))]
                for value, origin in negatives:
                    if not _grounded(doc.text, value) or any(
                        match(value, positive, typ) or match(positive, value, typ)
                        for positive in _values(rec.get(role))
                    ):
                        continue
                    reason = {
                        "decoy": "The source mentions this distractor, not as the entity's value for this role.",
                        "cross_record": "The value belongs to a different source record.",
                        "wrong_role": "The source links this value to the entity in a different role.",
                    }[origin]
                    rows.append(_candidate(doc, name, role, value, False, reason, origin))
    return _dedup(rows)


def _dedup(rows: list[dict]) -> list[dict]:
    """Collapse repeat proposals for the same candidate and discard label conflicts.
    Keep the first evidence description for identical claims with consistent labels.

    Args:
        rows: Candidate dictionaries for one document or split.
    """
    out, conflicts = {}, set()
    for row in rows:
        previous = out.setdefault(row["id"], row)
        if previous["label"] != row["label"]:
            conflicts.add(row["id"])
        elif "record_indices" in row:
            previous["record_indices"] = sorted(set(previous.get("record_indices", ())) | set(row["record_indices"]))
    return [row for cid, row in out.items() if cid not in conflicts]


def _predicted(doc: Document, raw, origin: str) -> tuple[list[dict], str]:
    """Convert saved extractor output into fixed entity and per-value candidates.
    Preserve failed/malformed output status rather than inventing negative rows.

    Args:
        doc: Source document against which claims are judged.
        raw: Saved extractor response accepted by the repo parser.
        origin: Run/model label used as provenance.
    """
    records, valid, repair = parse_prediction_lenient(raw)
    if not valid:
        return [], "invalid_prediction"
    rows = []
    for i, rec in enumerate(records or []):
        for entity in _values(rec.get("main_entity")):
            label, reason = _verdict(doc, entity, None, None)
            rows.append(_candidate(doc, entity, None, None, label, reason, origin) | {"record_indices": [i]})
            for key, raw_value in rec.items():
                if key == "main_entity":
                    continue
                role = doc.aliases.get(key)
                for value in _values(raw_value):
                    if role is None:
                        rows.append(_candidate(doc, entity, key, value, None,
                                               "This slot role is not part of the extraction schema.", origin)
                                    | {"record_indices": [i]})
                        continue
                    label, reason = _verdict(doc, entity, role, value)
                    rows.append(_candidate(doc, entity, role, value, label, reason, origin) | {"record_indices": [i]})
    return _dedup(rows), "valid_repaired" if repair not in {"", "strict", None} else "valid"


def _sample(rows: list[dict], target: float, limit: int, seed: int) -> list[dict]:
    """Sample candidate rows with approximately the requested Persian share.
    Round-robin strata to retain multiple schemas, tasks, and both labels.

    Args:
        rows: Candidate pool already assigned to one split.
        target: Target fraction of Persian candidates.
        limit: Maximum rows to retain; zero means use the feasible quota.
        seed: Random seed for within-stratum sampling and tie breaking.
    """
    rng = random.Random(seed)
    bins = {True: defaultdict(list), False: defaultdict(list)}
    for r in sorted(rows, key=lambda x: x["id"]):
        bins[r["lang"] == "fa"][r["lang"], r["schema"], r["kind"], r["label"]].append(r)
    fa, other = (sum(map(len, bins[f].values())) for f in (True, False))
    if fa and other:
        n = min(fa + other, int(fa / target), int(other / (1 - target)), limit or fa + other)
        nfa = min(fa, round(n * target))
        quotas = (nfa, min(other, n - nfa))
    else:
        quotas = (min(fa, limit or fa), min(other, limit or other))
    selected = []
    for fa_flag, quota in zip((True, False), quotas):
        groups = list(bins[fa_flag].values())
        rng.shuffle(groups)
        for group in groups:
            rng.shuffle(group)
        while quota and groups:
            for group in groups:
                selected.append(group.pop())
                quota -= 1
                if not quota:
                    break
            groups = [group for group in groups if group]
    rng.shuffle(selected)
    return selected


def _write(path: Path, rows: list[dict]) -> None:
    """Write UTF-8 JSON Lines in deterministic candidate order.
    Preserve non-Latin text and leave existing source datasets untouched.

    Args:
        path: Destination JSONL file.
        rows: Rows to serialize.
    """
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _summary(rows: list[dict]) -> dict:
    """Summarize coverage and language quota for one candidate split.
    Report unique source documents independently from candidate counts.

    Args:
        rows: Rows emitted for the split or frozen run.
    """
    docs = {(r["source"], r["document_id"], r["lang"]) for r in rows}
    return {"rows": len(rows), "languages": dict(Counter(r["lang"] for r in rows)),
            "documents": dict(Counter(lang for _, _, lang in docs)),
            "labels": dict(Counter(str(r["label"]).lower() for r in rows)),
            "tasks": dict(Counter(r["kind"] for r in rows)),
            "origins": dict(Counter(r["origin"] for r in rows))}


def _predicted_gold(gold: dict, candidates: list[dict]) -> bool:
    """Measure whether the extractor proposed a given gold claim.
    Match roles and normalized identity, then use strict typed matching for values.

    Args:
        gold: Gold entity or relation candidate.
        candidates: Extractor claims already scored against this document's GT.
    """
    return any(r["label"] is True and norm(gold["entity"]) == norm(r["entity"]) and r["slot"] == gold["slot"]
               and (r["slot"] is None or match_strength(r["value"], gold["value"], gold["value_type"]) == 1)
               for r in candidates)


def build(sources: list[str], exclude: list[str], out: Path, seed: int, persian: float, limit: int,
          failures: str | None = None, augment_train: bool = True) -> dict:
    """Build split-safe random and optional harder verification datasets.
    Freeze difficulty from training positives and mine 4B errors only on training documents.

    Args:
        sources: Explicitly train-eligible source paths.
        exclude: Known holdout source paths for leakage checks.
        out: Destination directory.
        seed: Repeatable split and sampling seed.
        persian: Target Persian fraction.
        limit: Maximum rows per split, or zero to use quota without a hard cap.
        failures: Optional saved Qwen3-4B extraction JSONL.
        augment_train: Whether to emit the Phase 2 comparison dataset.
    """
    if not 0 < persian < 1 or limit < 0:
        raise ValueError("Persian share must be between zero and one and limit must be nonnegative")
    for source in sources:
        path = Path(source)
        if UNSAFE_FAMILIES.intersection(p.casefold() for p in path.parts) or \
                path.stem.casefold().endswith(("_dev", "_test", "_eval")):
            raise ValueError(f"Evaluation or unapproved data cannot be a training source: {source}")
    training = [_document(row, path) for path in sources for row in _jsonl(path)]
    heldout = [_document(row, path) for path in exclude for row in _jsonl(path)]
    all_docs = sorted(training + heldout, key=lambda doc: (doc.family, doc.source, doc.id))
    memberships = _families(all_docs)
    heldout_ids = {id(d) for d in heldout}
    bad = {g for d, g in zip(all_docs, memberships) if id(d) in heldout_ids}
    pools, train_docs = defaultdict(list), []
    stats = Counter()
    seen = set()
    for doc, group in zip(all_docs, memberships):
        if group in bad:
            stats["excluded_holdout_overlap"] += id(doc) not in heldout_ids
            continue
        if not doc.usable:
            stats["upstream_qc_failed"] += 1
            continue
        content = _digest(doc.schema, doc.lang, norm(doc.text))
        if content in seen:
            stats["duplicate_document"] += 1
            continue
        seen.add(content)
        u = int(_digest(seed, all_docs[group].family)[:8], 16) / 2**32
        split = "test" if u < 0.1 else "dev" if u < 0.2 else "train"
        rows = [r | {"split": split, "family": all_docs[group].family} for r in _gold_candidates(doc)]
        if not rows:
            stats["no_grounded_candidates"] += 1
        pools[split].extend(rows)
        if split == "train":
            train_docs.append((doc, all_docs[group].family))
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for split in ("train", "dev", "test"):
        selected = _sample(pools[split], persian, limit, seed)
        _write(out / f"phase1_{split}.jsonl", selected)
        results[split] = _summary(selected)
    distances = sorted(r["distance_chars"] for r in pools["train"] if r["label"] and r["distance_chars"] is not None)
    cutoff = max(1, distances[int((len(distances) - 1) * 0.75)]) if distances else None
    phase2 = None
    if augment_train:
        pred_rows = _jsonl(failures) if failures else []
        matches = _prediction_index(pred_rows)
        eligible = {doc.id for doc, _ in train_docs}
        stats["failure_ids_outside_train"] = len(set(matches) - eligible)
        mined = []
        hard = []
        for doc, family in train_docs:
            if doc.id not in matches:
                continue
            pred, state = _predicted(doc, matches[doc.id]["raw"], "qwen4b_error")
            stats["failure_run_" + state] += 1
            stats["unresolved_failure_claims"] += sum(r["label"] is None for r in pred)
            mined.extend(r | {"split": "train", "family": family, "difficulty": "4b_false_positive"}
                         for r in pred if r["label"] is False)
            hard.extend(r | {"split": "train", "family": family, "difficulty": "4b_missed_positive"}
                        for r in _gold_candidates(doc) if r["label"] is True and not _predicted_gold(r, pred))
        hard.extend(r | {"difficulty": "long_distance"} for r in pools["train"]
                    if cutoff is not None and r["distance_chars"] is not None and r["distance_chars"] >= cutoff)
        hard = _dedup(mined + hard)
        hard_target = max(1, (limit or len(pools["train"])) // 2)
        hard_sample = _sample(hard, persian, hard_target, seed + 1)
        ids = {r["id"] for r in hard_sample}
        controls = [r | {"difficulty": "random_control"} for r in pools["train"] if r["id"] not in ids]
        controls = _sample(controls, persian, max(1, (limit or len(pools["train"])) - len(hard_sample)), seed + 2)
        phase2_rows = _dedup(hard_sample + controls)[:limit or None]
        _write(out / "phase2_train.jsonl", phase2_rows)
        phase2 = _summary(phase2_rows) | {"difficulty": dict(Counter(r["difficulty"] for r in phase2_rows))}
    report = {"version": 1, "seed": seed, "persian_target": persian, "sources": sources, "holdouts": exclude,
              "phase1": results, "phase2_train": phase2, "long_distance_cutoff_chars": cutoff,
              "failure_source": failures, "audit_counts": dict(stats)}
    (out / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for split, result in results.items():
        if result["rows"] == 0 or abs(result["languages"].get("fa", 0) / result["rows"] - persian) > 0.02:
            print(f"Warning: {split} cannot meet Persian target with available candidates")
    return report


def _prediction_index(rows: list[dict]) -> dict:
    """Index independent prediction records and reject conflicting duplicate IDs.
    Require one explicit raw response per ID for reproducible audit joins.

    Args:
        rows: Prediction records containing document IDs and raw outputs.
    """
    index = {}
    for row in rows:
        sid = row["id"]
        if "raw" not in row:
            raise ValueError("Prediction rows require raw outputs")
        if sid in index and row["raw"] != index[sid]["raw"]:
            raise ValueError(f"Conflicting prediction outputs for {sid}")
        index[sid] = row
    return index


def freeze(source: str, predictions: str, model: str, out: Path) -> dict:
    """Freeze real extracted candidates, with no augmentation, for model comparisons.
    Keep nullable labels and distinguish missing predictions from valid empty predictions.

    Args:
        source: Held-out GT JSONL path.
        predictions: Saved extraction run on exactly that source.
        model: Stable extractor/model/run label.
        out: Destination JSONL with a sibling metrics manifest.
    """
    docs = [_document(row, source) for row in _jsonl(source)]
    preds = _prediction_index(_jsonl(predictions))
    rows, counts, gold_count, gold_covered = [], Counter(), Counter(), Counter()
    for doc in docs:
        gold = [r for r in _gold_candidates(doc) if r["label"] is True]
        gold_count.update(r["kind"] for r in gold)
        if doc.id not in preds:
            counts["missing_prediction"] += 1
            continue
        candidates, state = _predicted(doc, preds[doc.id]["raw"], model)
        counts[state] += 1
        counts["valid_empty"] += not candidates and state.startswith("valid")
        gold_covered.update(r["kind"] for r in gold if _predicted_gold(r, candidates))
        rows.extend(r | {"split": "heldout", "family": doc.family, "extractor": model} for r in candidates)
    out.parent.mkdir(parents=True, exist_ok=True)
    _write(out, rows)
    report = _summary(rows) | {"extractor": model, "source": source, "predictions": predictions,
                                "prediction_status": dict(counts), "total_documents": len(docs),
                                "grounded_gold": dict(gold_count), "grounded_gold_in_candidates": dict(gold_covered),
                                "candidate_recall_ceiling": {k: gold_covered[k] / n for k, n in gold_count.items()},
                                "unknown_prediction_ids": len(set(preds) - {doc.id for doc in docs})}
    out.with_suffix(".manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def score_extractions(source: str, predictions: str, annotated: list[dict]) -> dict:
    """Measure extraction metrics before and after the verifier filters fixed proposals.
    Score all held-out documents, including missing and invalid extractor responses.

    Args:
        source: Original frozen run GT input.
        predictions: Original saved upstream response file used during freezing.
        annotated: All frozen candidates with their verifier verdicts.
    """
    docs = [_document(row, source) for row in _jsonl(source)]
    raw = _prediction_index(_jsonl(predictions))
    accepted = {r["id"] for r in annotated if r["verifier_verdict"] == "true"}
    expected = set()
    before, after = [], []
    for doc in docs:
        response = raw.get(doc.id)
        if response is None:
            records, valid, claims = None, False, []
        else:
            records, valid, _ = parse_prediction_lenient(response["raw"])
            claims, _ = _predicted(doc, response["raw"], "evaluation")
        expected.update(r["id"] for r in claims)
        gold = {"records": doc.records}
        baseline = [{doc.aliases.get(k, k): v for k, v in rec.items()} for rec in records or []]
        kept = {}
        for r in claims:
            if r["kind"] == "entity" and r["id"] in accepted:
                for i in r["record_indices"]:
                    kept[i, r["entity"]] = {"main_entity": r["entity"]}
        for r in claims:
            role = r["slot"]
            if role in doc.slots and r["id"] in accepted:
                for i in r["record_indices"]:
                    key = (i, r["entity"])
                    if key in kept:
                        kept[key].setdefault(role, []).append(r["value"])
        before.append(score_sample(baseline, valid, gold, doc.decoys, doc.text, doc.slots))
        filtered = [{"main_entity": rec["main_entity"], **{
            role: vs[0] if len(vs) == 1 else vs for role, vs in rec.items() if role != "main_entity"
        }} for rec in kept.values()]
        after.append(score_sample(filtered, valid, gold, doc.decoys, doc.text, doc.slots))
    if expected != {r["id"] for r in annotated}:
        raise ValueError("Frozen candidate IDs do not match the saved extraction run and GT")

    def summary(metrics: list[dict]) -> dict:
        """Summarize slot and record metrics using the existing extractor scorer.
        Include record precision and recall alongside the scorer's record F1.

        Args:
            metrics: Per-document metrics for one comparison arm.
        """
        p, r, _ = prf(*(sum(m.get(k, 0) for m in metrics) for k in ("rec_tp", "rec_fp", "rec_fn")))
        return aggregate(metrics) | {"rec_p": round(p, 4), "rec_r": round(r, 4)}

    return {"no_verifier": summary(before), "verifier": summary(after)}


def main(argv: list[str] | None = None) -> None:
    """Run offline dataset construction or fixed extraction-candidate freezing.
    Read local artifacts only, and print counts rather than corpus content.

    Args:
        argv: CLI arguments, or None to read the process arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--source", action="append", help="Explicit train-eligible local JSONL; repeat to combine")
    b.add_argument("--exclude", action="append", default=[], help="Additional held-out GT JSONL; repeat as needed")
    b.add_argument("--out", type=Path, default=ROOT / "data" / "verification")
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--persian", type=float, default=0.75)
    b.add_argument("--limit", type=int, default=0)
    b.add_argument("--failures", help="Saved Qwen3-4B prediction JSONL; only train-ID overlaps are mined")
    b.add_argument("--phase1-only", action="store_true")
    f = sub.add_parser("freeze")
    f.add_argument("--source", required=True)
    f.add_argument("--predictions", required=True)
    f.add_argument("--model", required=True)
    f.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "build":
        exclusions = list(dict.fromkeys(chain(EXCLUSIONS, args.exclude,
                                              (p for p in OPTIONAL_EXCLUSIONS if (ROOT / p).is_file()))))
        report = build(args.source or list(SOURCES), exclusions, args.out, args.seed, args.persian,
                       args.limit, args.failures, not args.phase1_only)
    else:
        report = freeze(args.source, args.predictions, args.model, args.out)
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
