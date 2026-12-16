---
language: [he, fa]
pretty_name: RE INSS hard (raw articles + hard_inss2/3 extraction samples)
task_categories: [token-classification, text-generation]
configs:
- config_name: hard_inss2
  data_files:
  - {split: train, path: hard_inss2/train.jsonl}
  - {split: dev, path: hard_inss2/dev.jsonl}
- config_name: hard_inss3
  data_files:
  - {split: train, path: hard_inss3/train.jsonl}
  - {split: eval, path: hard_inss3/eval.jsonl}
- config_name: hard_inss3_distance_mix
  data_files:
  - {split: train, path: hard_inss3_distance_mix/train.jsonl}
  - {split: test, path: hard_inss3_distance_mix/test.jsonl}
- config_name: raw_v2
  data_files:
  - {split: train, path: raw/articles_hf.jsonl}
- config_name: raw_v3
  data_files:
  - {split: train, path: raw/articles.jsonl}
---
# re-inss-hard

Hard relation/entity-extraction samples for Hebrew + Persian, and the INSS source articles they build on.
Code: `relations_extraction_llm_finetune` (`train/hf_data.py`, manifest `hf_datasets.json`).
Each repo folder is a byte-for-byte copy of a local `data/<group>/` folder.

| config | folder | local group | lang | content |
|---|---|---|---|---|
| `hard_inss2` | `hard_inss2/` | `data/hard_inss` | he + fa | 186 samples on real INSS Hebrew prose (rounds 1+2). train 147 / **dev 39 = eval set, never train on**. Extra: `pool.jsonl`, `meta.jsonl`, `cot/sft_cot_train.jsonl` |
| `hard_inss3` | `hard_inss3/` | `data/hard_inss3` | fa | long (≥10k char) fictional Persian multi-record docs (e-mail threads / memos), far-header roles, status changes. Gen: Bedrock Sonnet 5.5; blind judge GPT Sol 6.2 (was Terra 6.1 until 2026-12-01; Terra contradicted correct gold). Extra: `meta.jsonl`, `seeds.json`, `seed_pools.json` |
| `raw_v2` | `raw/articles_hf.jsonl` | `data/raw/inss` | he | 30 INSS articles used by hard_inss2 (same as `Shani123/re-inss-raw`) |
| `raw_v3` | `raw/articles.jsonl` | `data/raw/inss` | he | 30 newer INSS articles (feed scrape 2026-12), no URL/text overlap with v2 |

**Sample row** (`hard_inss2`, `hard_inss3`): `id, prompt, gt, decoys, text, slot_types, meta`, which is the format of `re_synth.export.export_eval`.
It works with `python -m re_synth score` and `eval/`.
**Raw row:** `url, title, text` (+ `date` in v3).

```python
from datasets import load_dataset
ds = load_dataset("Shani123/re-inss-hard", "hard_inss3", token=True)        # or hf_hub_download(..., "hard_inss3/train.jsonl")
```
In code, paths resolve through `train.hf_data.resolve_path("data/hard_inss3/train.jsonl")`. `RE_DATA_SOURCE=local` switches to the local files.

**Notes**
- Raw articles are publicly available from [INSS](https://www.inss.org.il/). The mirrored files are hosted in an access-controlled Hugging Face repository; that access setting does not restrict access to the original articles or grant redistribution rights.
- People and facts in the samples are fictional. Real names appear only as cited distractors or in name pools.
- `hard_inss3` grows to 100 docs (≈67 train / 33 eval). Its row count is in `meta.jsonl`; pinned revisions are in `hf_datasets.json`. Generation state (`plan.jsonl`, `attempts.jsonl` with every rejected candidate and its reasons, `ledger.jsonl`) is also in `hard_inss3/` for provenance.

## hard_inss3_distance_mix (opt-in)

**Train: 61 rows** (45 verified + 16 distance-only rejects). **Test: 37 rows** (the same 22 verified documents as `hard_inss3` eval + 15 held-out distance-only rejects with no verified training sibling). Score the verified and rejected test subsets separately: the rejected rows did not reach the blind judge and their labels are unverified. Use `meta.verification_status` (`verified` or `distance_only_reject`) to distinguish rows. `meta.source_id`, `meta.source_attempt`, and `meta.rejection_reasons` record provenance.

## hard_inss3 schemas

Each row's `prompt` holds the schema, the slot definitions and the schema-specific rules.

| schema | main entity | slots | docs |
|---|---|---|---|
| `person_affiliation` | person | `id_number`, `role`, `employed_by_org` (non-state) XOR `employed_by_state`, `loc_was/now/future` | 45 |
| `supply_relation` | supply deal | `ref_id`, `supplier_org` (current), `buyer_org`, `loc_was/now/future` | 30 |
| `asset_custody` | vehicle / building / equipment / vessel | `asset_id`, `owner_org` XOR `owner_state`, `operator_org`, `loc_was/now/future` | 25 |

Hard features in every doc:
- Long e-mail threads of 4.5k–14k chars.
- Orgs, titles and employers given only in a heading or roster 1500+ chars from the facts.
- Location timelines across forwarded messages.
- Look-alike ids next to the true id.
- Verbatim decoys and real Iranian organizations; people are fictional.

<!-- QA:BEGIN (auto: build_hard_inss3.py export) -->
## Quality / reliability (hard_inss3)

Accepted **67** / 100 planned docs ({'train': 45, 'eval': 22}; {'person_affiliation': 27, 'supply_relation': 21, 'asset_custody': 19}). These came from 209 generation attempts, so **68% of candidates were rejected** (4 provider errors were retried and are not counted).

| stage | candidates rejected | share of attempts |
|---|---|---|
| programmatic checks | 142 | 68% |
| of which novelty (overlap with sources) | 0 | 0% |
| blind judge F1 < 0.7 | 0 | 0% |

**Blind judge agreement on accepted docs** (independent model re-extracts, strict F1 vs gold): mean **0.979**, min 0.843, median 0.989, F1 = 1.0 on 48%, ≥ 0.9 on 99%. Judge-rejected candidates scored -.

Re-judge with GPT Sol 6.2 of docs first judged by Terra: 8 re-judged, 8 confirmed.

Generator of accepted docs: `aws-eu.anthropic.claude-sonnet-5-5` 67 (Bedrock Sonnet 5.5 is the primary; `copilot-gpt-6.2-sol` is the fallback used only during Bedrock outages, so judge independence is weaker for those docs).

Top programmatic reject reasons: `few_far_employer` 44, `no_json` 34, `few_far_role` 33, `few_far_supplier_org_buyer_org` 23, `few_far_owner_org_owner_state_operator_org` 22, `length` 9, `fiction_leak` 9, `no_long_distance_fact` 8, `decoy_is_gold` 3, `few_near_id_pairs` 2.

Every accepted doc passed all of these checks:

- Gold values must occur character-for-character in the text (no normalisation, no attached prepositions).
- Each slot needs its minimum count of non-null values; distinct orgs per doc; ≥1 null slot next to a tempting value; ≥4 verbatim decoys (none equal to gold); no duplicate entities or ids.
- Long distance: ≥1 fact ≥1200 chars from its entity's other facts, and ≥2 records whose title / org / employer sits ≥1500 chars away (heading / roster).
- Tag features are enforced where measurable (e.g. adjacent id pair: ≥3 records with true id + another id-like number close by).
- E-mail metadata (From/To with dept + org) is verified against the text. No leakage words ('fictional', 'فرضی'). Length 4.5k-14k chars, Persian script ratio ≥0.5.
- Real public figures only as cited distractors (name + fact + host on one line); INSS / Iran International never gold.
- Novelty: 6-gram containment <0.08 against all INSS articles, hard_inss2 texts and the other accepted docs.
- Blind judge: a different model family (GPT Sol 6.2; generator = Sonnet 5.5) extracts from the text alone, with the production prompt and no gold. The doc is accepted only if strict F1 vs gold ≥ 0.7. Below that, the doc is rejected and regenerated.

<!-- QA:END -->
