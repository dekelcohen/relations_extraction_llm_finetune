# hard_inss3: data lives on Hugging Face

For new training and evaluation, use [`inss_hard_3_verified`](../inss_hard_3_verified/README.md) (61 train, 36 test). Use this original snapshot to reproduce historical results.

**HF repository:** [`Shani123/re-inss-hard`](https://huggingface.co/datasets/Shani123/re-inss-hard) (access required). Config `hard_inss3` = this folder (`hard_inss3/`). The same repo hosts `hard_inss2` (= `data/hard_inss`) and mirrors publicly available INSS articles as `raw_v2` / `raw_v3` (= `data/raw/inss`).
Dataset card source: `HF_CARD.md` (uploaded as the repo README).
**Next batch / all generation rules:** [`docs/datasets/inss_hard_generation.md`](../../docs/datasets/inss_hard_generation.md).

- Build: `python scripts/build_hard_inss3.py plan | run --limit N --workers 3 --confirm-live | status | preview | export`.
  Set `RE_ENV_FILE=.env`; it holds `AWS_PROFILE`, `AWS_REGION` and `AWS_BEDROCK_GUARDRAIL_ID`.
- Push / pin: `python train/hf_data.py push hard_inss3 raw/inss hard_inss`. Files and repo mapping live in `hf_datasets.json`.
- Pull: `python train/hf_data.py pull hard_inss3`. Training/eval code reads the files through `train.hf_data.resolve_path`.
- Local-only (git-ignored) generation state: `plan.jsonl`, `attempts.jsonl`, `ledger.jsonl`, `samples.jsonl`, `preds_judge.jsonl`.
- New raw articles: `python scripts/scrape_inss.py --browser --max 30 --pages 8 --skip data/raw/inss/articles_hf.jsonl`. It uses a headed Edge because of the corporate browser isolation.
- Unattended full run (batches, retry/backoff, Bedrock → `copilot-gpt-6.2-sol` fallback, HF push per batch, final git push and prune): `python scripts/run_hard_inss3_unattended.py`. Log: `unattended.log`.
- HF is the single source of truth. After the final push, local copies that are byte-identical to the pinned HF files are deleted (`python train/hf_data.py prune hard_inss3 hard_inss raw/inss`). To resume generation elsewhere: `python train/hf_data.py restore hard_inss3`; this restores plan/attempts/ledger.

## Schemas (`re_synth/schemas.py: INSS_V3_SCHEMAS`)

Mix: 45 person / 30 supply / 25 asset docs, 6–9 records each, 70/30 train/eval stratified by schema.
Each schema has slot definitions plus **schema-specific instructions**:
- Location timeline, ids vs look-alike numbers, far headings.
- Owner/employer state-vs-non-state rules.
- A worked example.

`to_prompt_dict()` emits them and `prompting.render_user` renders them as "## Schema-specific rules". The judge, export (SFT/eval prompts) and teacher CoT therefore all share the same prompt; slot renames are applied to the rules too.

| schema | main entity | id slot | org slots | location slots | always-on hard tags |
|---|---|---|---|---|---|
| `person_affiliation` | person | `id_number` (staff/employee no.) | `role`, `employed_by_org` (non-state) XOR `employed_by_state` | `loc_was`, `loc_now`, `loc_future` | far_title, loc_timeline, state_vs_org (+ far_heading_org on ≥35 docs → ≥2 employers only in a heading 1500+ chars above) |
| `supply_relation` | supply deal (item / consignment) | `ref_id` (order / contract no.) | `supplier_org` (current only), `buyer_org` | same | far_heading_org, loc_timeline, supplier_swap |
| `asset_custody` | physical asset (car, building, generator, machine, vessel…) | `asset_id` (plate / VIN / registry / serial) | `owner_org` XOR `owner_state`, `operator_org` (user / lessee / custodian) | same | far_heading_org, loc_timeline, owner_vs_operator |

Optional tags are balanced across docs: id/date/loc/org distractors, near_id_pair (≥30 docs), quoted_chain, table_far_header, negation, coref, alias_mixed, interleaved, public_ref.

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
