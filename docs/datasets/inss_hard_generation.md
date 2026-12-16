# INSS-hard generation playbook (for agents)

How to produce the next batch of hard Persian relation-extraction docs (`hard_inss4`, ...) with the same rules as
`hard_inss3`. The original INSS articles are publicly available. The Hugging Face mirror `Shani123/re-inss-hard`
requires repository access (see `data/hard_inss3/README.md`).

For new Hard INSS 3 training and evaluation, use the separate [verified dataset](../../data/inss_hard_3_verified/README.md).
The original generation snapshots remain pinned for provenance and reproduction.

**Code**
- `re_synth/inss_multi.py`: rules, tags, plan, prompt, checker.
- `re_synth/schemas.py`: `INSS_V3_SCHEMAS`, which includes the extraction rules.
- `scripts/build_hard_inss3.py`: pipeline CLI, generic through `--out`.
- `scripts/run_hard_inss3_unattended.py`: robust driver.
- `train/hf_data.py`: HF push / pull / prune / restore.

The script names say "inss3" but they serve every batch.

## 1. Flow

```
plan ──► run (generate ──► programmatic checks ──► novelty ──► blind judge F1≥0.90) ──► export (+QA report) ──► HF push
  ▲            │ fail: retry (≤3 attempts/doc, provider errors don't count)
  └ seed pools └► attempts.jsonl (append-only, every candidate + reasons) / ledger.jsonl (every paid call)
```

All state lives in `attempts.jsonl`, so every command is **resumable**; re-running skips accepted and exhausted docs.

## 2. Rules (agreed with the user; keep them unless told otherwise)

**Models / providers**
- Generator: **AWS Bedrock Sonnet 5.5** (`aws-eu.anthropic.claude-sonnet-5-5`, the `re_synth.llm.DEFAULT_MODEL`), called through `llm_providers` (boto3, SSO profile).
  - Bedrock is the user-approved exception to the "Claude/GPT only via `copilot-`" rule.
  - Fallback during Bedrock outages only: `copilot-gpt-6.2-sol`.
- Blind judge: **`copilot-gpt-6.2-sol`**. Never use Terra as the judge, because it contradicted correct gold.
- Spend: delegate long runs to cheap subagents or the unattended driver. Don't read generated docs or article text into the agent context unless strictly needed; use counts, issue names and the viewer (`preview`).

**Content policy**
- Persian, original, long (4.5k–14k chars) messy work documents: e-mail threads, digests, minutes, rosters.
  - Must start with `From/To/Cc/Date/Subject/Message-ID`; From/To include name, department and org.
- **People are fictional.** Names are built from the Iranian-community name pools.
  - Real public figures appear only as *cited distractors* from the page-verified pool: name, fact and host on one line, never a record.
- **Real organizations** (state bodies, including security bodies, and non-state orgs from `seed_pools.json`) fill about **half** of the gold org values and also serve as distractors. Facts about them stay routine.
  - INSS and Iran International are never gold.
- Routine, non-harmful content only. No leakage words (`fictional`, `فرضی`, `خیالی`, `synthetic`).

**Schemas and mix** (`MIX`, 70/30 train/eval stratified)

| schema | % | main entity | slots |
|---|---|---|---|
| `person_affiliation` | 45 | person | `id_number`, `role`, `employed_by_org` XOR `employed_by_state`, `loc_was/now/future` |
| `supply_relation` | 30 | supply deal | `ref_id`, `supplier_org` (current), `buyer_org`, `loc_was/now/future` |
| `asset_custody` | 25 | vehicle / building / equipment / vessel | `asset_id`, `owner_org` XOR `owner_state`, `operator_org`, `loc_was/now/future` |

Each schema carries **schema-specific rules plus a worked example** (`Schema.instructions`). `prompting.render_user` prints them as "## Schema-specific rules". Judge, SFT/eval export and teacher CoT therefore share one prompt.

**Difficulty requirements (enforced by `check_doc`, so a doc that misses one is rejected)**
- Gold values are verbatim in the text: no normalisation, no attached `در/به/از/را`.
- Per-slot minimum non-null counts (`MIN_NONNULL`), ≥2 distinct orgs, ≥1 null slot next to a tempting value, ≥4 verbatim decoys (none equal to gold), no duplicate entities or ids.
- **Long distance:** at least one fact sits ≥1200 chars from the entity's other facts. In addition, ≥2 records have their far slot (`FAR_SLOTS`: role / supplier-buyer / owner-operator) ≥1500 chars away.
  - Each doc gets 2 of 6 `FAR_STYLES`: top heading, mid-doc sub-title, metadata block at the top (`Location:`, `Division:`), metadata block mid-doc, plain prose mention, value after the facts.
- **Far employer** (person docs tagged `far_heading_org`, ≥35 docs): ≥2 employers stated only once, ≥1500 chars from the person's facts.
- **Adjacent id pair** (`near_id_pair`, ≥30 docs): ≥3 records have the true id and another id-like number (postal code, phone, badge…) within 120 chars of each other, near the name.
- Always-on tags per schema (`ALWAYS`); optional tags are balanced across docs (`TAGS`).
- Novelty: 6-gram containment < 0.08 against every INSS article, every earlier `hard_inss*` batch and the other accepted docs.
- Blind judge strict F1 ≥ 0.90 by default for this builder; the frozen Hard INSS 3 snapshot used 0.70.

## 3. Next batch, step by step (example `hard_inss4`)

1. `git pull`. Restore the data the novelty check needs:
   `python train/hf_data.py restore hard_inss hard_inss3 raw/inss` (run with an env that has `huggingface_hub`, e.g. conda `py310`).
2. *(optional)* New source articles: `python scripts/scrape_inss.py --browser --max 30 --pages 8 --skip data/raw/inss/articles_hf.jsonl`.
   - It needs a headed Edge because of corporate browser isolation; the user may have to keep the Edge window open.
   - Add the new file to the `raw/inss` group in `hf_datasets.json` and as a `raw_vN` config in the card.
3. **Seed pools for diversity:** copy `data/hard_inss3/seed_pools.json` to `data/hard_inss4/seed_pools.json` and extend it with new places, orgs, products and names (a cheap subagent can do this).
   - Keep `sources` URLs. Distractor people must stay page-verified.
4. **Register the batch:**
   - `hf_datasets.json`: add group `hard_inss4` (repo `Shani123/re-inss-hard`, `path_in_repo: hard_inss4`, the same `files` as `hard_inss3`).
   - `data/hard_inss3/HF_CARD.md` (the shared card): add a `hard_inss4` config.
   - `.gitignore`: add the 3 `hard_inss4` lines, mirroring `hard_inss3`.
   - Write a `data/hard_inss4/README.md` pointer.
5. **Plan + smoke:**
   ```
   set RE_ENV_FILE=.env            (AWS_PROFILE, AWS_REGION, AWS_BEDROCK_GUARDRAIL_ID)
   python scripts/build_hard_inss3.py plan --out data/hard_inss4          # ids inss4-NNN
   python scripts/build_hard_inss3.py run  --out data/hard_inss4          # dry run: prints the prompt, no calls
   python scripts/build_hard_inss3.py run  --out data/hard_inss4 --limit 2 --confirm-live
   python scripts/build_hard_inss3.py preview --out data/hard_inss4        # show the user in the viewer before the rest
   ```
6. **Full run (unattended):** `python scripts/run_hard_inss3_unattended.py --group hard_inss4`. It:
   - Runs batches of 15, each under a 50-min timeout.
   - Retries with backoff and switches Bedrock → Sol fallback after 3 bad batches.
   - Pushes to HF after each productive batch.
   - At the end: final push, git commit of the pin + QA, `git push`, and `prune` (deletes local files only where sha256 equals HF).
   - Log: `data/hard_inss4/unattended.log`.
7. **Wire into train/eval:**
   - `scripts/pipeline/eval_model.sh` `DATA`.
   - `configs/runs/*-stage2.env` `EVAL_SETS`.
   - `scripts/stage2_summary.py` `SETS`.
   - `scripts/build_sft_stage2.py`: `--inss` defaults and the decontamination list.
   - `scripts/selfdistill_prep.py`.
8. Update `docs/status.md`, commit and push. Report Risks/Complexity to the user.

## 4. Quality evidence

`export` rebuilds a **Quality / reliability** section with per-batch markers. It goes into the batch README and the shared HF card. It contains:
- The rejection funnel: programmatic, novelty and judge rejects.
- Top reject reasons.
- Blind-judge F1 distribution on the accepted docs.
- Generator-model mix.
- The full check list.

`attempts.jsonl` (on HF too) holds every rejected candidate with its reasons.

<details><summary>Commands reference</summary>

| command | what |
|---|---|
| `plan [--out D] [--n 100] [--seed S] [--prefix P] [--pools F]` | deterministic plan; specs that already have attempts are kept as they were; `ensure_tags` enforces `MIN_TAG_DOCS` |
| `run --confirm-live [--ids ...] [--limit N] [--workers 3] [--model M] [--max-attempts 2] [--max-errors 3] [--max-gen-calls 250] [--max-judge-calls 200]` | generate + check + judge |
| `rejudge --confirm-live [--judge J]` | re-judge accepted docs judged by another model (stored output, no regeneration) |
| `status` / `preview` / `export` / `pilot` | counts / viewer / train+eval+meta+QA / offline mock end-to-end |
| `hf_data.py push G` / `pull G` / `restore G` / `prune G [--dry_run]` / `status` | HF sync (pins `revision` in `hf_datasets.json`) |

</details>

<details><summary>Where to change a rule (and add a test in tests/test_inss_multi.py)</summary>

- Mix / schemas: `MIX`, `ALWAYS`, `SCHEMA_ONLY_TAGS`, `DOMAINS`, `MIN_NONNULL`, `FAR_SLOTS`, `ORG_SLOT`, `FAR_TEXT` (inss_multi). Slot definitions and extraction rules: `INSS_V3_SCHEMAS` / `_LOC_RULES` (schemas.py).
- Difficulty: `TAGS`, `MIN_TAG_DOCS` (tag or `(tag, schema)` minimum), `FAR_STYLES`, `NEAR_ID_CHARS`, `MIN_NEAR_ID_PAIRS`, `DOC_MIN/DOC_MAX`.
- Seed policy: `enrich` + `_seed_block` (real-org share, name hints, products, cited distractors), `reference_issues`.
- Gates: `check_doc`, `novelty_issues` (thr 0.08), judge `--min-f1`, QA `CHECKS` text (build script).
- Changing `plan()` changes untried specs only; tried specs keep their stored row (prompts stay consistent with outputs).

</details>

<details><summary>Troubleshooting</summary>

- **Bedrock `ExpiredToken` / SSO:** the adapter re-logs in once, which opens a browser and needs the user. The unattended driver times out and falls back to Sol.
- **Bedrock `AccessDenied`:** the org SCP requires the guardrail; `AWS_BEDROCK_GUARDRAIL_ID` must be set.
- **Bedrock read timeout:** set to 3600 s in `llm_providers/aws_bedrock.py`. Long docs need `max_tokens` 16000.
- **`no_json`:** the output was probably truncated or not a valid JSON object. It is retried as a normal attempt.
- **`ModuleNotFoundError: llm_providers`:** `PYTHONPATH` must include `D:\NLP\llm_providers`. The driver adds it.
- **`WARN novelty corpus: HF files unavailable`:** run step 3.1 (`restore`) or use an env with `huggingface_hub`.
- **INSS site blocked or empty:** use `--browser` (headed Edge), because an in-page fetch returns the isolation shell.

</details>
