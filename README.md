# relations_extraction_llm_finetune

Fine-tune an open LLM (default: Qwen3-8B + LoRA) as a **generic, prompt-driven entity & relation extractor** (main entity + IDs, dates, locations, status, containing orgs) for Hebrew, Persian and English, using a synthetic "scrub → inject → GT-by-construction" dataset with hard distractors.

## Docs
- [Research survey](docs/research/entity_relation_extraction.md): top tables (training techniques, datasets, data-synthesis methods), hard cases H1–H12, ~45 paper summaries (2023–2026) with links, and anti-forgetting notes.
- [Plan: synthetic dataset + fine-tuning](docs/plans/synth_dataset_and_finetune.md): pipeline, public data, distractor generation, adversarial mining (Llama-3.3-70B vs frontier), SFT → GRPO, frameworks (TRL/Unsloth/vLLM/verl), evaluation, milestones.
- [Research tools](docs/research_tools/README.md): `paper_research.js` (arXiv/S2 helper).
- [Status](docs/status.md): where things stand, the pilot-testset manual-review checklist, and the plan for making the testset harder.
- [Verifier experiments](docs/experiments/verifier-experiments.md): binary entity and slot verification, Persian-first dataset, and 4-bit/encoder baselines.

## Repo layout
| Path | What |
|---|---|
| `re_synth/` | Synthetic data pipeline: `lexicon` (he/fa/en values, Jalali/Hebrew dates), `schemas` (8 schemas), `hardcases` (H1–H19 plans + decoys; H13–H18 big tables, H19 long docs), `source` (Wikipedia/FineWeb-2 seeds via HF datasets-server), `inject` (LLM scrub+inject with `[[r0.slot]]` markers + verification), `layout` (text/HTML/email, H6 lists, H7 tables), `score` (normalized matching, metrics, GRPO reward), `mine` (weak vs strong tiers), `export` (SFT/GRPO jsonl), `chunking` (overlapping chunks of long docs + dedup merge of chunk outputs), `convert/redocred` |
| `train/` | `sft.py` (TRL SFT + LoRA), `grpo.py` (TRL GRPO + vLLM), `rewards.py`, `merge.py` (merge / WiSE-scale LoRA), `sft_unsloth.py` (optional 1-GPU) |
| `eval/` | `predict.py` (vLLM/HF batch inference + scoring by lang/format/hard-case/tier), `forgetting.sh` (lm-eval general benchmarks) |
| `configs/` | `sft_qwen3_8b.yaml`, `grpo_qwen3_8b.yaml`, `accelerate/zero2.yaml`, `accelerate/zero3.yaml` |
| `scripts/` | `gen_data.sh`, `run_sft_4xa100.sh`, `run_grpo_4xa100.sh`, `run_eval.sh`, `viewer_data.py` (viewer payload builder), `hf_sync.py` (push/pull adapters, checkpoints and large data to private HF Hub repos listed in `hf_artifacts.json`) |
| `data/pilot/` | Pilot: seeds, ~300 generated samples, baseline predictions/scores, tiers, exported SFT/GRPO files |
| `data/test_long/` | **TEST ONLY** realistic long hard docs (H20), 40 he + 40 fa, baselines ([doc](docs/datasets/test_long.md)) |
| `data/synth_hefa/`, `data/stage_2_RL_GRPO/` | Stage-1 SFT data (he/fa + teacher CoT) and stage-2 GRPO hard-case samples ([doc](docs/datasets/stage_2_RL_GRPO.md)) |
| `viewer/` | Dataset viewer: `server.py` (FastAPI/uvicorn, dynamic dataset selector, reads source files directly); renders each sample's text/HTML/email with entities & relations highlighted, per-model prediction overlays, and a prompt-chain review tab |

## 1. Install (GPU server, 4×A100)
```bash
git clone https://github.com/dekelcohen/relations_extraction_llm_finetune && cd relations_extraction_llm_finetune
conda env create -f envs/environment.yml          # python 3.11 + torch 2.13 / vllm 0.32 / trl 1.17.1 / transformers 5.16-5.19
conda activate re-train
pip install flash-attn==2.8.3.post2 --no-build-isolation   # optional; else set attn_implementation: sdpa
python -m pytest -q tests                          # offline unit tests (scorer, dates, markers)
huggingface-cli login                              # Qwen3 weights are public; needed for gated models / pushing
```
Without conda: `python3.11 -m venv .venv && . .venv/bin/activate && pip install -r requirements-train.txt && pip install -e .`
Unsloth (optional, separate env): `conda create -n re-unsloth python=3.11 -y && conda activate re-unsloth && pip install -r envs/requirements-unsloth.txt`.

Version notes: `vllm==0.32.0` pins `torch==2.13.0` and `transformers<5.20`; `trl==1.17.1` accepts `vllm<0.33`. If you change one, re-check the other two.

## 2. Data (any machine with internet, no GPU)
Needs [`llm_providers`](../llm_providers) on `PYTHONPATH` and provider credentials (env vars or `RE_ENV_FILE=/path/to/.env`).
Model names prefixed `aws-`, `gemini-`, `or-`, `azure-`, or `copilot-` select that provider;
unprefixed names retain the OpenRouter default (`OPENROUTER_API_KEY`). `json_mode` is enforced
only by OpenRouter; Copilot remains best-effort and other providers reject it.

- `re_synth build`, `predict`, `teacher-cot`, and INSS generation/translation default to
  `aws-eu.anthropic.claude-sonnet-5-5` with `--reasoning-effort medium`. Override with
  `--model` and `--reasoning-effort`; INSS verification uses `--judge`.
- INSS blind judge defaults to `copilot-gpt-6.2-sol` to remain independent. `gen_data.sh`
  compares OpenRouter Llama-3.3-70B (`weak`) and Bedrock Sonnet 5.5 (`strong`).
- AWS Sonnet 5.5 needs Bedrock access and an AWS profile/credentials. Adaptive thinking omits
  temperature and counts thinking against `max_tokens`; re-check generation budgets and costs.
- Resumable outputs skip existing IDs; use a new output path or tag to regenerate with new defaults.

```bash
export PYTHONPATH=/path/to/llm_providers RE_ENV_FILE=/path/to/.env
N=1000 bash scripts/gen_data.sh      # seeds -> build -> predict weak/strong -> score -> mine tiers -> export
python -m re_synth build --model aws-eu.anthropic.claude-sonnet-5-5 --reasoning-effort medium
python scripts/build_hard_inss.py gen --tag example --reasoning-effort medium
python scripts/build_hard_inss2.py genlong --reasoning-effort medium
# step by step: python -m re_synth {seeds,build,predict,score,mine,export,show} --help
```
Outputs `data/synth/export/{sft,grpo}_{train,val,test}.jsonl` (chat messages; the chat template is applied at train time, Qwen3 with `enable_thinking=False`). LLM calls are cached in `cache/llm` (re-runs are free and resumable).
Public data: `python -m re_synth convert-redocred --inp Re-DocRED/data/train_revised.json --rel-info rel_info.json --out data/public/redocred.jsonl`, then pass it to `export --samples` together with the synthetic files.

### Training/Eval datasets (private HF)
Train/eval inputs are served from private HF dataset repos. The mapping of `data/<group>/<file>` to a repo, folder and pinned revision lives in `hf_datasets.json`.
Code reads them via `train.hf_data.resolve_path`. Set `RE_DATA_SOURCE=local` for local files; HF token comes from `HF_TOKEN`, `.env` or `hf auth login`.
`python train/hf_data.py status | pull [group..] | push [group..] [--dry_run]`. A push uploads the files and pins the commit sha.

- **INSS:** [`Shani123/re-inss-hard`](https://huggingface.co/datasets/Shani123/re-inss-hard). One repo with configs (`load_dataset(repo, config)`):
  - `hard_inss2` (`data/hard_inss`, he+fa, train/dev).
  - `hard_inss3` (`data/hard_inss3`, fa, train/eval; long fictional multi-record docs, `scripts/build_hard_inss3.py`).
  - `raw_v2` / `raw_v3` (`data/raw/inss`, 30 + 30 Hebrew INSS articles; `scripts/scrape_inss.py --browser`).
  - Card source: `data/hard_inss3/HF_CARD.md`.
- Others: `re-pilot-hefa-eval-sft`, `re-synth-hefa-sft-cot`, `re-stage2-grpo-hefa`, `re-test-long-hefa-eval`, `re-sft-stage2-qwen3.8-27b` (see `hf_datasets.json`).

## 3. Train (4×A100)
```bash
# Stage 1: LoRA SFT (ZeRO-2, 4 GPUs, eff. batch 64) + merge  -> outputs/sft-qwen3-8b-merged
bash scripts/run_sft_4xa100.sh
#   variants: BASE=Qwen/Qwen3.5-9B OUT=outputs/sft-q35 bash scripts/run_sft_4xa100.sh
#             ... --loss_type dft --use_liger_kernel false        (DFT loss)
#             ... --replay_dataset allenai/tulu-3-sft-mixture --replay_ratio 0.15   (anti-forgetting replay)
# Stage 2: GRPO with vLLM server on GPU 3, training on GPUs 0-2  -> outputs/grpo-qwen3-8b-merged
bash scripts/run_grpo_4xa100.sh
#   focus on mined hard samples: bash scripts/run_grpo_4xa100.sh --tiers hard,easy
```
Single GPU debug: `python train/sft.py --config configs/sft_qwen3_8b.yaml --max_train_samples 50 --max_steps 5`.
Larger models (Qwen3-32B / Qwen3.8-27B): use `configs/accelerate/zero3.yaml`, `per_device_train_batch_size: 1`.

## 4. Evaluate
```bash
bash scripts/run_eval.sh Qwen/Qwen3-8B                      # base model baseline
bash scripts/run_eval.sh outputs/sft-qwen3-8b-merged
bash scripts/run_eval.sh outputs/grpo-qwen3-8b-merged data/synth/export/grpo_test.jsonl --guided_json
bash eval/forgetting.sh Qwen/Qwen3-8B && bash eval/forgetting.sh outputs/grpo-qwen3-8b-merged   # general-skill regression
python train/merge.py --base Qwen/Qwen3-8B --adapter outputs/sft-qwen3-8b --out outputs/sft-wise08 --scale 0.8  # WiSE trade-off
```
Long documents (> 4,000 chars) are split into overlapping chunks with repeated context: title, section heading, and table header plus group row. The per-chunk outputs are then merged and de-duplicated (`re_synth/chunking.py`). This is on by default in `eval/predict.py` and `re_synth predict`; `--no_chunk` disables it.

Metrics: slot P/R/F1, record F1, null accuracy, decoy-hit rate (picked a distractor), hallucination rate (value not in text), JSON validity, exact-sample rate, grouped by language / format / hard case / tier.

## Reproducible pipeline (any machine: A100 host, local RTX 3070)

`scripts/pipeline/` is machine-agnostic; machine specifics live in `configs/machines/<name>.env` (container/compose, mounts, env paths,
GPU mem / max_model_len / max_num_seqs / enforce_eager / kv dtype, ssh host IP) and run specifics in `configs/runs/<name>.env`
(model, quant, thinking/sampling, SFT r/lr/bs/ga/max_len, stages). Every script takes `--machine M --run R` plus overrides
(`--model X --stages "base_eval sft" --limit 2 --gpu-mem 0.8 --sft-lr 5e-5`), prints the resolved config and logs it.
Machines: `a100` (shared 40GB host, Docker; work dir `/mnt/tv_developers/projects/vla/NLP` with `envs/`, `hf_cache/`, repo), `local3070` (gpu-dev compose).
Runs: `qwen3.8-27b` (FP8 eval + 4-bit QLoRA SFT), `qwen3-4b` (original AWQ eval / bnb-4bit SFT).

| script | purpose |
|---|---|
| `setup_env.sh` | create/update micromamba envs (`ENV_VLLM`, `ENV_UNSLOTH`), purge caches (skipped if `MANAGE_ENVS=0`) |
| `download.sh` | `DOWNLOAD` model ids -> `HF_HOME` |
| `eval_model.sh` | `predict.py` on pilot / grpo_dev / test_long (`--name --model --quant --lora --limit`; bases via `EVAL_BASES` (e.g. `fp8 bnb4` -> columns `<name>-fp8`, `<name>-bnb4`, `<ft>-fp8`, `<ft>-bnb4`)), skips finished sets |
| `sft_qlora.sh` | Unsloth 4-bit QLoRA (recipe of `sft-cot-qwen3-4b`); final adapter + one final checkpoint with optimizer |
| `pipeline_stages.sh` | stages `setup download smoke base_eval sft_smoke sft ft_eval` (idempotent) |
| `run_pipeline.sh` | on the host: pull, start compose, run stages detached |
| `exec.sh` | run any command in the machine's container |
| `remote.sh` | `remote.sh --machine a100 status\|logs [name]\|start [args]\|pull-results` (ssh via `export SSHPASS=...`, never stored) |

Status log: `outputs/pipeline/<machine>/pipeline.log` (`[ts] STAGE <name> START|DONE|FAIL <info>`), `status.json`, per-stage logs beside it.
HF pushes (`scripts/hf_sync.py`) are done from the local machine; no credentials in the repo or on remote hosts.

## 5. Dataset viewer (manual review)
A small webapp for the manual pilot-testset review in [`docs/status.md`](docs/status.md): shows
each sample's raw text/HTML/email with its gold **main entities** (solid underline + tint, one
color per record) and **relations/slots** (thin underline, same color as their record) highlighted
directly in the text, plus an optional, separately toggled overlay for planted **distractors**
(dashed gray). It has two run modes and two view tabs.

**Run modes:**
- **Dynamic (recommended)** — a small FastAPI/uvicorn server that reads straight from disk, so
  switching datasets (e.g. `data/pilot` vs. a `data/synth/build` run) needs no rebuild step:
  ```bash
  pip install -r viewer/requirements.txt
  python viewer/server.py --data-root data --port 8111   # then open http://127.0.0.1:8111
  ```
  The dataset-selector dropdown (top of the sidebar) lists every directory under `--data-root`
  that has a `samples.jsonl`, defaulting to `data/pilot` ("testset (pilot)").
  The viewer reads the source files directly on every request (no exported/copied data): a dataset dir's
  `samples.jsonl`, `tiers.json`, `preds_<model>.jsonl`, plus predictions/flags stored elsewhere that are
  referenced by `viewer_sources.json` (written by `eval/compare_report.py --viewer_dir`).

**Document tab:** filter the sidebar by language/format/tier/hard-case or search by id/schema/genre.
The **Predictions** chip row in the toolbar lists every model with a `preds_<model>.jsonl` file
(e.g. weak/strong baselines, or future Phase-0 runs like Qwen3-8B/Qwen3.8-27B/Llama-3.3-70B);
toggling a model on/off overlays small ✓/✗/∅ (correct / wrong / missing) badges directly next to
each gold span, and a ⚠ badge on a distractor span if that model fell for it — multiple models can
be toggled at once to compare them side by side. A full gold-vs-predicted table per record (all
discovered models as columns, correct values in green / wrong in red) is always shown below the text.

**Prompt chain tab:** an illustrative (review-only) rendering per schema of the domain background
prompt (entity/relation descriptions + generated example surface forms) and the chained extraction
prompts (e.g. a "kb_dict" stage that extracts only the ID, then a stage that extracts the rest for
those same entities), grounded with a real sample from the loaded dataset. This is a design/review
aid (`re_synth/prompt_chain.py`) and is *not* wired into the actual training/eval prompting in
`re_synth/prompting.py`.

`viewer/smoke_test.js` (`npm install jsdom && node viewer/smoke_test.js`) is a headless regression
test for the highlighting, dataset fallback, per-model overlay, and prompt-chain logic.

## Status
Pilot (300 synthetic he/fa/en samples, Llama-3.3-70B vs Claude Sonnet baselines, tiers, export, CPU smoke tests of all training scripts): see [plan §10](docs/plans/synth_dataset_and_finetune.md#10-execution-status-pilot-run-2026-11-10). Pilot data is in `data/pilot/`. Current blocking step: manual review of the pilot testset for realism vs. private company docs, then hardening — see [docs/status.md](docs/status.md).
