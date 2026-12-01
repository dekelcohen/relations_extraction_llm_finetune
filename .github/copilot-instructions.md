# Copilot instructions for this repository

## Model selection for agent work

Pick the model/reasoning-effort by task type:

- **Planning, complex logic, and troubleshooting** (e.g. designing the training pipeline, debugging GRPO/reward issues, reasoning through forgetting trade-offs, architecture decisions like §8's extract→candidate→verify split): use **Claude Opus, high reasoning effort**.
- **Implementation plans** (turning an agreed plan into concrete file/code changes, writing scripts, routine edits): use **Claude Sonnet 5.5, medium reasoning effort**.
- **Synthetic data generation work** (`re_synth/` pipeline, injection/distractor generation, judge/verifier prompts): use either **Sonnet** or **GPT Terra** — this is not yet settled; **try both and validate** (compare injected-sample quality, verifier pass rate, manual audit error rate) before standardizing on one.

**Cost rule:** once complex planning is complete (design agreed, script/plan written), hand training + eval execution to a **Claude Sonnet 5.5, medium reasoning** subagent instead of running it on the planning tier.

When unsure which bucket a task falls into, default to the planning/troubleshooting tier (Opus high) rather than under-provisioning reasoning for a task that turns out to be complex.

### Model provider: Copilot only for Claude / GPT models

**Claude Sonnet, Claude Opus, and OpenAI GPT 6.1 (and other versions) models — Astra, Sol, Terra, Luna — must be called only through the Copilot provider, `copilot-<model id>`** (e.g. `copilot-claude-sonnet-5.5`, `copilot-claude-opus-5.5`, `copilot-gpt-6.1-terra`; routed by `re_synth/llm.py` to the Copilot CLI). Do not call them via OpenRouter or other providers. Use OpenRouter only for models the Copilot provider does not serve (e.g. Llama).

## Hard INSS synthetic batches

To generate a new INSS-hard batch (`hard_inss4`, ...) follow `docs/datasets/inss_hard_generation.md`. It holds every agreed rule: models, content policy, schemas, difficulty checks, HF single-source and the step-by-step flow. Do not change those rules without the user's approval.

## Milestones: commit + push to GitHub and HF

At the end of **every stable task / milestone** (e.g. after synthetic generation, before and after a training run, after an eval/report update):

1. Update `docs/status.md` (milestone table, open issues, next items).
2. `git add -A && git commit` (with the Copilot co-author trailer) and `git push` — code, docs, and data under `data/` that fits GitHub (< 100 MB per file).
3. Push artifacts too big for GitHub (adapters, checkpoints, large datasets) to private HF Hub repos with `python scripts/hf_sync.py push <dir> --repo Shani123/<name>`; this updates `hf_artifacts.json`, which must be committed. Another machine resumes with `git pull && python scripts/hf_sync.py pull`.

Never commit `.env` (holds `OPENROUTER_API_KEY`, `HF_TOKEN`).

## Remote A100 host (shared)

GPU work too big for the local RTX 3070 (8 GB) runs on the shared A100 40GB host `10.53.160.181` (credentials are not stored in the repo; ask the user).

- **Always use Docker** there, the same `docker/` slim image as locally (micromamba envs on a mounted volume). Never use host venvs, and never touch other users' containers or images.
- **Code location:** `/mnt/tv_developers/projects/vla/NLP`. Commit and push from the local machine, then `git pull` there; don't rsync working copies. The HF cache/models and the micromamba envs also live **strictly under this mount** (never on the host's `/` disk).
- **Never copy `.env`** or write any secret to that host. If a step needs `HF_TOKEN`, pass it at runtime from the local machine (`docker exec -e HF_TOKEN=...`), or do the HF push locally.
- **The disk is shared, so keep the footprint minimal:** keep one model copy, no frequent checkpoints, no many-file dumps, clean pip/conda caches, and keep logs small. Upload adapters and checkpoints to private HF repos (`scripts/hf_sync.py`) instead of keeping them there.
- **Critical: release GPU VRAM after training and evaluation.** At the end of the last requested stage, or if the run fails or is stopped, terminate only GPU processes belonging to our completed run; do not interrupt a still-running requested stage or anyone else's work. Stop our watchdog (`remote.sh --machine a100 watchdog-stop`) and, if no other work is using it, stop our container (`docker stop relx-eval-dev-1`). Verify with `nvidia-smi` and container process ownership that our processes have exited and their VRAM is released; report any remaining foreign GPU usage rather than terminating it. Use a watchdog `--deadline-h` where appropriate so our container is stopped if the agent stalls.
- **Respect GPU evacuations:** after training has run stably for at least two minutes, count unexplained container stops separately for each run. A third such stop without a logged OOM or technical failure means stop attempting that run; do not restart or clear its guard without the user's explicit instruction. An unexplained stop is not proof of who stopped the container. Never interfere with other users' jobs.
- **Publish reports:** after training and evaluation, commit and push the generated summary and error-analysis reports so they can be viewed from another machine. `outputs/` is ignored, so explicitly add the final report artifacts (for example `git add -f outputs/report/pilot_compare.html`) after reviewing them; don't commit secrets or unrelated scratch files. Push large artifacts to the private HF Hub as above.
