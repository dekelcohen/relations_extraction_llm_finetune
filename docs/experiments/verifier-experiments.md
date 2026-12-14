# Verifier experiments

## Contract

Verify only candidates proposed by an upstream extractor (Llama-3.3-70B or Qwen3.8-27B). An entity
check gets source document, proposed entity, and entity type. A relation check also gets candidate value
and semantic slot role (e.g. `supplier`) with value type (e.g. `org`). A nearby organization alone does
not demonstrate a supplier relation. No verifier adds or corrects upstream candidates.

| Output | Meaning |
|---|---|
| `true` | Source supports this entity/type or typed relation. |
| `false` | Source contradicts the claim or the proposed content is unsupported. |
| `maybe` | Inference-only abstention between dev-calibrated probability thresholds. Not a GT label. |

Use the score as calibrated `P(true)`, not as the model's self-reported confidence. Return a short
source-grounded reason when the generative verifier can produce one; encoder-only output has no free-text
rationale. Evidence offsets are optional and use half-open character ranges in the original document.
`null` on a frozen candidate means unadjudicated, not `false` or a third training label.

## Dataset phases

```powershell
$env:RE_DATA_SOURCE="local"
python -m re_synth.verification build --limit 2400
python -m re_synth.verification build --limit 2400 --failures outputs\eval\qwen4b-train.preds.jsonl
python -m re_synth.verification freeze --source data\pilot\samples_corrected.jsonl --predictions data\pilot\preds_weak.jsonl --model llama-3.3-70b --out data\verification\frozen_llama_pilot.jsonl
```

- Phase 1 uses train-eligible typed GT, verified planted decoys, cross-record and wrong-role swaps, and controlled entity-type
  negatives. It groups known document variants before splitting, checks exact and near-duplicate candidates,
  and targets 75% Persian per split. Inspect actual row and document mix in `manifest.json`.
- Phase 2 mixes harder training rows with random controls. The long-distance cutoff comes from unique
  entity/value offsets in Phase 1 train positives. For 4B errors, use a saved extraction run on eligible
  training docs. Cached dev/test-only 4B outputs must not contribute training rows. Failed outputs are
  counted separately from extracted negative claims.
- Freeze real candidates separately from GT-derived rows. Keep missing, invalid and empty runs visible in
  the manifest. Do not mix gold-injected diagnostic candidates into the end-to-end comparison. Audit
  ambiguous aliases, insufficient GT, and repeated mentions manually before treating unresolved rows as GT.

## System 1 pair verifier

| Track | Candidate model | Experiment |
|---|---|---|
| Decoder SLM | Qwen3-4B, 4-bit | Compare prompted base against verifier-only QLoRA. Score `true` vs `false` at the decision prefix; collect short explanations separately. |
| Encoder-only | ModernBERT, multilingual RoBERTa/XLM-R, open Jev/System 1 candidates | Fine-tune a binary classifier, compare Persian coverage and effective context at fixed candidate budget, and report latency. Exact Jev/System 1 checkpoint is TBD pending leaderboard, availability, license and Persian smoke checks. |

For each fixed extractor run, compare accept-all, prompted Qwen, QLoRA Qwen and encoders. Calibrate only on
dev; freeze thresholds before held-out evaluation. Report false positives removed, true positives lost,
coverage/abstention, PR-AUC and calibration alongside precision/recall/F1. Track the grounded candidate
recall ceiling: recall lost before verification cannot be recovered by a filter. Break down by language,
entity or relation, distance, and extractor. Report VRAM and latency separately from extraction. A score
on known frozen candidates is not by itself end-to-end record F1.

<details>
<summary>Model commands</summary>

```powershell
python eval\verifier_eval.py export-sft --train data\verification\phase2_train.jsonl --with-reason
python eval\verifier_eval.py export-sft --train data\verification\phase1_dev.jsonl --out data\verification\sft_val.jsonl --with-reason
python train\sft_unsloth.py --model unsloth/Qwen3-4B-unsloth-bnb-4bit --load_in_4bit --train data\verification\sft_train.jsonl --val data\verification\sft_val.jsonl --out outputs\verifier-sft --r 16 --lr 2e-4 --bs 1 --ga 16
python eval\verifier_eval.py run --backend qwen --dev data\verification\frozen_llama_grpo_dev.jsonl --test data\verification\frozen_llama_pilot.jsonl --with-reason --out outputs\verifier-qwen
python eval\verifier_eval.py run --backend qwen --adapter outputs\verifier-sft --dev data\verification\frozen_llama_grpo_dev.jsonl --test data\verification\frozen_llama_pilot.jsonl --with-reason --out outputs\verifier-qwen-ft
python train\verifier_encoder.py --base xlm-roberta-base --train data\verification\phase2_train.jsonl
python eval\verifier_eval.py run --backend encoder --model outputs\verifier-encoder --dev data\verification\frozen_llama_grpo_dev.jsonl --test data\verification\frozen_llama_pilot.jsonl --out outputs\verifier-encoder-eval
```

`.jsonl` verdict outputs retain every candidate, including abstentions. `accepted.jsonl` keeps only `true`.
`--target-precision` controls the accept side; `--target-npv` controls the reject side. If dev cannot meet
a side's target, that side stays disabled. Optional decoder explanations are generated after the binary
score and discarded if quoted evidence is not verbatim.
Add `--end-to-end` when evaluating an entire frozen run to report slot and record metrics from its source
manifest. Rejecting or abstaining on the entity drops its record; rejecting a slot leaves its record intact.
Upstream records without a usable entity have no claims to accept. They still count in the unfiltered baseline.

</details>

## GPU agent handoff: fine-tune next

**Ready:** Private HF data is published and pinned; frozen candidates can be rebuilt from cached
extractor outputs. **Not run:** Qwen 4-bit training or GPU scoring. Use an authorized CUDA host
with BF16 support (A100-class preferred) and the existing compatible Unsloth/PyTorch environment.
Run from the repo root. Authenticate to HF with a read credential; never put tokens in commands or logs.
No upstream model calls are needed.

<details>
<summary>Linux CUDA commands and completion checks</summary>

Verify CUDA/BF16, restore only the pinned verification group, and regenerate chat SFT files locally:

```bash
nvidia-smi
python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()'
python train/hf_data.py restore verification
V=data/verification
python eval/verifier_eval.py export-sft --train "$V/phase2_train.jsonl" --out "$V/sft_train.jsonl" --with-reason
python eval/verifier_eval.py export-sft --train "$V/phase1_dev.jsonl" --out "$V/sft_val.jsonl" --with-reason
```

Train a fresh verifier-only adapter. Smoke three longest examples first; skip validation for this
VRAM check. Full run uses the explicit 2,400-row dev split and leaves Phase 1 test untouched.

```bash
BASE=unsloth/Qwen3-4B-unsloth-bnb-4bit
python train/sft_unsloth.py --model "$BASE" --load_in_4bit --max_len 8192 \
  --train "$V/sft_train.jsonl" --out outputs/verifier-sft-smoke \
  --r 16 --lr 2e-4 --bs 1 --ga 1 --val_frac 0 --max_steps 3 --longest_first 3
python train/sft_unsloth.py --model "$BASE" --load_in_4bit --max_len 8192 \
  --train "$V/sft_train.jsonl" --val "$V/sft_val.jsonl" --out outputs/verifier-sft \
  --r 16 --lr 2e-4 --bs 1 --ga 16 --epochs 2
```

Before full training, confirm finite smoke loss, a saved adapter, and enough VRAM headroom.
After training, fetch only the two managed GT inputs that are missing locally; keep their resolved
revisions or SHA-256 digests with the run. Freeze the same 22 verified holdouts for both extractors.

```bash
RE_DATA_SOURCE=hf python - <<'PY'
from pathlib import Path
from shutil import copyfile
from train.hf_data import resolve_path

for dst in map(Path, ("data/stage_2_RL_GRPO/grpo_dev.jsonl", "data/hard_inss3/eval.jsonl")):
    if not dst.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        copyfile(resolve_path(dst), dst)
PY
python -m re_synth.verification freeze --source data/stage_2_RL_GRPO/grpo_dev.jsonl \
  --predictions data/stage_2_RL_GRPO/preds_weak.jsonl --model llama-3.3-70b \
  --out "$V/frozen_llama_grpo_dev.jsonl"
python -m re_synth.verification freeze --source data/hard_inss3/eval.jsonl \
  --predictions outputs/eval/llama-3.3-70b-inss3.verified.preds.jsonl --model llama-3.3-70b \
  --out "$V/frozen_llama_inss3.jsonl"
python -m re_synth.verification freeze --source data/hard_inss3/eval.jsonl \
  --predictions outputs/eval/qwen3.8-27b-ft-stage2-int4-medium.inss3-verified.preds.jsonl \
  --model qwen3.8-27b-ft-stage2-int4-medium --out "$V/frozen_qwen27b_inss3.jsonl"

for extractor in llama qwen27b; do
  for arm in base qlora; do
    adapter=()
    if [ "$arm" = qlora ]; then adapter=(--adapter outputs/verifier-sft); fi
    python eval/verifier_eval.py run --backend qwen --model Qwen/Qwen3-4B "${adapter[@]}" \
      --dev "$V/frozen_llama_grpo_dev.jsonl" --test "$V/frozen_${extractor}_inss3.jsonl" \
      --end-to-end --out "outputs/verifier-${arm}-${extractor}"
  done
done
```

Keep accept-all, base, and fine-tuned results paired. Record training peak VRAM, checkpoint identity,
seed, loss, run duration, and evaluator latency, calibrated coverage, and slot/record P/R/F1. If
dev disables acceptance, report it; don't tune on the 22 test documents. Run optional `--with-reason`
separately from latency comparison. Keep adapters, scored claims, and logs on the authorized host.

</details>

## Release boundary

Local pilot: 2,400 rows per Phase 1 split and 2,400 Phase 2 training rows, all exactly 75% Persian.
Phase 2 has 1,200 long-distance rows (cutoff: 142 characters) and 1,200 random controls. Automated audit
checked quotas, labels, evidence offsets, split isolation and 59 same-type role swaps; no human adjudication.
The available 4B extraction cache overlaps only held-out documents; it did not contribute training rows.
Frozen Llama runs contain 3,198 GRPO dev and 2,482 pilot candidates, of which 135 and 671 respectively
have unresolved GT. Keep them out of binary accuracy; full extraction scoring still includes their documents.
The same 22 verified Persian Hard INSS 3 documents also have fixed Llama-3.3-70B and Qwen3.8-27B
candidate lists (1,120 and 1,202 claims). Their grounded relation recall ceilings are 72.0% and 73.7%
under this verifier's matching policy, before any filtering. The unverified distance-only slice is not
used to label either run. Rebuild the lists with pinned local `data\hard_inss3\eval.jsonl` and the
`*.verified.preds.jsonl` or `*.inss3-verified.preds.jsonl` paths in
`data\hard_inss3_verified_test\viewer_sources.json`.
A cached `distilroberta-base` CPU smoke tested training, calibration
and verdict export on 32 rows per split. An end-to-end rerun with the same encoder and 32 calibration
rows completed on both full INSS 3 candidate lists. The dev scores did not meet the 90% acceptance
target, so acceptance stayed disabled. Coverage (reject or accept among resolved claims) was 18.6%
for Llama and 19.6% for Qwen; accepted-only slot F1 was zero on both. This tests report plumbing,
not Persian model quality. Qwen GPU verification and the multilingual encoder comparison remain open.

Generated files remain Git-ignored. The four approved splits, manifest and card are published privately
at [Shani123/re-verification-hefa](https://huggingface.co/datasets/Shani123/re-verification-hefa).
Use `python train/hf_data.py pull verification` to fetch the revision pinned in `hf_datasets.json`.
On HF, select `phase1` for train/validation/test and `phase2` for hard training; reuse Phase 1
validation and test for both. Do not upload frozen extraction files, SFT exports, or provider logs.
