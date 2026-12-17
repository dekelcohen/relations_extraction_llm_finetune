# Fine-tuning Qwen4-35B-A3B for relation extraction

Research snapshot: 2026-12-17. No checkpoint was downloaded for training and no GPU run was performed.

## Executive summary

Start with **text-only SFT using Unsloth, its Qwen4-specific 4-bit loader, and rank-16 LoRA on attention and Gated DeltaNet projections only**. The exact model is `Qwen/Qwen4-35B-A3B`: an Apache-2.0 post-trained checkpoint, not Qwen3.5/3.6-35B-A3B, and no public base checkpoint was found.[^qwen-card][^qwen-repo][^unsloth-nf4][^unsloth-bnb] Its `3B active` designation describes sparse computation, not memory: the release has roughly **56.8B stored parameters** including a large n-gram table and an MTP module; putting rank-16 LoRA on both packed expert tensors across every layer adds roughly **923M trainable parameters**, versus about **14M** for the notebook's attention LoRA.[^qwen-config][^qwen-index][^unsloth-nf4][^tf-experts] Treat the shared A100 40 GB as a **short-context smoke-test target with auto-offload and ample host RAM**, not as a proven fit for the project's existing 8K-class training rows; keep a separate modern environment and measure load and training peaks before scaling.[^unsloth-bnb][^unsloth-training][^project-setup]

## 1. What to load

| Starting point | When to use it |
|---|---|
| [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) | Official post-trained BF16 source. Use as the reference checkpoint; too large to load entirely onto a 40 GB card.[^qwen-card][^qwen-config][^qwen-index] |
| [`unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit`](https://huggingface.co/unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit) | Recommended first A100-40 GB experiment. Unsloth demonstrates this exact checkpoint with attention LoRA and automatic layer offload; the notebook reports a roughly 45 GB download.[^unsloth-bnb] |
| [`unsloth/Qwen4-35B-A3B`](https://huggingface.co/unsloth/Qwen4-35B-A3B) + `load_in_4bit=True` | On-the-fly NF4 alternative from the official Unsloth notebook. Requires the much larger source download; on supported hardware Unsloth can use a hybrid experts-only NF4 configuration, but offload and memory pressure change what fits.[^unsloth-nf4][^unsloth-hybrid] |
| [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) | Do not start here on A100. Unsloth documents that the normal Transformers path can expand FP8 weights on Ampere. A special experts-only SM80 opt-in exists, but has different speed/memory trade-offs.[^qwen-fp8][^unsloth-sm80] |
| [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) | Fallback when the bnb path cannot fit. Unsloth supports attention LoRA over packed GGUF with `gguf_packed=True` and CPU/disk offload. This is a separate loader and export path; validate it independently.[^unsloth-gguf][^unsloth-training] |

**Do not try to fine-tune the OpenRouter ID.** OpenRouter's catalog maps `qwen/qwen4-35b-a3b` to the official Hub weights, but the model's public API exposes inference, not a documented adapter training or upload path. The project did not pin the provider for its historical comparisons. A frozen local run on the same checkpoint format and settings is the right control for measuring improvement from LoRA.[^openrouter][^openrouter-endpoints][^project-eval]

## 2. Why MoE changes the adapter choice

Qwen4-35B-A3B has 40 decoder layers, a 3:1 Gated DeltaNet / Qwen Sparse Attention pattern, 256 routed experts, and eight routed experts plus one shared expert active per token. The released architecture is `qwen4_moe`, not the `qwen4_exp` Flash-Next preview. The n-gram table adds about 20B parameters and MTP about 2B on top of the advertised 35B; the Hub's roughly 56.8B BF16 count implies about **114 GB of tensor payload** before loading overhead. Some training paths do not load all released components onto GPU, so disk size, host peak, and GPU peak are different numbers.[^qwen-card][^qwen-config][^qwen-index][^tf-placement][^unsloth-bnb]

| Adapter scope | What it changes | Recommendation |
|---|---|---|
| **Attention + DeltaNet** | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`. About 14M trainable parameters at rank 16. | Start here. Pass the explicit list; in Unsloth, omitting targets can opt into routed expert adaptation. Keep routed/shared experts, router, vision, n-gram table, and sparse-attention indexer frozen.[^unsloth-nf4][^unsloth-targets][^trl-sft] |
| **Packed routed experts** | `mlp.experts.gate_up_proj` and `mlp.experts.down_proj` are 3D `nn.Parameter`s, not per-expert `nn.Linear` modules. | Consider only as a controlled follow-up if attention-only plateaus. Use PEFT `target_parameters` or the exact Unsloth route documented for this architecture. Verify which tensors actually received adapters; `all-linear` and old dense gate/up/down targets are not evidence of routed-expert coverage.[^tf-experts][^peft-targets][^unsloth-mapping] |
| **Full fine-tuning or router training** | Updates much more state, and changing the router changes which experts a token visits. | Not the first experiment for this extraction task. The cited Qwen report's router optimizer result is from pretraining; it does not prescribe SFT hyperparameters or prove router adaptation helps extraction.[^qwen-paper-router][^tf-routing] |

**Expert LoRA sizing.** At rank `r`, a pair of factors for one expert matrix of size `d_in × d_out` costs `r(d_in + d_out)`. Here the packed shapes are `[256, 1024, 2048]` and `[256, 2048, 512]`, so rank 16 across 40 layers is `40 × 256 × 16 × (1024 + 2048 + 2048 + 512) = 922,746,880` adapter parameters before adding non-expert targets. Separate rank-16 gate, up, and down adapters would instead total about 1.26B; that is **not** the fused configuration. Sparse routing does not shrink the stored adapter/optimizer state to eight experts. The fused adapter alone is about 1.85 GB at BF16, before gradients, optimizer states and activations. PEFT's packed-parameter route has restrictions including zero LoRA dropout, compile caveats and limitations for combining adapters; do not assume a multi-GPU or serving backend handles the same adapter merely because it loads the base model.[^tf-experts][^peft-targets][^peft-layer][^peft-multiple]

## 3. Recommended runbook

1. **Isolate the environment.** Use a fresh Docker/micromamba environment under the project's designated shared mount. Do not upgrade the working 27B environment in place. The exact Transformers architecture appeared in **5.26.0**; the Unsloth BF16/NF4/bnb notebooks pin **Transformers 5.27.0** and **TRL 1.15.0**, and install recent Unsloth/zoo. Treat those notebooks as the compatibility reference; pin a known-good resolved environment and both checkpoint and tokenizer revisions once the smoke test passes. The existing repo pins are older and its fixed dense target list is not this recipe.[^tf-release][^unsloth-nf4][^unsloth-bnb][^project-setup][^project-trainer]
2. **Start with 1,024 tokens, microbatch 1, rank 16, and single-GPU auto-offload.** This is a conservative smoke budget, not a data-preparation target. Use complete prompt/answer examples that fit; do not truncate the closing JSON during the smoke test. Inspect load and first backward/optimizer peak separately, host RSS, and the offload plan. The pre-quantized bnb notebook reports about **12.7 GB GPU reserved** and **35 GB peak host RAM** on its T4 run with 28 of 40 layers offloaded; do not transpose that number to A100 or longer contexts. The load path also matters: Transformers issue reports document large CPU peaks when temporarily concatenating BF16 n-gram shards. If the smoke is slow or short on RAM, move the test to an 80 GB GPU or consider the packed-GGUF path; do not start with expert LoRA. Unsloth's 41–42 GB NF4 peaks at 1,024 tokens are a different experiment: rank-16 **including experts** on a 96 GB workstation GPU.[^unsloth-bnb][^unsloth-training][^tf-ram]
3. **Use one deliberate reasoning mode.** For short structured extraction without reasoning supervision, render train and eval with thinking off. For an experiment with teacher reasoning, use the template's reasoning field and consistently render the intended effort on both sides. The default effort is high; blindly copying the notebook's training render and inference render would mix high with off. Inspect tokenized labels: system/user tokens masked, answer and expected stop token supervised, and no lost JSON suffix. In a non-thinking run, check whether the prefilled think tags are masked or included, and keep the choice consistent across runs.[^qwen-card][^qwen-compat][^unsloth-nf4][^trl-template]
4. **Train and reload a tiny adapter before a full run.** Check the trainable names/count, finite loss and gradients, and a nonzero update on the intended adapter tensors. Save adapter plus tokenizer/processor and reload on the same revision, quantization, architecture/class and rendering settings. Confirm held-out generation with the adapter on and off before scheduling a larger job. Start with the exact training runtime for inference rather than assuming OpenRouter, an old vLLM engine, or an exported GGUF can load the same adapter.[^unsloth-nf4][^unsloth-training][^tf-placement][^vllm-recipe][^project-trainer]
5. **Make the comparison on held-out data.** Evaluate frozen vs adapted with identical chunking, scorer, template, reasoning mode, output budget and checkpoint format. Keep all 36 verified test rows out of training and checkpoint selection; keep validation source-disjoint where possible. Record lenient slot-F1, precision/recall, JSON validity **per chunk as well as per merged document**, and error categories. The project's OpenRouter Qwen4 reference is **0.9154** on the verified 36, with **138/143** independently valid chunks. Its **0.9009** on all 97 combines train and test and is not a held-out metric. For an SFT decision, report a paired comparison and check for regression on the existing sets, not just a single all-rows score.[^project-eval][^project-data]

### Minimal Unsloth smoke configuration

Illustrative adaptation of the official pre-quantized notebook, not a trained or tested script. `dataset` below is a Hugging Face Dataset with a `messages` column in chat format; each assistant message contains the target JSON string. Use a fresh compatible environment and measure actual memory.[^unsloth-bnb][^unsloth-nf4][^unsloth-training][^qwen-compat]

```python
from unsloth import FastLanguageModel
from unsloth.chat_templates import train_on_responses_only
from trl import SFTConfig, SFTTrainer

context = 1024
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen4-35B-A3B-unsloth-bnb-4bit",
    max_seq_length=context,
    load_in_4bit=True,
    offload_layers="auto",
)
model = FastLanguageModel.get_peft_model(
    model,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "in_proj_qkv", "in_proj_z", "out_proj"],
    r=16,
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
)

def render(example):
    return {"text": tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False,
        enable_thinking=False,
    )}

trainer = SFTTrainer(
    model=model, processing_class=tokenizer, train_dataset=dataset.map(render),
    args=SFTConfig(
        output_dir="outputs/qwen4-smoke",
        dataset_text_field="text", max_length=context, packing=False,
        per_device_train_batch_size=1, gradient_accumulation_steps=4,
        max_steps=10, learning_rate=1e-4, optim="adamw_8bit",
        report_to="none",
    ),
)
trainer = train_on_responses_only(
    trainer, instruction_part="<|im_start|>user\n",
    response_part="<|im_start|>assistant\n",
)
# Check decoded unmasked labels, trainable names, and a complete forward/backward.
trainer.train()
model.save_pretrained("outputs/qwen4-smoke/adapter")
tokenizer.save_pretrained("outputs/qwen4-smoke/adapter")
```

The smoke step count and learning rate are starting choices, not Qwen's published recipe. Before a real run, sample the exact token lengths after rendering, increase context incrementally, and decide whether to train on whole documents or the same chunk representation used in evaluation. Preserve overlap/deduplication semantics when comparing results.[^unsloth-training][^project-eval]

## 4. Hugging Face alternative and serving

- **Transformers + PEFT:** Qwen4 is upstream. The text-only `Qwen4MoeForCausalLM` and multimodal `Qwen4MoeForConditionalGeneration` are distinct loading paths; use the same one to reload your adapters. For expert-only experiments, PEFT documents `LoraConfig(target_modules=[], target_parameters=[...])` on the 3D expert names. This is supported by the tensor interface; the research did not find an upstream end-to-end expert-LoRA test on the full exact Qwen4 checkpoint. Check matched parameters and logits after save/reload.[^tf-release][^tf-placement][^peft-targets][^trl-sft]
- **Vanilla bnb is not the same as Unsloth NF4.** The generic Transformers bnb replacement works on linear-like modules; the packed `nn.Parameter` experts are not such modules. Do not infer that `BitsAndBytesConfig(load_in_4bit=True)` quantizes them or the n-gram table. Inspect actual devices/dtypes and resident memory. Unsloth adds MoE-specific handling, including expert NF4 and a fused grouped expert path.[^tf-bnb][^tf-experts][^unsloth-hybrid][^unsloth-expert-kernel]
- **TRL masking:** `assistant_only_loss=True` needs conversational examples and a generation-marked template. The original remote Qwen tokenizer is not a drop-in for TRL's mask API. Options are the [HF Qwen4 processor](https://huggingface.co/huggingface/Qwen4-35B-A3B-processor), whose template includes generation markers, or pre-tokenized official token IDs and labels using `Qwen4ChatEncoder.render_tokens_and_labels`. The Qwen `tokenizer-compat` template also has markers, but its rendered text can map to different token IDs than the original encoder; keep tokenizer and render path fixed for train/eval. Verify the stop token and `<think>` prefix treatment rather than assuming mask parity.[^trl-template][^hf-processor][^qwen-encoder][^qwen-compat]
- **What HF demonstrated:** HF's launch article shows an exact-checkpoint `AsyncGRPOTrainer` + LoRA example, not a published SFT/expert-target recipe. TRL tests SFT on a tiny Qwen4-MoE architecture, not a full-size expert-adapted run. Those are useful compatibility signals, not evidence that GRPO is needed or that a full run fits a specific card.[^hf-launch][^trl-sft]
- **Deployment:** The official vLLM recipe documents a much newer engine than the project's pinned runtime, separate n-gram placement, and hardware-dependent formats. An upstream test served an `lm_head`-only adapter on full Qwen4-35B-A3B-FP8 on Blackwell; it did not validate attention, DeltaNet, or expert adapters on A100. Validate attention-LoRA `save → reload → generate` in Unsloth first. Before switching engines, compare adapter-on and adapter-off outputs on the same checkpoint format and revision, then check greedy token or logit parity against the training runtime. Merging/exporting and preserving MTP are separate acceptance tests.[^vllm-recipe][^vllm-head][^tf-placement][^project-setup]
- **vLLM packed-expert and A100 caveats:** For a model using a 2D MoE wrapper, vLLM requires `--enable-mixed-moe-lora-format` and `is_3d_lora_weight: true` to load fused 3D PEFT expert adapters. This is a format requirement, not evidence that the exact Qwen4 adapter works. Separately, at the cited revision the small-token SM80 Triton hyper-connection down/inject path reads the weight directly without the LoRA guard used by other paths. Source inspection suggests it can bypass deltas on those specific targets; this was not reproduced on A100. The recommended targets exclude them. If testing them later, check single-request decode parity with and without `VLLM_BATCH_INVARIANT=1`, which disables that branch at the cited revision.[^vllm-layout][^vllm-hc]

## 5. Official paper and what it does not establish

The [QwenLM/Qwen4](https://github.com/QwenLM/Qwen4) release repo cites *On the Design of Qwen3.8-Next Architecture: Evaluation, Efficiency, and Training Stability*. It describes Flash-Next and architecture/pretraining ablations: why recurrent Gated DeltaNet is interleaved with retrieval-capable attention, and why a deterministic n-gram table can add capacity with low compute and host prefetch. A 35B-A3B ablation is not identified as this released checkpoint. The technical report does not disclose this exact checkpoint's SFT dataset or hyperparameters, nor does it establish a post-training recipe for expert/router adaptation. Use the released checkpoint config for exact shapes and the Unsloth notebook for the practical SFT starting point.[^qwen-repo][^qwen-paper][^qwen-paper-ngram][^qwen-paper-router][^qwen-config][^unsloth-nf4]

## Confidence assessment

- **High:** exact checkpoint identity, licensing and published anatomy; first Transformers release containing Qwen4; explicit Unsloth attention targets and adapter parameter-count arithmetic. The generic bitsandbytes linear replacement is not evidence of quantization of 3D experts.[^qwen-card][^qwen-config][^tf-release][^tf-experts][^tf-bnb][^unsloth-nf4]
- **Moderate:** attention-only 4-bit is the best first experiment for this repo. Exact notebooks and code exist, but the recommended smoke settings and loss-mask checks have not been run here; 40 GB fit and throughput depend on RAM, context, offload, and the resolved software stack.[^unsloth-bnb][^unsloth-training][^project-setup]
- **Low/unverified:** exact vLLM/SGLang serving parity for Qwen4 expert adapters on the deployed hardware, multilayer expert adaptation benefits on this dataset, and any private/nonpublic base checkpoint. No claim that 8K sequences fit on one A100-40 GB or that QLoRA beats the OpenRouter baseline.[^vllm-recipe][^project-setup][^project-eval][^qwen-repo]

## Sources

[^qwen-card]: [Qwen model card, pinned revision, README.md:3–68 and 121–131](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/README.md#L3).
[^qwen-config]: [Official config.json, revision `c93e56b8`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/config.json#L1) (architecture, periods, expert and embedding settings).
[^qwen-index]: [Official model.safetensors.index.json, revision `c93e56b8`](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) (stored weight names and byte count); [Hub API metadata](https://huggingface.co/api/models/Qwen/Qwen4-35B-A3B) (safetensors count).
[^qwen-fp8]: [Qwen official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8).
[^qwen-repo]: [QwenLM/Qwen4](https://github.com/QwenLM/Qwen4), [README.md:19–50](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md#L19-L50) and [citations and license:151–181](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/README.md#L151-L181).
[^qwen-paper]: [Qwen technical report, pp. 1, 3–5](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/tech_report.pdf#page=3).
[^qwen-paper-ngram]: [Qwen technical report, n-gram capacity/placement, pp. 14–15](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/tech_report.pdf#page=14).
[^qwen-paper-router]: [Qwen technical report, optimizer assignment, p. 16](https://github.com/QwenLM/Qwen4/blob/a2d8b7b6ebc9500b13725877f2cefacae5e72e25/tech_report.pdf#page=16).
[^qwen-compat]: [Qwen tokenizer-compat chat_template.jinja:102–120, 195–226](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenizer-compat/chat_template.jinja#L195), and `tokenizer-compat/README-tokenizer.md` in that release (token-ID compatibility caveat).
[^qwen-encoder]: [Official encoding_qwen4.py:331–453](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/encoding_qwen4.py#L331), [tokenization_qwen4.py:302–345](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/tokenization_qwen4.py#L302).
[^unsloth-training]: [Unsloth exact-model training guide](https://unsloth.ai/docs/models/qwen4/train), including attention/expert options, format comparison, offload, and save/export.
[^unsloth-nf4]: [unslothai/notebooks](https://github.com/unslothai/notebooks), [NF4 training script:27–177](https://github.com/unslothai/notebooks/blob/7ad16010f0b4e181a873f74af15db418f89e30d7/python_scripts/Qwen4_%2835B_A3B%29-Conversational_NF4.py#L27-L177), [inference and export:230–299](https://github.com/unslothai/notebooks/blob/7ad16010f0b4e181a873f74af15db418f89e30d7/python_scripts/Qwen4_%2835B_A3B%29-Conversational_NF4.py#L230-L299).
[^unsloth-bnb]: [unslothai/notebooks](https://github.com/unslothai/notebooks), [bnb 4-bit training script:57–100](https://github.com/unslothai/notebooks/blob/7ad16010f0b4e181a873f74af15db418f89e30d7/python_scripts/Qwen4_%2835B_A3B%29-Conversational_bnb_4bit.py#L57-L100), [measured memory:230–234](https://github.com/unslothai/notebooks/blob/7ad16010f0b4e181a873f74af15db418f89e30d7/python_scripts/Qwen4_%2835B_A3B%29-Conversational_bnb_4bit.py#L230-L234).
[^unsloth-gguf]: [unslothai/notebooks](https://github.com/unslothai/notebooks), [GGUF Q4 notebook script:43–111](https://github.com/unslothai/notebooks/blob/7ad16010f0b4e181a873f74af15db418f89e30d7/python_scripts/Qwen4_%2835B_A3B%29-GGUF_Conversational_Q4_K_XL.py#L43-L111).
[^unsloth-targets]: [unslothai/unsloth](https://github.com/unslothai/unsloth), [tests/test_moe_lora_targets.py:698–722](https://github.com/unslothai/unsloth/blob/9db3f731e4f91797a252301e876181f686f54201/tests/test_moe_lora_targets.py#L698-L722).
[^unsloth-mapping]: [unslothai/unsloth](https://github.com/unslothai/unsloth), [unsloth/models/_utils.py:17042–17124](https://github.com/unslothai/unsloth/blob/9db3f731e4f91797a252301e876181f686f54201/unsloth/models/_utils.py#L17042-L17124).
[^unsloth-hybrid]: [unslothai/unsloth](https://github.com/unslothai/unsloth), [unsloth/models/nf4_hybrid.py:21–94](https://github.com/unslothai/unsloth/blob/9db3f731e4f91797a252301e876181f686f54201/unsloth/models/nf4_hybrid.py#L21-L94).
[^unsloth-expert-kernel]: [unslothai/unsloth-zoo](https://github.com/unslothai/unsloth-zoo), [unsloth_zoo/temporary_patches/qwen4_exp.py:1710–1735](https://github.com/unslothai/unsloth-zoo/blob/97b6ef7126d9e5dff367bc55c9fd9ff21d83e9bb/unsloth_zoo/temporary_patches/qwen4_exp.py#L1710-L1735) and [moe_utils_bnb4bit.py:16–23](https://github.com/unslothai/unsloth-zoo/blob/97b6ef7126d9e5dff367bc55c9fd9ff21d83e9bb/unsloth_zoo/temporary_patches/moe_utils_bnb4bit.py#L16-L23).
[^unsloth-sm80]: [unslothai/unsloth](https://github.com/unslothai/unsloth), [unsloth/models/_fp8_experts_sm80.py:3–17](https://github.com/unslothai/unsloth/blob/9db3f731e4f91797a252301e876181f686f54201/unsloth/models/_fp8_experts_sm80.py#L3-L17).
[^tf-release]: [huggingface/transformers](https://github.com/huggingface/transformers), [Qwen4 model source at v5.26.0 commit `29794f6`](https://github.com/huggingface/transformers/blob/29794f6f32e02c53c7ef47e0435fe51e5dd569cb/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py), and [API docs, lines 16–22](https://github.com/huggingface/transformers/blob/af060611f1a6e3714c5ee13e45a9178868df7412/docs/source/en/model_doc/qwen4_moe.md#L16-L22).
[^tf-experts]: [huggingface/transformers](https://github.com/huggingface/transformers), [src/transformers/models/qwen4_moe/modeling_qwen4_moe.py:643–697](https://github.com/huggingface/transformers/blob/af060611f1a6e3714c5ee13e45a9178868df7412/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L643-L697).
[^tf-routing]: [huggingface/transformers](https://github.com/huggingface/transformers), [modeling_qwen4_moe.py:699–741](https://github.com/huggingface/transformers/blob/af060611f1a6e3714c5ee13e45a9178868df7412/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L699-L741).
[^tf-placement]: [huggingface/transformers](https://github.com/huggingface/transformers), [modeling_qwen4_moe.py:988–1031](https://github.com/huggingface/transformers/blob/af060611f1a6e3714c5ee13e45a9178868df7412/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py#L988-L1031) and `src/transformers/models/qwen4_moe/modular_qwen4_moe.py` in the same revision (MTP load behavior).
[^tf-ram]: [huggingface/transformers](https://github.com/huggingface/transformers), [CPU n-gram table peak report](https://github.com/huggingface/transformers/issues/51981) and [offload issue](https://github.com/huggingface/transformers/issues/51714). These describe reported behaviors, not benchmarks of the recommended Unsloth build.
[^tf-bnb]: [huggingface/transformers](https://github.com/huggingface/transformers), [src/transformers/integrations/bitsandbytes.py:162–215](https://github.com/huggingface/transformers/blob/af060611f1a6e3714c5ee13e45a9178868df7412/src/transformers/integrations/bitsandbytes.py#L162-L215).
[^peft-targets]: [huggingface/peft](https://github.com/huggingface/peft), [docs/source/package_reference/lora.md:411–451](https://github.com/huggingface/peft/blob/f65931fd144f37ceb796831e6acefd99402a32bb/docs/source/package_reference/lora.md#L411-L451) and [src/peft/tuners/lora/config.py:685–697](https://github.com/huggingface/peft/blob/f65931fd144f37ceb796831e6acefd99402a32bb/src/peft/tuners/lora/config.py#L685-L697).
[^peft-layer]: [huggingface/peft](https://github.com/huggingface/peft), [src/peft/tuners/lora/layer.py:2573–2694](https://github.com/huggingface/peft/blob/f65931fd144f37ceb796831e6acefd99402a32bb/src/peft/tuners/lora/layer.py#L2573-L2694).
[^peft-multiple]: [huggingface/peft](https://github.com/huggingface/peft), [src/peft/tuners/lora/model.py:400–418](https://github.com/huggingface/peft/blob/f65931fd144f37ceb796831e6acefd99402a32bb/src/peft/tuners/lora/model.py#L400-L418).
[^trl-template]: [huggingface/trl](https://github.com/huggingface/trl), [docs/source/chat_templates.md:25–33](https://github.com/huggingface/trl/blob/921dd1e928f812299cce5595c81be4bf564d0f31/docs/source/chat_templates.md#L25-L33), and [trl/trainer/sft_trainer.py:1082–1102](https://github.com/huggingface/trl/blob/921dd1e928f812299cce5595c81be4bf564d0f31/trl/trainer/sft_trainer.py#L1082-L1102).
[^trl-sft]: [huggingface/trl](https://github.com/huggingface/trl), [tests/test_sft_trainer.py:627–664](https://github.com/huggingface/trl/blob/921dd1e928f812299cce5595c81be4bf564d0f31/tests/test_sft_trainer.py#L627-L664).
[^hf-processor]: [HF non-remote processor, chat_template.jinja:199–214](https://huggingface.co/huggingface/Qwen4-35B-A3B-processor/blob/97188f0b9395837c8d11643d09670291a9634dea/chat_template.jinja#L199).
[^hf-launch]: [huggingface/blog](https://github.com/huggingface/blog), [qwen4.md:329–375](https://github.com/huggingface/blog/blob/fd5da82198e2367fbc1e8173683aeb6e2478ac7b/qwen4.md#L329-L375).
[^openrouter]: [OpenRouter model page](https://openrouter.ai/qwen/qwen4-35b-a3b) and [model catalog JSON](https://openrouter.ai/api/v1/models).
[^openrouter-endpoints]: [OpenRouter exact model endpoints API](https://openrouter.ai/api/v1/models/qwen/qwen4-35b-a3b/endpoints).
[^vllm-recipe]: [vLLM exact-model reference recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B).
[^vllm-head]: [vLLM lm_head-only patch and full Qwen4-FP8 validation](https://github.com/vllm-project/vllm/pull/73121).
[^vllm-layout]: [vLLM 2D/3D MoE adapter layout contract](https://github.com/vllm-project/vllm/blob/94ca28fcb0f2202f55e5ff97e544789675512fee/docs/features/lora.md#L320-L366).
[^vllm-hc]: [vLLM SM80 branch selection](https://github.com/vllm-project/vllm/blob/94ca28fcb0f2202f55e5ff97e544789675512fee/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L132-L140) and [down/inject forward paths](https://github.com/vllm-project/vllm/blob/94ca28fcb0f2202f55e5ff97e544789675512fee/vllm/models/qwen4_exp/nvidia/hyperconnection.py#L203-L234).
[^project-setup]: [dekelcohen/relations_extraction_llm_finetune](https://github.com/dekelcohen/relations_extraction_llm_finetune); local checkout: `configs/machines/a100.env:1,16–23`, `configs/machines/a100x4.env:20–23`, `README.md:25–37`, `envs/requirements-unsloth.txt:3`, `docs/reproduce.md:47,77,107`, and `docs/status.md:82–86`.
[^project-trainer]: Local checkout: `scripts/pipeline/sft_qlora.sh:24–37`, `train/sft_unsloth.py:51–60`, and `eval/predict.py:139–146`.
[^project-eval]: Local checkout: `docs/status.md:73–75,177`, `eval/predict_inss3_openrouter.py:21–24`, and `eval/predict_qwen4_inss.py:17–36,51–61`.
[^project-data]: Local checkout: `data/inss_hard_3_verified/README.md:13–22` and `docs/reproduce.md` (retaining the 36 verified documents for evaluation only).
