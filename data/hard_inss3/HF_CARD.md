---
license: other
license_name: research-internal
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
- config_name: raw_v2
  data_files:
  - {split: train, path: raw/articles_hf.jsonl}
- config_name: raw_v3
  data_files:
  - {split: train, path: raw/articles.jsonl}
---
# re-inss-hard (PRIVATE)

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
- Raw articles are copyrighted INSS content, kept for internal research only. Do not make this repo public.
- People and facts in the samples are fictional. Real names appear only as cited distractors or in name pools.
- `hard_inss3` grows to 100 docs (80 train / 20 eval). Its row count is in `meta.jsonl`; pinned revisions are in `hf_datasets.json`.
