---
language: [fa]
pretty_name: INSS Hard 3 Verified
task_categories: [token-classification, text-generation]
configs:
- config_name: default
  data_files:
  - {split: train, path: train.jsonl}
  - {split: test, path: test.jsonl}
---

# INSS Hard 3 Verified

Use [INSS Hard 3 Verified](https://huggingface.co/datasets/Shani123/inss_hard_3_verified) for new Hard INSS 3 training and evaluation. The rows are synthetic, and the original INSS source articles are publicly available. Downloading the dataset files from Hugging Face requires repository access. Use the original snapshots to reproduce historical results.

| Split | Original verified | Verified after repair | Total |
|---|---:|---:|---:|
| Train | 45 | 16 | 61 |
| Test | 22 | 14 | 36 |

- Every row has `meta.verification_status: verified`. Identify repaired rows with `meta.verification_method: distance_repair`; these passed the insertion-only repair checks and GPT-6.2 Sol blind extraction at slot F1 ≥ 0.90. Their original gold and decoys are unchanged. The 67 original rows retain their historical verification; they were not re-filtered at 0.90.
- Keep test out of training. Report the 22 original test rows separately from the 14 repaired diagnostic rows for comparison with historical runs. The diagnostic row that scored 0.896 was excluded.

From the project root, run `python train/hf_data.py restore inss_hard_3_verified` to download both pinned splits under `data/inss_hard_3_verified/`. Code can use `train.hf_data.resolve_path` on the same paths without restoring.

```python
from datasets import load_dataset

ds = load_dataset("Shani123/inss_hard_3_verified", token=True)
```
