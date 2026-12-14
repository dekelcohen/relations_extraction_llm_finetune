---
language:
  - fa
  - he
task_categories:
  - text-classification
pretty_name: Entity and slot verification
configs:
  - config_name: phase1
    default: true
    data_files:
      - split: train
        path: phase1_train.jsonl
      - split: validation
        path: phase1_dev.jsonl
      - split: test
        path: phase1_test.jsonl
  - config_name: phase2
    data_files:
      - split: train
        path: phase2_train.jsonl
---

# Entity and slot verification

Binary verification of a proposed entity or typed entity-slot relation against its source document. The
release contains 2,400 rows per split, exactly 75% Persian and 25% Hebrew by candidate count.
The builder groups known document families before sampling; `manifest.json` reports document counts.

- `phase1_train.jsonl`, `phase1_dev.jsonl`, `phase1_test.jsonl`: stratified random candidate samples.
- `phase2_train.jsonl`: 1,200 long-distance examples and 1,200 random controls. Use the `phase1` validation
  and test splits for both phases; `phase2` exposes only training rows.
- `manifest.json`: provenance, seed, quotas, difficulty cutoff, candidate counts and audit flags.

Rows include original source text, the proposed mention and entity type, optional slot role and value type,
a boolean label, a short reason and optional half-open character offsets. `maybe` is an inference policy,
not a dataset class. Frozen extractor outputs are separate local eval artifacts and may contain `null`
labels for unresolved claims. Do not mix them into GT or upload them by default.

This private release contains synthetic verification examples. It does not include frozen extractor
predictions or SFT exports and does not grant public redistribution rights.
Training on synthetic pairs does not establish accuracy on real documents, especially for rare role types,
unseen formats, and evidence outside the model context.
