---
language:
  - fa
  - he
  - en
task_categories:
  - text-classification
pretty_name: Entity and slot verification
---

# Entity and slot verification

Binary verification of a proposed entity or typed entity-slot relation against its source document. The
builder targets 75% Persian per split, reports actual mix and document counts, and groups known document
families before sampling. English and Hebrew may be represented where eligible inputs contain them.

- `phase1_train.jsonl`, `phase1_dev.jsonl`, `phase1_test.jsonl`: stratified random candidate samples.
- `phase2_train.jsonl`: harder training examples and random controls; uses the same held-out splits as Phase 1.
- `manifest.json`: provenance, seed, quotas, difficulty cutoff, candidate counts and audit flags.

Rows include original source text, the proposed mention and entity type, optional slot role and value type,
a boolean label, a short reason and optional half-open character offsets. `maybe` is an inference policy,
not a dataset class. Frozen extractor outputs are separate local eval artifacts and may contain `null`
labels for unresolved claims. Do not mix them into GT or upload them by default.

Publish only when the exact sources and files have been cleared. This card does not assert release rights.
Training on synthetic pairs does not establish accuracy on real documents, especially for rare role types,
unseen formats, and evidence outside the model context.
