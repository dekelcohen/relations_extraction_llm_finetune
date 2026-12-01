# Hard INSS 3: distance-reject training mix

Opt-in variant on private Hugging Face: [`Shani123/re-inss-hard`, config `hard_inss3_distance_mix`](https://huggingface.co/datasets/Shani123/re-inss-hard/viewer/hard_inss3_distance_mix). **61 train rows: 45 verified + 16 distance-only rejects.** Its test split has the original 22 verified documents as the primary benchmark plus 15 distance-only rejects as a separately scored diagnostic.

Every row carries `meta.verification_status` (`verified` or `distance_only_reject`), `meta.source_id`, `meta.source_attempt` (null for verified rows), and `meta.rejection_reasons` (empty for verified rows). Rejected labels were not blind-judged. A verified row and one rejected row may share a training source ID, but have distinct row IDs and must stay in the same split.

The builder considers only `prog_fail` attempts from planned training specs whose logged issues were exclusively distance checks. It prefers fewer issues, then uses source ID and attempt number for deterministic ordering. It excludes any verified eval ID and 6-gram containment of 0.08 or more with verified train/eval or previously selected candidates. Of 34 eligible source IDs before the text-overlap check, 31 contributed a row.

The 15 supplemental test rows have no verified training sibling; deterministic source-ID hashing selects 8 person, 4 supply, and 3 asset rows. Do not mix their scores into the verified benchmark.

To reproduce, restore `hard_inss3` from the source snapshot `a7b90eafd013e95fa94cb3f7ea303276cdcd8e27` and run `python scripts/build_hard_inss_distance_mix.py --source <restored-folder>`. To fetch the built variant, run `python train/hf_data.py restore hard_inss3_distance_mix`.
