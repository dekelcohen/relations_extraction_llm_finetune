# hard_inss3: data lives on Hugging Face

**HF dataset:** [`Shani123/re-inss-hard`](https://huggingface.co/datasets/Shani123/re-inss-hard) (private). Config `hard_inss3` = this folder (`hard_inss3/`). Same repo also has `hard_inss2` (= `data/hard_inss`), `raw_v2` / `raw_v3` (INSS articles, = `data/raw/inss`).
Dataset card source: `HF_CARD.md` (uploaded as the repo README).

- Build: `python scripts/build_hard_inss3.py plan | run --limit N --workers 3 --confirm-live | status | preview | export`.
  Set `RE_ENV_FILE=.env`; it holds `AWS_PROFILE`, `AWS_REGION` and `AWS_BEDROCK_GUARDRAIL_ID`.
- Push / pin: `python train/hf_data.py push hard_inss3 raw/inss hard_inss`. Files and repo mapping live in `hf_datasets.json`.
- Pull: `python train/hf_data.py pull hard_inss3`. Training/eval code reads the files through `train.hf_data.resolve_path`.
- Local-only (git-ignored) generation state: `plan.jsonl`, `attempts.jsonl`, `ledger.jsonl`, `samples.jsonl`, `preds_judge.jsonl`.
- New raw articles: `python scripts/scrape_inss.py --browser --max 30 --pages 8 --skip data/raw/inss/articles_hf.jsonl`. It uses a headed Edge because of the corporate browser isolation.
