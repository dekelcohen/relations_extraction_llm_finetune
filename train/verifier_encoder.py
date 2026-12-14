"""Train encoder classifier baseline for the verifier (true/false over candidate+document pairs).

  python train/verifier_encoder.py --train train.jsonl --out outputs/verifier-encoder \
      [--base xlm-roberta-base] [--epochs 3] [--lr 2e-5] [--max-length 512] [--batch-size 8]
Resolved rows only (label None skipped). QLoRA SFT: `eval/verifier_eval.py export-sft` then train/sft_unsloth.py
--load_in_4bit (see configs/verifier_sft_qwen3.yaml). Encoder gives no rationale.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from re_synth import verifier_model as vm  # noqa: E402

log = logging.getLogger("verifier_encoder")


def train(args) -> None:
    """Fine-tune AutoModelForSequenceClassification on resolved train rows and save to args.out.
    Args: args namespace (train, out, base, epochs, lr, max_length, batch_size)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    rows = [r for r in vm.read_rows(args.train) if r.get("label") is not None]
    if not rows or len({r["label"] for r in rows}) != 2:
        raise ValueError("Encoder training requires resolved examples of both classes")
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(args.base, num_labels=2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(dev).train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    log.info("training rows=%d device=%s", len(rows), dev)
    for ep in range(args.epochs):
        perm = torch.randperm(len(rows)).tolist()
        for i in range(0, len(rows), args.batch_size):
            b = [rows[j] for j in perm[i:i + args.batch_size]]
            pairs = [vm.encoder_pair(r, args.max_length * 2) for r in b]
            enc = tok([a for a, _ in pairs], [c for _, c in pairs], truncation="only_second",
                      max_length=args.max_length, padding=True, return_tensors="pt").to(dev)
            y = torch.tensor([int(r["label"]) for r in b], device=dev)
            loss = model(**enc, labels=y).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
        log.info("epoch %d last loss %.4f", ep, loss.item())
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", default="outputs/verifier-encoder")
    ap.add_argument("--base", default="xlm-roberta-base")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-length", dest="max_length", type=int, default=512)
    ap.add_argument("--batch-size", dest="batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    train(ap.parse_args(argv))


if __name__ == "__main__":
    main()
