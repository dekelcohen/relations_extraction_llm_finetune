"""Candidate verifier: scores whether an extracted entity/relation candidate is supported by its document.

Input rows (flat JSONL): id, document_id, text, lang, kind ('entity'|'relation'), entity, entity_type, slot, value,
value_type, label (bool, None = unresolved). `reason`/evidence/label are never fed to the model.
Backends are lazy-imported (torch/transformers/bitsandbytes absent => only pure-python parts work).
Scorers are callables `list[dict] -> list[float]` returning a logit-like score (higher = more likely true).
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass
from itertools import groupby

log = logging.getLogger(__name__)

SYSTEM = ("You verify extraction candidates against a document. Start with one word: true if the document "
          "supports the candidate, otherwise false. If explaining, put a brief reason on a new line.")
TRUE_TEXT, FALSE_TEXT = "true", "false"
DEFAULT_QWEN = "Qwen/Qwen3-4B"
SFT_DIR = "data/verification"
REASON_SYSTEM = ("Given a document, a candidate and a verdict, write ONE short sentence (<=30 words) justifying the "
                 "verdict, quoting the supporting or contradicting document span in double quotes. Use only the document.")


def read_rows(path: str) -> list[dict]:
    """Read flat JSONL candidate rows.
    Args: path: local jsonl file. Returns list of dicts; raises ValueError if required keys are missing."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if line.strip():
                r = json.loads(line)
                miss = [k for k in ("id", "text", "kind") if k not in r]
                if miss:
                    raise ValueError(f"row {i} missing {miss}")
                if r.get("label") is not None and type(r["label"]) is not bool:
                    raise ValueError(f"row {i} label must be boolean or null")
                rows.append(r)
    return rows


def candidate_text(row: dict) -> str:
    """Render the candidate only (no label/reason/evidence) as a short string.
    Args: row: candidate row. Returns e.g. "relation | entity=X (PER) | slot=s | value=v (type)"."""
    parts = [str(row["kind"])]
    if row.get("entity"):
        parts.append(f"entity={row['entity']} ({row.get('entity_type') or '?'})")
    if row["kind"] == "relation" or row.get("slot"):
        parts.append(f"slot={row.get('slot')}")
        parts.append(f"value={row.get('value')} ({row.get('value_type') or '?'})")
    return " | ".join(parts)


def context_text(row: dict, max_chars: int | None = None) -> str:
    """Keep candidate mentions and document start when the full source cannot fit.
    Find literal mentions from model-visible inputs only and preserve excerpt order.

    Args:
        row: Candidate with original source text and proposed mentions.
        max_chars: Approximate context character budget; None keeps the full document.
    """
    text = row["text"]
    if max_chars is None or len(text) <= max_chars:
        return text
    header_len = min(256, max_chars // 8)
    centers = []
    for key in ("entity", "value"):
        value = row.get(key)
        if value is not None and str(value).strip():
            hit = re.search(re.escape(str(value)), text, re.IGNORECASE)
            if hit:
                centers.append((hit.start() + hit.end()) // 2)
    if not centers:
        return text[:max_chars]
    separator = "\n[...]\n"
    width = max(1, (max_chars - header_len - len(centers) * len(separator)) // len(centers))
    ranges = [(0, header_len)]
    for midpoint in centers:
        lo = min(max(midpoint - width // 2, 0), len(text) - width)
        ranges.append((lo, lo + width))
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    return separator.join(text[a:b] for a, b in merged)


def build_messages(row: dict, max_chars: int | None = None) -> list[dict]:
    """Prepare a chat prompt with a document and one candidate claim.
    Keep label, gold evidence, and ground-truth reasoning out of model inputs.

    Args:
        row: Source text and model-visible candidate fields.
        max_chars: Optional character budget for candidate-centered excerpts.
    """
    user = (f"Document ({row.get('lang') or 'unknown'}):\n{context_text(row, max_chars)}\n\n"
            f"Candidate: {candidate_text(row)}\nTrue or false?")
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def export_sft(rows: list[dict], path: str, with_reason: bool = False) -> int:
    """Write resolved rows as chat SFT jsonl ({messages:[sys,user,assistant]}) for train/sft_unsloth.py / sft.py.
    Args: rows: candidate rows; path: output jsonl; with_reason: append "\\nReason: <row.reason>" after the class
    word (train targets only; the class word stays the first tokens so scoring is unchanged).
    Returns number written (unresolved label=None skipped)."""
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            if r.get("label") is None:
                continue
            ans = TRUE_TEXT if r["label"] else FALSE_TEXT
            if with_reason and r.get("reason"):
                ans += f"\nReason: {r['reason']}"
            msgs = build_messages(r) + [{"role": "assistant", "content": ans}]
            f.write(json.dumps({"id": r["id"], "messages": msgs}, ensure_ascii=False) + "\n")
            n += 1
    return n


def seq_logprob_diff(logprob_true: float, logprob_false: float) -> float:
    """Score = log P(true seq) - log P(false seq). Args: sequence log-probs of the two answers. Returns float."""
    return logprob_true - logprob_false


class QwenVerifier:
    """4-bit Qwen3 scorer comparing the full token sequences of 'true' vs 'false' as the assistant answer.
    Args (init): model_path HF id/local dir (optionally with LoRA `adapter`); max_length prompt truncation (keeps tail).
    Call with rows -> scores (logP(true)-logP(false)); sequence-level so multi-token answers are handled."""

    def __init__(self, model_path: str = DEFAULT_QWEN, adapter: str | None = None,
                 max_length: int = 8192, enable_thinking: bool = False):
        """Load the Qwen decoder on a quantization-capable device.
        Prepare binary answer token sequences and optionally attach a PEFT adapter.

        Args:
            model_path: Qwen3 base model name or cached checkpoint path.
            adapter: Optional verifier PEFT adapter path.
            max_length: Total tokens available to each model call.
            enable_thinking: Override Qwen's chat template thinking switch.
        """
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        if max_length < 128:
            raise ValueError("Qwen verifier needs at least 128 context tokens")
        self.torch, self.max_length, self.think = torch, max_length, enable_thinking
        self.tok = AutoTokenizer.from_pretrained(model_path)
        dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        self.model = AutoModelForCausalLM.from_pretrained(model_path, quantization_config=q, device_map="auto")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.ans = {t: self.tok(t, add_special_tokens=False).input_ids for t in (TRUE_TEXT, FALSE_TEXT)}
        if not all(self.ans.values()) or self.ans[TRUE_TEXT] == self.ans[FALSE_TEXT]:
            raise ValueError("Tokenizer must distinguish nonempty true and false answers")

    def _prompt_ids(self, row: dict) -> list[int]:
        """Tokenize a candidate prompt and leave room for both class answers.
        Trim from the left if the candidate-centered excerpts still overflow.

        Args:
            row: Candidate and document fields for one decoder call.
        """
        messages = build_messages(row, self.max_length * 2)
        try:
            s = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                             enable_thinking=self.think)
        except TypeError:
            s = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(s, add_special_tokens=False).input_ids
        return ids[-(self.max_length - max(map(len, self.ans.values()))):]

    def explain(self, rows: list[dict], verdicts: list[str], max_new_tokens: int = 64) -> list[str | None]:
        """Optional short source-grounded reason per row, generated AFTER and separately from the decision.
        Args: rows candidate rows; verdicts same-length 'true'|'false'|'maybe'; max_new_tokens cap. Returns reasons."""
        if len(rows) != len(verdicts) or not 1 <= max_new_tokens < self.max_length:
            raise ValueError("Explanation inputs must align and leave room for a prompt")
        torch, out = self.torch, []
        with torch.no_grad():
            for r, v in zip(rows, verdicts):
                if v == "maybe":
                    out.append(None)
                    continue
                try:
                    s = self.tok.apply_chat_template(build_reason_messages(r, v, self.max_length * 2), tokenize=False,
                                                     add_generation_prompt=True, enable_thinking=False)
                except TypeError:
                    s = self.tok.apply_chat_template(build_reason_messages(r, v, self.max_length * 2), tokenize=False,
                                                     add_generation_prompt=True)
                ids = torch.tensor([self.tok(s, add_special_tokens=False).input_ids[-(self.max_length - max_new_tokens):]],
                                   device=self.model.device)
                gen = self.model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
                reply = self.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
                quotes = re.findall(r'"([^"]+)"', reply)
                out.append(reply if quotes and all(q in r["text"] for q in quotes) else None)
        return out

    def __call__(self, rows: list[dict]) -> list[float]:
        """Score true versus false with forward passes under the same prefix.
        Keep logits only at answer positions to limit decoder memory usage.

        Args:
            rows: Candidate dictionaries with their source documents.
        """
        torch = self.torch
        out = []
        with torch.no_grad():
            for r in rows:
                p = self._prompt_ids(r)
                lp = {}
                for name, a in self.ans.items():
                    ids = torch.tensor([p + a], device=self.model.device)
                    logits = self.model(ids, logits_to_keep=len(a) + 1).logits[0, :-1].float().log_softmax(-1)
                    lp[name] = float(sum(logits[i, t] for i, t in enumerate(a)))
                out.append(seq_logprob_diff(lp[TRUE_TEXT], lp[FALSE_TEXT]))
        return out


def encoder_pair(row: dict, max_chars: int | None = None) -> tuple[str, str]:
    """Prepare candidate and source as the encoder's two inputs.
    Keep the candidate separate so tokenizer truncation only affects the source.

    Args:
        row: Model-visible candidate and source fields.
        max_chars: Optional source character budget.
    """
    return candidate_text(row), context_text(row, max_chars)


def build_reason_messages(row: dict, verdict: str, max_chars: int | None = None) -> list[dict]:
    """Chat messages asking for a short document-grounded reason for an already-made verdict.
    Args: row: candidate row (label/reason never used); verdict: scorer verdict; max_chars: context budget."""
    user = (f"Document ({row.get('lang') or 'unknown'}):\n{context_text(row, max_chars)}\n\nCandidate: {candidate_text(row)}\n"
            f"Verdict: {verdict}\nReason:")
    return [{"role": "system", "content": REASON_SYSTEM}, {"role": "user", "content": user}]


class EncoderVerifier:
    """Fine-tuned sequence-classification encoder (e.g. xlm-roberta/mdeberta) scorer.
    Args (init): model_path trained dir or HF id; max_length tokens; batch_size. Call: rows -> logit(true)-logit(false)."""

    def __init__(self, model_path: str, max_length: int = 512, batch_size: int = 16):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.max_length, self.bs = torch, max_length, batch_size
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_path, num_labels=2).eval()
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.dev)

    def __call__(self, rows: list[dict]) -> list[float]:
        """Batched scoring; document truncated ('only_second') so the candidate is always kept."""
        out = []
        with self.torch.no_grad():
            for i in range(0, len(rows), self.bs):
                pairs = [encoder_pair(r, self.max_length * 2) for r in rows[i:i + self.bs]]
                enc = self.tok([a for a, _ in pairs], [b for _, b in pairs], truncation="only_second",
                               max_length=self.max_length, padding=True, return_tensors="pt").to(self.dev)
                lg = self.model(**enc).logits
                out += (lg[:, 1] - lg[:, 0]).tolist()
        return out


@dataclass
class Calibration:
    """Dev-fitted decision band + Platt scaling a*s+b. verdict: s>=high 'true', s<=low 'false', else 'maybe'."""
    low: float | None = None
    high: float | None = None
    a: float = 1.0
    b: float = 0.0
    target_precision: float = 0.0
    target_npv: float = 0.0

    def prob(self, s: float) -> float:
        """Calibrated P(true) = sigmoid(a*s+b). Args: s raw score."""
        z = self.a * s + self.b
        return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))

    def verdict(self, s: float) -> str:
        """Three-way decision. Args: s raw score. Returns 'true' | 'false' | 'maybe' (abstain)."""
        if self.high is not None and s >= self.high:
            return "true"
        return "false" if self.low is not None and s <= self.low else "maybe"

    def accept(self, s: float) -> bool:
        """True iff verdict is 'true' (candidate goes to the accepted list). Args: s raw score."""
        return self.verdict(s) == "true"

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _midpoints(scores: list[float]) -> list[float]:
    """Candidate thresholds: below-min, midpoints of adjacent distinct scores, above-max. Args: scores."""
    u = sorted(set(scores))
    return [u[0] - 1.0] + [(x + y) / 2 for x, y in zip(u, u[1:])] + [u[-1] + 1.0]


def fit_band(scores: list[float], labels: list[bool], target_precision: float = 0.9,
             target_npv: float = 0.9) -> tuple[float | None, float | None]:
    """Fit abstention band on dev. high = lowest threshold whose accepted set has precision >= target_precision;
    low = highest threshold whose rejected set has >= target_npv fraction of false labels (max coverage each).
    Args: aligned dev scores/labels; precision/NPV targets. Returns (low, high); an unattainable side gets
    an unreachable bound (never decides). Always low <= high."""
    if not scores or len(scores) != len(labels) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Calibration requires nonempty, aligned, finite dev scores")
    if not 0.5 < target_precision <= 1 or not 0.5 < target_npv <= 1:
        raise ValueError("Calibration precision and NPV targets must be in (0.5, 1]")
    cands = _midpoints(scores)
    hi = lo = None
    for t in cands:  # ascending: first t meeting precision keeps the most true predictions
        acc = [y for s, y in zip(scores, labels) if s >= t]
        if acc and sum(acc) / len(acc) >= target_precision:
            hi = t
            break
    for t in reversed(cands):  # descending: first t meeting NPV rejects the most
        rej = [y for s, y in zip(scores, labels) if s <= t]
        if rej and (len(rej) - sum(rej)) / len(rej) >= target_npv:
            lo = t
            break
    return min(lo, hi) if lo is not None and hi is not None else lo, hi


def fit_threshold(scores: list[float], labels: list[bool], objective: str = "f1", min_precision: float = 0.0) -> float:
    """Pick the score threshold on dev maximizing `objective` ('f1' or 'recall' subject to min_precision).
    Args: scores/labels aligned resolved dev rows; objective; min_precision floor for 'recall'.
    Returns threshold (midpoint between adjacent sorted scores); 0.0 if no positives/negatives."""
    if not scores or not any(labels) or all(labels):
        return 0.0
    uniq = sorted(set(scores))
    cands = [uniq[0] - 1.0] + [(x + y) / 2 for x, y in zip(uniq, uniq[1:])] + [uniq[-1] + 1.0]
    best, best_t = -1.0, 0.0
    for t in cands:
        m = binary_metrics([s >= t for s in scores], labels)
        val = m["f1"] if objective == "f1" else (m["recall"] if m["precision"] >= min_precision else -1.0)
        if val > best:
            best, best_t = val, t
    return best_t


def fit_platt(scores: list[float], labels: list[bool], iters: int = 500, lr: float = 0.05) -> tuple[float, float]:
    """Fit sigmoid(a*s+b) by gradient descent on dev log-loss (pure python, small data).
    Args: scores/labels dev; iters; lr. Returns (a, b); (1,0) when labels are single-class."""
    if not any(labels) or all(labels):
        return 1.0, 0.0
    a, b, n = 1.0, 0.0, len(scores)
    for _ in range(iters):
        ga = gb = 0.0
        for s, y in zip(scores, labels):
            p = 1 / (1 + math.exp(-max(-30, min(30, a * s + b))))
            ga += (p - y) * s
            gb += p - y
        a -= lr * ga / n
        b -= lr * gb / n
    return a, b


def calibrate(scores: list[float], labels: list[bool], target_precision: float = 0.9, target_npv: float = 0.9,
              platt: bool = True) -> Calibration:
    """Fit Calibration on dev (resolved rows only; never call with test data).
    Args: aligned scores/labels; target_precision for the 'true' side; target_npv for the 'false' side;
    platt: also fit probability scaling. Returns Calibration with low/high band."""
    lo, hi = fit_band(scores, labels, target_precision, target_npv)
    a, b = fit_platt(scores, labels) if platt else (1.0, 0.0)
    return Calibration(low=lo, high=hi, a=a, b=b, target_precision=target_precision, target_npv=target_npv)


def pr_auc(scores: list[float], labels: list[bool]) -> float:
    """Average precision (area under the PR curve, step-wise). Args: scores, labels aligned. Returns 0.0 if no
    positives."""
    pos = sum(labels)
    if not pos:
        return 0.0
    tp = total = ap = 0
    ranked = sorted(zip(scores, labels), key=lambda x: -x[0])
    for _, tied in groupby(ranked, key=lambda x: x[0]):
        group = [y for _, y in tied]
        found = sum(group)
        total += len(group)
        tp += found
        ap += found * tp / total
    return ap / pos


def calibration_error(probs: list[float], labels: list[bool], bins: int = 10) -> dict:
    """Expected calibration error (equal-width bins) and Brier score. Args: probs P(true), labels aligned, bins.
    Returns {'ece','brier'} (0.0 for empty input)."""
    n = len(labels)
    if not n:
        return {"ece": 0.0, "brier": 0.0}
    groups: dict[int, list[tuple[float, bool]]] = {}
    for p, y in zip(probs, labels):
        groups.setdefault(min(int(p * bins), bins - 1), []).append((p, y))
    ece = sum(len(g) / n * abs(sum(p for p, _ in g) / len(g) - sum(y for _, y in g) / len(g)) for g in groups.values())
    return {"ece": ece, "brier": sum((p - y) ** 2 for p, y in zip(probs, labels)) / n}



def binary_metrics(pred: list[bool], labels: list[bool]) -> dict:
    """Precision/recall/F1/accuracy of accept decisions vs gold labels. Args: pred, labels aligned. Returns dict."""
    tp = sum(p and y for p, y in zip(pred, labels))
    fp = sum(p and not y for p, y in zip(pred, labels))
    fn = sum((not p) and y for p, y in zip(pred, labels))
    tn = len(labels) - tp - fp - fn
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"n": len(labels), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "accuracy": (tp + tn) / len(labels) if labels else 0.0}


def evaluate(rows: list[dict], scores: list[float], cal: Calibration) -> dict:
    """Compare no-verifier (accept all frozen candidates) vs verifier on the same candidates.
    Args: rows with labels; scores aligned to rows; cal fitted Calibration.
    Returns {'unresolved', 'no_verifier', 'verifier' (accept = verdict 'true'), 'coverage', 'abstention',
    'decided_accuracy', 'false_npv', 'pr_auc', 'ece', 'brier', 'by_kind': {kind: {...}}}; unresolved excluded."""
    res = [(r, s) for r, s in zip(rows, scores) if r.get("label") is not None]

    def both(sub):
        y = [bool(r["label"]) for r, _ in sub]
        v = [cal.verdict(s) for _, s in sub]
        dec = [(a, b) for a, b in zip(v, y) if a != "maybe"]
        rej = [b for a, b in zip(v, y) if a == "false"]
        return {"no_verifier": binary_metrics([True] * len(y), y),
                "verifier": binary_metrics([a == "true" for a in v], y),
                "coverage": len(dec) / len(y) if y else 0.0, "abstention": 1 - len(dec) / len(y) if y else 0.0,
                "decided_accuracy": sum((a == "true") == b for a, b in dec) / len(dec) if dec else 0.0,
                "false_npv": (len(rej) - sum(rej)) / len(rej) if rej else 0.0,
                "pr_auc": pr_auc([s for _, s in sub], y),
                **calibration_error([cal.prob(s) for _, s in sub], y)}

    out = {"unresolved": len(rows) - len(res), **both(res)}
    for key in ("kind", "lang", "extractor"):
        groups = {}
        for row, score in res:
            groups.setdefault(row.get(key) or "unknown", []).append((row, score))
        out["by_" + key] = {k: both(group) for k, group in sorted(groups.items())}
    out["by_distance"] = {
        key: both([x for x in res if group(x[0].get("distance_chars"))])
        for key, group in (("near", lambda d: d is not None and d < 150),
                           ("far", lambda d: d is not None and d >= 150),
                           ("unknown", lambda d: d is None))
    }
    return out


def annotate_rows(rows: list[dict], scores: list[float], cal: Calibration, reasons: list[str | None] | None = None
                  ) -> list[dict]:
    """Return EVERY candidate with verifier_score/prob/verdict and verifier_reason (None when no rationale).
    Args: rows, scores aligned; cal; reasons optional aligned list (Qwen explain output; None for encoder)."""
    if len(scores) != len(rows) or not all(math.isfinite(s) for s in scores):
        raise ValueError("Expected one finite score per candidate")
    if reasons is None:
        reasons = [None] * len(rows)
    elif len(reasons) != len(rows):
        raise ValueError("Expected one rationale or null per candidate")
    return [{**r, "verifier_score": s, "verifier_prob": cal.prob(s), "verifier_verdict": cal.verdict(s),
             "verifier_reason": rs} for r, s, rs in zip(rows, scores, reasons)]


def filter_rows(annotated: list[dict]) -> list[dict]:
    """Accepted list: annotated candidates whose verdict is 'true' (maybe/false excluded). Args: annotate_rows
    output."""
    return [r for r in annotated if r["verifier_verdict"] == "true"]
