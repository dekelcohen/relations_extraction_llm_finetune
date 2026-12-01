"""Unattended driver for INSS-hard-3: generate all pending docs in batches, survive network / LLM / auth failures,
push to HF after every productive batch, and finish with commit + push of the pinned revision (+ optional prune).

  python scripts/run_hard_inss3_unattended.py                 # full run (live LLM calls, HF push, git push)
  python scripts/run_hard_inss3_unattended.py --no-git --no-prune --max-hours 2
  python scripts/run_hard_inss3_unattended.py --group hard_inss4   # next batch (plan it first; add the group to hf_datasets.json)

Robustness:
- each batch is a separate `build_hard_inss3.py run` subprocess with a hard timeout (a hung SSO re-login / socket is
  killed); all state is in attempts.jsonl, so a killed batch loses at most its in-flight calls.
- Bedrock (primary) first. After --bad-batches consecutive batches with provider errors and no accepted doc, the
  primary is paused for --fallback-batches batches using --fallback (then Bedrock is tried again).
- exponential backoff on unproductive batches; HF push / git push retried with backoff.
- Windows sleep is blocked while running. Log: data/hard_inss3/unattended.log
"""
from __future__ import annotations

import argparse
import ctypes
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import build_hard_inss3 as B3  # noqa: E402

OUT = ROOT / "data" / "hard_inss3"  # overridden by --group
LOG = OUT / "unattended.log"
ERR = ("provider_error", "judge_error")


def log(*a):
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] " + " ".join(str(x) for x in a)
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def sh(cmd: list[str], timeout: float, env=None) -> int:
    log("$", " ".join(cmd[1:]) if cmd[0] == sys.executable else " ".join(cmd))
    try:
        with LOG.open("a", encoding="utf-8") as f:
            return subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, timeout=timeout,
                                  env=env or os.environ.copy()).returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT after", timeout, "s")
        return -9
    except Exception as e:  # noqa: BLE001
        log("EXC", repr(e)[:300])
        return -1


def retry(fn, what: str, tries: int = 6, base: float = 60) -> bool:
    for k in range(tries):
        if fn() == 0:
            return True
        wait = min(base * 2 ** k, 1800)
        log(f"{what} failed (try {k + 1}/{tries}); sleeping {wait:.0f}s")
        time.sleep(wait)
    log(f"{what} GAVE UP")
    return False


def state(a):
    rows = B3.read(OUT / "attempts.jsonl")
    acc = B3.accepted(rows)
    pend = []
    for s in B3.read(OUT / "plan.jsonl"):
        if s["id"] in acc:
            continue
        mine = [r for r in rows if r["id"] == s["id"]]
        real = [r for r in mine if r["status"] not in ERR and not r.get("rejudge")]
        errs = len(mine) - len(real)
        if len(real) < a.max_attempts and errs < a.max_errors:
            pend.append((errs, s["id"]))
    return acc, [i for _, i in sorted(pend)], sum(r["status"] == "provider_error" for r in rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", default="hard_inss3", help="data/<group> batch folder = hf_datasets.json group")
    ap.add_argument("--primary", default=B3.DEFAULT_MODEL)
    ap.add_argument("--fallback", default="copilot-gpt-6.2-sol")
    ap.add_argument("--py", default=sys.executable, help="python for generation")
    ap.add_argument("--hf-py", default=r"C:\Users\dekelco\.conda\envs\py310\python.exe", help="python with huggingface_hub")
    ap.add_argument("--batch", type=int, default=15)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch-timeout", type=float, default=50 * 60)
    ap.add_argument("--max-attempts", type=int, default=3, dest="max_attempts")
    ap.add_argument("--max-errors", type=int, default=10, dest="max_errors")
    ap.add_argument("--max-gen-calls", type=int, default=350)
    ap.add_argument("--max-judge-calls", type=int, default=320)
    ap.add_argument("--bad-batches", type=int, default=3)
    ap.add_argument("--fallback-batches", type=int, default=2)
    ap.add_argument("--max-hours", type=float, default=20)
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--no-prune", action="store_true")
    a = ap.parse_args()
    global OUT, LOG
    OUT, LOG = ROOT / "data" / a.group, ROOT / "data" / a.group / "unattended.log"
    OUT.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no sleep while running
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    extra = [str(ROOT), r"D:\NLP\llm_providers", r"D:\NLP\eng_utils", r"D:\NLP\nlp-utils", os.environ.get("PYTHONPATH", "")]
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONPATH": os.pathsep.join(x for x in extra if x)}
    env.setdefault("RE_ENV_FILE", str(ROOT / ".env"))
    b3 = [a.py, "-u", str(ROOT / "scripts" / "build_hard_inss3.py"), "--out", str(OUT)]
    t0, bad, fb_left, pushed_n = time.time(), 0, 0, -1
    log("=== start", vars(a))

    def push():
        if sh(b3 + ["export"], 600, env) != 0:
            return 1
        return sh([a.hf_py, str(ROOT / "train" / "hf_data.py"), "push", a.group], 1800, env)

    while time.time() - t0 < a.max_hours * 3600:
        acc, pend, perr0 = state(a)
        log(f"accepted {len(acc)}, pending {len(pend)}, ledger {B3.ledger(OUT)}")
        if not pend:
            break
        if B3.ledger(OUT)["gen_calls"] >= a.max_gen_calls:
            log("gen-call budget reached")
            break
        model = a.fallback if fb_left > 0 else a.primary
        rc = sh(b3 + ["run", "--confirm-live", "--workers", str(a.workers), "--model", model,
                      "--max-attempts", str(a.max_attempts), "--max-errors", str(a.max_errors),
                      "--max-gen-calls", str(a.max_gen_calls), "--max-judge-calls", str(a.max_judge_calls),
                      "--ids", *pend[:a.batch]], a.batch_timeout, env)
        acc2, _, perr1 = state(a)
        new_ok, new_err = len(acc2) - len(acc), perr1 - perr0
        log(f"batch rc={rc} model={model} new_ok={new_ok} provider_errors={new_err}")
        if fb_left > 0:
            fb_left -= 1
        if new_ok == 0 and (new_err > 0 or rc != 0):
            bad += 1
            if model == a.primary and bad >= a.bad_batches and a.fallback:
                log(f"primary failing {bad} batches -> fallback {a.fallback} for {a.fallback_batches} batches")
                fb_left, bad = a.fallback_batches, 0
            wait = min(120 * 2 ** max(bad - 1, 0), 1800)
            log(f"unproductive batch; sleeping {wait}s")
            time.sleep(wait)
        else:
            bad = 0
        if new_ok and len(acc2) != pushed_n:
            if retry(push, "export+push"):
                pushed_n = len(acc2)
    acc, pend, _ = state(a)
    log(f"=== generation done: accepted {len(acc)}, still pending {len(pend)}, ledger {B3.ledger(OUT)}")
    if not retry(push, "final export+push"):
        log("FINAL PUSH FAILED - local data kept, nothing pruned")
        return 1
    if not a.no_git:
        files = ["hf_datasets.json", f"data/{a.group}/README.md", "data/hard_inss3/HF_CARD.md"]
        sh(["git", "add", *files], 120)
        sh(["git", "commit", "-m", f"{a.group}: {len(acc)} docs on HF (pin + QA report)\n\n"
            "Co-authored-by: Copilot <223556219+Copilot@users.noreply.github.com>"], 120)
        retry(lambda: sh(["git", "pull", "--rebase", "--autostash"], 600) or sh(["git", "push"], 600), "git push")
    if not a.no_prune:  # HF = single source: drop local copies identical to the pinned HF files
        sh([a.hf_py, str(ROOT / "train" / "hf_data.py"), "prune", *{a.group, "hard_inss3", "hard_inss", "raw/inss"}], 1800, env)
    log("=== done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
