"""Polite INSS (Hebrew) scraper: list pages -> article pages -> data/raw/inss/articles.jsonl (git-ignored, copyrighted).
Appends only new articles (URL / text-hash dedup against --out and --skip files).

  python scripts/scrape_inss.py --max 30
  python scripts/scrape_inss.py --max 30 --pages 15 --skip data/raw/inss/articles_hf.jsonl
  python scripts/scrape_inss.py --browser --max 30 --pages 8 --skip data/raw/inss/articles_hf.jsonl   # behind browser isolation
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36"
BASE = "https://www.inss.org.il/he/publication/"
OUT = Path("data/raw/inss/articles.jsonl")


def get(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=40)
    r.raise_for_status()
    return r.text


def list_urls(pages: int) -> list[str]:
    """The list page paginates via JS, so combine the feed (paged) and the per-type list pages."""
    urls: list[str] = []
    srcs = [f"{BASE}feed/?paged={p}" for p in range(1, pages + 1)] + [BASE] + \
           [f"{BASE}?ptype={t}" for t in (1175, 217, 219, 384, 755, 1184)]
    for src in srcs:
        html = get(src)
        for slug in re.findall(r"inss\.org\.il/he/publication/([^\"/?<\s]+)/", html):
            u = f"https://www.inss.org.il/he/publication/{slug}/"
            if slug not in ("feed", "page") and u not in urls:
                urls.append(u)
        time.sleep(1.5)
    return urls


def parse(html: str) -> dict:
    s = BeautifulSoup(html, "html.parser")
    paras = [p.get_text(" ", strip=True) for p in s.select("div.content_publication_post")]
    paras = [p for p in paras if len(p) > 40]
    return {"title": (s.title.string or "").split(" - המכון")[0].strip(), "text": "\n\n".join(paras)}


def browser_articles(pages: int) -> list[tuple[str, dict]]:
    """Corporate browser isolation blocks requests: read the RSS feed (full content:encoded) via headed Edge."""
    tmp = Path(tempfile.gettempdir()) / "inss_feed_raw.jsonl"
    env = {**os.environ, "NODE_PATH": str(Path(subprocess.run("npm root -g", shell=True, capture_output=True,
                                                                text=True).stdout.strip()) / "@playwright/cli/node_modules")}
    subprocess.run(["node", str(Path(__file__).with_name("inss_feed_browser.js")), str(tmp), "1", str(pages)],
                   env=env, check=True)
    res = []
    for it in _read(tmp):
        s = BeautifulSoup(it["html"], "html.parser")
        paras = [e.get_text(" ", strip=True) for e in s.find_all(["p", "li", "h2", "h3"])]
        res.append((it["url"], {"title": it["title"], "date": it.get("date", ""),
                                "text": "\n\n".join(p for p in paras if len(p) > 40)}))
    tmp.unlink(missing_ok=True)
    return res


def _read(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max", type=int, default=30, help="max NEW articles to add")
    ap.add_argument("--pages", type=int, default=5)
    ap.add_argument("--out", default=str(OUT), help="appended to; URLs already there are skipped")
    ap.add_argument("--skip", nargs="*", default=[], help="other articles.jsonl files whose URLs/texts to skip")
    ap.add_argument("--browser", action="store_true", help="fetch the feed via headed Edge (needed behind browser isolation)")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    seen = [r for p in [out, *map(Path, a.skip)] for r in _read(p)]
    seen_urls = {r["url"].rstrip("/") for r in seen}
    seen_text = {hashlib.sha1(r["text"].encode()).hexdigest() for r in seen}
    print(f"skipping {len(seen_urls)} known urls")
    got = 0
    with out.open("a", encoding="utf-8") as f:
        cands = browser_articles(a.pages) if a.browser else [(u, None) for u in list_urls(a.pages)]
        for u, art in cands:
            if got >= a.max:
                break
            if u.rstrip("/") in seen_urls:
                continue
            if art is None:
                try:
                    art = parse(get(u))
                except Exception as e:
                    print("skip", u, e)
                    continue
                time.sleep(1.5)
            h = hashlib.sha1(art["text"].encode()).hexdigest()
            if len(art["text"]) < 3000 or h in seen_text:
                continue
            seen_urls.add(u.rstrip("/"))
            seen_text.add(h)
            f.write(json.dumps({"url": u, **art}, ensure_ascii=False) + "\n")
            got += 1
            print(got, u, len(art["text"]))
    print("new", got)


if __name__ == "__main__":
    main()
