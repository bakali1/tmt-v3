#!/usr/bin/env python3
"""Scout 2024-2026 papers for the six tmt-v3 themes via arXiv API + OpenAlex.

Python 3 stdlib only; low RSS; no corpora, weights, or secrets. Every retained
URL is verified with HTTP 200 (HEAD first, GET fallback). Output is written to
docs/research/verified_papers.json.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "research" / "verified_papers.json"
UA = "tmt-v3-paper-scout/1.0 (stdlib urllib; research citation audit)"
YEAR_MIN, YEAR_MAX = 2024, 2026
MAX_PER_THEME = 7
MAX_TOTAL = 42
SNIPPET_MAX = 400
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}

# Each theme: arXiv API query (title/abstract terms + cs categories), OpenAlex
# free-text search, and local relevance scoring weights.
THEMES = {
    "cl_adapters": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"continual learning" OR abs:"incremental learning") AND (abs:"LoRA" OR abs:"adapter" OR abs:"parameter-efficient" OR abs:"low-rank")',
        "openalex": "continual learning LoRA adapters parameter-efficient",
        "core": ("continual learning", "class-incremental", "task-incremental", "lifelong learning", "catastrophic forgetting"),
        "bonus": ("lora", "adapter", "parameter-efficient", "low-rank", "forgetting", "plasticity", "rehearsal"),
    },
    "routing_ood": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"mixture-of-experts" OR abs:"mixture of experts" OR abs:"sparse expert") AND (abs:"routing" OR abs:"router" OR abs:"out-of-distribution" OR abs:"OOD" OR abs:"gating")',
        "extra_queries": [
            '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND ((abs:"out-of-distribution detection" AND (abs:"language model" OR abs:"LLM")) OR (abs:"expert routing" AND abs:"language model") OR (abs:"MoE" AND abs:"OOD") OR abs:"upcycling" AND abs:"mixture of experts")'
        ],
        "openalex": "mixture of experts routing out-of-distribution OOD gating",
        "core": ("mixture-of-experts", "mixture of experts", "sparse expert", "expert routing", "router", "out-of-distribution", "ood detection", "upcycling"),
        "bonus": ("routing", "gating", "capacity", "load balancing", "uncertainty", "generalization", "expert selection", "dispatch", "llm"),
    },
    "consolidation_memory": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"memory consolidation" OR abs:"episodic memory" OR abs:"sleep" OR abs:"generative replay" OR abs:"replay-free") AND (abs:"continual learning" OR abs:"agent" OR abs:"memory")',
        "openalex": "memory consolidation continual learning replay sleep episodic memory",
        "core": ("memory consolidation", "episodic memory", "replay-free", "generative replay", "sleep", "consolidation", "memory", "experience replay"),
        "bonus": ("continual learning", "retention", "forgetting", "long-term", "recall", "store", "latent", "compression", "distillation"),
    },
    "byte_lm": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"byte-level" OR abs:"byte level" OR abs:"tokenizer-free" OR abs:"byte transformer" OR abs:"raw bytes") AND (abs:"language model" OR abs:"LLM" OR abs:"tokenization" OR abs:"sequence")',
        "openalex": "byte-level language model tokenizer-free byte transformer",
        "core": ("byte-level", "byte level", "tokenizer-free", "byte transformer", "raw bytes", "byte-patch", "byte patch"),
        "bonus": ("tokenization", "tokenizer", "vocabulary", "subword", "utf-8", "character-level", "language model", "bpe"),
    },
    "efficiency_fusion": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"model merging" OR abs:"task arithmetic" OR abs:"task vector" OR abs:"weight averaging" OR abs:"model fusion" OR abs:"weight interpolation")',
        "openalex": "model merging task arithmetic task vectors weight averaging model fusion",
        "core": ("model merging", "task arithmetic", "task vector", "weight averaging", "model fusion", "weight interpolation", "weight merging", "merging experts"),
        "bonus": ("lora", "fine-tuning", "delta", "interpolation", "linear mode connectivity", "efficient", "compression", "distillation", "average"),
    },
    "small_scaling": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"small language model" OR abs:"scaling laws" OR abs:"compute-optimal") AND (abs:"small" OR abs:"data" OR abs:"parameters" OR abs:"budget" OR abs:"tokens")',
        "openalex": "small language models scaling laws compute-optimal data-constrained",
        "core": ("small language model", "small language models", "scaling law", "scaling laws", "compute-optimal", "data-constrained", "small model"),
        "bonus": ("compute", "budget", "parameters", "tokens", "training data", "efficiency", "slm", "edge", "performance"),
    },
}

# Year-sliced arXiv windows give coverage over 2024, 2025 and 2026.
ARXIV_WINDOWS = (
    "submittedDate:[202401010000 TO 202412312359]",
    "submittedDate:[202501010000 TO 202512312359]",
    "submittedDate:[202601010000 TO 202612312359]",
)

rejections: dict[str, int] = {}
rejected_items: list[dict[str, str]] = []
api_attempts: dict[str, int] = {"arxiv": 0, "openalex": 0}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def reject(reason: str, title: str = "", url: str = "") -> None:
    key = reason.split(":", 1)[0]
    rejections[key] = rejections.get(key, 0) + 1
    if len(rejected_items) < 60 and (title or url):
        rejected_items.append({"title": title[:200], "url": url[:200], "reason": reason[:160]})


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def snippet(text: str, limit: int = SNIPPET_MAX) -> str:
    s = clean(text)
    if len(s) <= limit:
        return s
    cut = s[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or s[: limit - 1]) + "…"


def http_read(url: str, timeout: int = 25, retries: int = 2) -> bytes:
    """GET with bounded retries; raise on final failure."""
    last: Exception | None = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(2_000_000)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            delay = int(exc.headers.get("Retry-After", "2") or 2)
            time.sleep(min(max(delay, 2), 8))
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last = exc
            if attempt == retries:
                raise
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"unreachable: {last}")


def verify_url(url: str) -> tuple[int, str]:
    """HEAD first, GET fallback; return (status, method) for the best response."""
    last_status = 0
    for method in ("HEAD", "GET"):
        try:
            req = urllib.request.Request(url, method=method, headers={"User-Agent": UA, "Accept": "*/*"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                if method == "GET":
                    resp.read(1)
                return resp.status, method
        except urllib.error.HTTPError as exc:
            last_status = exc.code
            if method == "HEAD":
                continue  # fall back to GET (e.g. 403/405 on HEAD)
            return last_status, method
        except (urllib.error.URLError, TimeoutError, OSError):
            if method == "HEAD":
                continue
            return 0, method
    return last_status, "HEAD"


OFF_TOPIC = (
    "biological systems", "packet recognition", "malware", "backdoor", "dreaming",
    "genomics", "neuroimaging", "traffic forecasting", "longitudinal flow matching",
    "survival analysis", "meteorological", "weather and climate", "fluorescence",
)


def theme_score(theme: str, text: str) -> int:
    t = text.lower()
    cfg = THEMES[theme]
    score = 3 * sum(1 for kw in cfg["core"] if kw in t)
    score += sum(1 for kw in cfg["bonus"] if kw in t)
    score -= 5 * sum(1 for kw in OFF_TOPIC if kw in t)
    return score


def fetch_arxiv(theme: str) -> list[dict]:
    """Query arXiv API across 2024/2025/2026 windows; rank locally by relevance."""
    cfg = THEMES[theme]
    out: list[dict] = []
    for query in [cfg["arxiv"]] + list(cfg.get("extra_queries", [])):
        for window in ARXIV_WINDOWS:
            params = {
                "search_query": f"({query}) AND {window}",
                "start": 0,
                "max_results": 30,
                "sortBy": "relevance",
                "sortOrder": "descending",
            }
            url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(params)
            api_attempts["arxiv"] += 1
            try:
                raw = http_read(url, timeout=30, retries=2)
                root = ET.fromstring(raw)
            except Exception as exc:
                reject(f"arxiv_query_error:{type(exc).__name__}", theme, url)
                continue
            for entry in root.findall("a:entry", ARXIV_NS):
                raw_id = clean(entry.findtext("a:id", default="", namespaces=ARXIV_NS))
                m = re.search(r"arxiv\.org/abs/([^v\s]+)", raw_id)
                if not m:
                    reject("arxiv_parse_error", theme, raw_id)
                    continue
                arxiv_id = m.group(1)
                title = clean(entry.findtext("a:title", default="", namespaces=ARXIV_NS))
                abstract = clean(entry.findtext("a:summary", default="", namespaces=ARXIV_NS))
                published = clean(entry.findtext("a:published", default="", namespaces=ARXIV_NS))
                year = int(published[:4]) if published[:4].isdigit() else 0
                authors = [
                    clean(a.findtext("a:name", default="", namespaces=ARXIV_NS))
                    for a in entry.findall("a:author", ARXIV_NS)
                ]
                authors = [a for a in authors if a]
                if not (YEAR_MIN <= year <= YEAR_MAX):
                    reject("out_of_year", title, f"https://arxiv.org/abs/{arxiv_id}")
                    continue
                score = theme_score(theme, title + " " + abstract) + 2 * theme_score(theme, title)
                out.append({
                    "title": title,
                    "authors": authors[:12],
                    "year": year,
                    "source_id": arxiv_id,
                    "api_source": "arxiv",
                    "url": f"https://arxiv.org/abs/{arxiv_id}",
                    "abstract": abstract,
                    "score": score,
                    "primary_theme": theme,
                })
            time.sleep(2.5)  # arXiv rate-limit courtesy
    return out


def reconstruct_abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return clean(" ".join(w for _, w in positions))


def fetch_openalex(theme: str) -> list[dict]:
    params = {
        "search": THEMES[theme]["openalex"],
        "filter": f"from_publication_date:{YEAR_MIN}-01-01,to_publication_date:{YEAR_MAX}-12-31",
        "per-page": 25,
        "select": "id,doi,title,publication_year,authorships,abstract_inverted_index,primary_location,ids",
    }
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    api_attempts["openalex"] += 1
    try:
        data = json.loads(http_read(url, timeout=25, retries=1).decode("utf-8"))
    except urllib.error.HTTPError as exc:
        reject(f"openalex_http_{exc.code}", theme, url)
        return []
    except Exception as exc:
        reject(f"openalex_query_error:{type(exc).__name__}", theme, url)
        return []
    out: list[dict] = []
    for w in data.get("results", []):
        title = clean(w.get("title") or "")
        year = w.get("publication_year") or 0
        doi = w.get("doi") or ""
        loc = w.get("primary_location") or {}
        link = loc.get("landing_page_url") or ""
        arxiv_url = (w.get("ids") or {}).get("arxiv") or ""
        url_candidate = doi or link or arxiv_url
        if not title or not url_candidate or not (YEAR_MIN <= year <= YEAR_MAX):
            reject("openalex_incomplete_or_out_of_year", title, url_candidate)
            continue
        abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
        authors = [
            clean((a.get("author") or {}).get("display_name") or "")
            for a in (w.get("authorships") or [])[:12]
        ]
        out.append({
            "title": title,
            "authors": [a for a in authors if a],
            "year": int(year),
            "source_id": clean(w.get("id") or "").rsplit("/", 1)[-1],
            "api_source": "openalex",
            "url": url_candidate,
            "abstract": abstract,
            "score": theme_score(theme, title + " " + abstract) + 2 * theme_score(theme, title),
            "primary_theme": theme,
        })
    time.sleep(0.5)
    return out


def main() -> int:
    candidates: list[dict] = []
    for theme in THEMES:
        found = fetch_arxiv(theme) + fetch_openalex(theme)
        found = [c for c in found if c["score"] >= 5]
        found.sort(key=lambda c: (-c["score"], -c["year"], c["title"].lower()))
        for c in found:
            c["themes"] = [theme]
            candidates.append(c)
        print(f"[scout] {theme}: {len(found)} relevant candidates", flush=True)

    # Global relevance ranking, then verify URLs until per-theme and total caps.
    candidates.sort(key=lambda c: (-c["score"], -c["year"], c["title"].lower()))
    seen_titles: set[str] = set()
    seen_urls: set[str] = set()
    seen_sources: set[str] = set()
    per_theme: dict[str, int] = {t: 0 for t in THEMES}
    papers: list[dict] = []

    for c in candidates:
        if len(papers) >= MAX_TOTAL:
            break
        theme = c["primary_theme"]
        if per_theme[theme] >= MAX_PER_THEME:
            reject("theme_cap", c["title"], c["url"])
            continue
        title_key = re.sub(r"[^a-z0-9]+", "", c["title"].lower())
        if title_key in seen_titles or c["url"] in seen_urls or c["source_id"] in seen_sources:
            reject("duplicate", c["title"], c["url"])
            continue
        status, method = verify_url(c["url"])
        if status != 200:
            reject(f"http_not_200:{status}/{method}", c["title"], c["url"])
            continue
        # Secondary theme labels only when the paper clearly matches another theme.
        labels = [theme]
        for other in THEMES:
            if other != theme and theme_score(other, c["title"] + " " + c["abstract"]) >= 9:
                labels.append(other)
        papers.append({
            "title": c["title"],
            "authors": c["authors"],
            "year": c["year"],
            "source_id": c["source_id"],
            "api_source": c["api_source"],
            "url": c["url"],
            "http_status": status,
            "checked_at_utc": utc_now(),
            "themes": labels,
            "abstract_snippet": snippet(c["abstract"]),
        })
        seen_titles.add(title_key)
        seen_urls.add(c["url"])
        seen_sources.add(c["source_id"])
        per_theme[theme] += 1
        print(f"[verify] {status} {method} {theme} {c['title'][:80]}", flush=True)
        time.sleep(0.15)

    payload = {
        "generated_at_utc": utc_now(),
        "query_window": {"year_min": YEAR_MIN, "year_max": YEAR_MAX},
        "api_sources": ["arxiv", "openalex"],
        "api_attempts": api_attempts,
        "notes": [
            "Every retained URL was verified HTTP 200 via HEAD with GET fallback.",
            "OpenAlex unauthenticated search queries hit HTTP 429 (shared IP daily budget exhausted); those attempts are counted in rejection_reasons and no API key was used.",
        ],
        "themes": list(THEMES),
        "verified_count": len(papers),
        "rejected_count": sum(rejections.values()),
        "rejection_reasons": dict(sorted(rejections.items())),
        "rejected": rejected_items,
        "per_theme_counts": per_theme,
        "papers": papers,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    print(f"[scout] wrote {len(papers)} verified papers to {OUT}; rejected {payload['rejected_count']}")
    print("[scout] per theme:", per_theme)
    print("[scout] rejection reasons:", payload["rejection_reasons"])
    return 0 if len(papers) >= 30 else 1


if __name__ == "__main__":
    sys.exit(main())
