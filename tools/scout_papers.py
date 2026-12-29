#!/usr/bin/env python3
"""Scout 2024-2026 papers for the six tmt-v3 themes via arXiv, OpenAlex,
Semantic Scholar, and ACL Anthology.

Python 3 stdlib only; low RSS; no corpora, weights, or secrets. Every retained
URL is verified with HTTP 200 (HEAD first, GET fallback). Output is written to
docs/research/verified_papers.json and docs/research/verified_papers.ndjson.

The JSON container holds schema_version, generated_utc, stats, api_attempts,
rejection_reasons, rejected_items and papers; each paper record carries the
strict citation gate fields (title, authors, year, source_id, api_source,
url, http_status=200, checked_at_utc, themes, abstract_snippet <=400 chars).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = ROOT / "docs" / "research" / "verified_papers.json"
OUT_NDJSON = ROOT / "docs" / "research" / "verified_papers.ndjson"
UA = "tmt-v3-paper-scout/1.0 (stdlib urllib; research citation audit)"
YEAR_MIN, YEAR_MAX = 2024, 2026
MAX_PER_THEME = 13
MAX_TOTAL = 75
TARGET_MIN, TARGET_MAX = 55, 75
SNIPPET_MAX = 400
ARXIV_NS = {"a": "http://www.w3.org/2005/Atom", "o": "http://a9.com/-/spec/opensearch/1.1/"}
ARXIV_WINDOWS = (
    "submittedDate:[202401010000 TO 202412312359]",
    "submittedDate:[202501010000 TO 202512312359]",
    "submittedDate:[202601010000 TO 202612312359]",
)
S2_MIN_INTERVAL = 1.5  # seconds between Semantic Scholar requests

REQUIRED_PAPER_FIELDS = (
    "title", "authors", "year", "source_id", "api_source", "url",
    "http_status", "checked_at_utc", "themes", "abstract_snippet",
)

# Each theme: arXiv query, extra arXiv queries (new sub-topics), OpenAlex search,
# extra OpenAlex searches, core/bonus keyword lists for local relevance scoring.
THEMES = {
    "cl_adapters": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"continual learning" OR abs:"incremental learning") AND (abs:"LoRA" OR abs:"adapter" OR abs:"parameter-efficient" OR abs:"low-rank")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"stationary-size" OR abs:"subspace")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"parameter-efficient" OR abs:"low-rank")',
        ],
        "openalex": "continual learning LoRA adapters parameter-efficient",
        "openalex_extra": ["stationary-size subspace adapters continual learning"],
        "core": ("continual learning", "class-incremental", "task-incremental", "lifelong learning", "catastrophic forgetting"),
        "bonus": ("lora", "adapter", "parameter-efficient", "low-rank", "forgetting", "plasticity", "rehearsal"),
    },
    "routing_ood": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"mixture-of-experts" OR abs:"mixture of experts" OR abs:"sparse expert") AND (abs:"routing" OR abs:"router" OR abs:"out-of-distribution" OR abs:"OOD" OR abs:"gating")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"router collapse" OR abs:"router imbalance" OR abs:"short-prefix" OR abs:"prefix routing")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"out-of-distribution")',
        ],
        "openalex": "mixture of experts routing out-of-distribution OOD gating",
        "openalex_extra": ["router collapse imbalance short-prefix OOD"],
        "core": ("mixture-of-experts", "mixture of experts", "sparse expert", "expert routing", "router", "out-of-distribution", "ood detection", "upcycling"),
        "bonus": ("routing", "gating", "capacity", "load balancing", "uncertainty", "generalization", "expert selection", "dispatch", "llm"),
    },
    "consolidation_memory": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"memory consolidation" OR abs:"episodic memory" OR abs:"sleep" OR abs:"generative replay" OR abs:"replay-free") AND (abs:"continual learning" OR abs:"agent" OR abs:"memory")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"sleep" OR abs:"wake")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"generative replay" OR abs:"episodic replay")',
        ],
        "openalex": "memory consolidation continual learning replay sleep episodic memory",
        "openalex_extra": ["sleep wake cycles generative replay episodic replay"],
        "core": ("memory consolidation", "episodic memory", "replay-free", "generative replay", "sleep", "consolidation", "memory", "experience replay"),
        "bonus": ("continual learning", "retention", "forgetting", "long-term", "recall", "store", "latent", "compression", "distillation"),
    },
    "byte_lm": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"byte-level" OR abs:"byte level" OR abs:"tokenizer-free" OR abs:"byte transformer" OR abs:"raw bytes") AND (abs:"language model" OR abs:"LLM" OR abs:"tokenization" OR abs:"sequence")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"rare byte" OR abs:"byte drift" OR abs:"punctuation")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"tokenizer-free")',
        ],
        "openalex": "byte-level language model tokenizer-free byte transformer",
        "openalex_extra": ["rare byte byte drift punctuation tokenizer-free"],
        "core": ("byte-level", "byte level", "tokenizer-free", "byte transformer", "raw bytes", "byte-patch", "byte patch"),
        "bonus": ("tokenization", "tokenizer", "vocabulary", "subword", "utf-8", "character-level", "language model", "bpe"),
    },
    "efficiency_fusion": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"model merging" OR abs:"task arithmetic" OR abs:"task vector" OR abs:"weight averaging" OR abs:"model fusion" OR abs:"weight interpolation")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"multi-adapter" OR abs:"multi-LoRA" OR abs:"kernel fusion")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"task arithmetic" OR abs:"trust region")',
        ],
        "openalex": "model merging task arithmetic task vectors weight averaging model fusion",
        "openalex_extra": ["multi-adapter multi-LoRA kernel fusion task arithmetic trust region"],
        "core": ("model merging", "task arithmetic", "task vector", "weight averaging", "model fusion", "weight interpolation", "lora", "merging experts"),
        "bonus": ("lora", "fine-tuning", "delta", "interpolation", "linear mode connectivity", "efficient", "compression", "distillation", "average"),
    },
    "small_scaling": {
        "arxiv": '(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND (abs:"small language model" OR abs:"scaling laws" OR abs:"compute-optimal") AND (abs:"small" OR abs:"data" OR abs:"parameters" OR abs:"budget" OR abs:"tokens")',
        "arxiv_extra": [
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"wall-clock")',
            '(cat:cs.LG OR cat:cs.CL) AND (abs:"small model" OR abs:"50M" OR abs:"1B")',
        ],
        "openalex": "small language models scaling laws compute-optimal data-constrained",
        "openalex_extra": ["wall-clock constrained small model 50M 1B scaling laws"],
        "core": ("small language model", "small language models", "scaling law", "scaling laws", "compute-optimal", "data-constrained", "small model"),
        "bonus": ("compute", "budget", "parameters", "tokens", "training data", "efficiency", "slm", "edge", "performance"),
    },
}

rejections: dict[str, int] = {}
rejected_items: list[dict[str, str]] = []
api_attempts: dict[str, int] = {"arxiv": 0, "openalex": 0, "semantic_scholar": 0, "aclanthology": 0}

_last_s2 = [0.0]


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def snippet(text: str, limit: int = SNIPPET_MAX) -> str:
    s = clean(text)
    if len(s) <= limit:
        return s
    cut = s[: limit - 1].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return (cut or s[: limit - 1]) + "…"


def reject(reason: str, title: str = "", url: str = "") -> None:
    key = reason.split(":", 1)[0]
    rejections[key] = rejections.get(key, 0) + 1
    if len(rejected_items) < 200 and (title or url):
        rejected_items.append({"title": title[:200], "url": url[:200], "reason": reason[:160]})


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def to_int(v) -> int:
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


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


def theme_score(theme: str, text: str) -> int:
    t = text.lower()
    cfg = THEMES[theme]
    score = 3 * sum(1 for kw in cfg["core"] if kw in t)
    score += sum(1 for kw in cfg["bonus"] if kw in t)
    score -= 5 * sum(1 for kw in OFF_TOPIC if kw in t)
    return score


OFF_TOPIC = (
    "biological systems", "packet recognition", "malware", "backdoor", "dreaming",
    "genomics", "neuroimaging", "traffic forecasting", "longitudinal flow matching",
    "survival analysis", "meteorological", "weather and climate", "fluorescence",
)


def ident_keys(rec: dict) -> set[str]:
    """Canonical identity keys: normalized arXiv id, DOI, normalized title."""
    keys: set[str] = set()
    sid = rec.get("source_id") or rec.get("arxiv_id") or ""
    m = re.search(r"(\d{4}\.\d{4,5})", sid)
    if m:
        keys.add("arxiv:" + norm_text(m.group(1)))
    doi = rec.get("doi") or ""
    if doi:
        keys.add("doi:" + norm_text(doi))
        m2 = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi)
        if m2:
            keys.add("arxiv:" + norm_text(m2.group(1)))
    keys.add("title:" + norm_text(rec.get("title") or ""))
    return keys


def reconstruct_abstract(inv: dict) -> str:
    if not inv:
        return ""
    positions: list[tuple[int, str]] = []
    for word, idxs in inv.items():
        for i in idxs:
            positions.append((i, word))
    positions.sort()
    return clean(" ".join(w for _, w in positions))


def throttle_s2() -> None:
    """Semantic Scholar: no API key, respect >=1.5s between requests."""
    now = time.monotonic()
    wait = S2_MIN_INTERVAL - (now - _last_s2[0])
    if wait > 0:
        time.sleep(wait)
    _last_s2[0] = time.monotonic()


# ---------------------------------------------------------------- fetchers

def fetch_arxiv(theme: str, query: str) -> list[dict]:
    """Query arXiv API across the 2024/2025/2026 windows; rank locally later."""
    out: list[dict] = []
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
                reject("arxiv_parse_error", raw_id, raw_id)
                continue
            arxiv_id = m.group(1)
            title = clean(entry.findtext("a:title", default="", namespaces=ARXIV_NS))
            abstract = clean(entry.findtext("a:summary", default="", namespaces=ARXIV_NS))
            published = clean(entry.findtext("a:published", default="", namespaces=ARXIV_NS))
            year = to_int(published[:4]) if published[:4].isdigit() else 0
            authors = [
                clean(a.findtext("a:name", default="", namespaces=ARXIV_NS))
                for a in entry.findall("a:author", ARXIV_NS)
            ]
            authors = [a for a in authors if a]
            doi_el = entry.find("a:doi", ARXIV_NS)
            doi = clean(doi_el.text) if doi_el is not None and doi_el.text else ""
            out.append({
                "title": title,
                "authors": authors[:12],
                "year": year,
                "source_id": arxiv_id,
                "api_source": "arxiv",
                "url": f"https://arxiv.org/abs/{arxiv_id}",
                "abstract": abstract,
                "arxiv_id": arxiv_id,
                "doi": doi,
                "primary_theme": theme,
            })
        time.sleep(2.5)  # arXiv courtesy rate limit
    return out


def fetch_openalex(theme: str, search: str) -> list[dict]:
    params = {
        "search": search,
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
    for w in data.get("results", []) or []:
        title = clean(w.get("title") or "")
        year = to_int(w.get("publication_year") or 0)
        doi = clean(w.get("doi") or "")
        loc = w.get("primary_location") or {}
        link = clean(loc.get("landing_page_url") or "")
        arxiv_url = clean((w.get("ids") or {}).get("arxiv") or "")
        url_candidate = doi or link or arxiv_url
        if not title or not url_candidate or not (YEAR_MIN <= year <= YEAR_MAX):
            reject("openalex_incomplete_or_out_of_year", title, url_candidate)
            continue
        abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
        authors = [
            clean((a.get("author") or {}).get("display_name") or "")
            for a in (w.get("authorships") or [])[:12]
        ]
        authors = [a for a in authors if a]
        arxiv_id = clean((w.get("ids") or {}).get("arxiv") or "")
        if not arxiv_id:
            m = re.search(r"arxiv\.(\d{4}\.\d{4,5})", doi)
            if m:
                arxiv_id = m.group(1)
        out.append({
            "title": title,
            "authors": authors,
            "year": year,
            "source_id": clean(w.get("id") or "").rsplit("/", 1)[-1],
            "api_source": "openalex",
            "url": url_candidate,
            "abstract": abstract,
            "arxiv_id": arxiv_id,
            "doi": doi,
            "primary_theme": theme,
        })
    time.sleep(0.5)
    return out


def fetch_semantic_scholar(theme: str, terms: list[str]) -> list[dict]:
    """Semantic Scholar public Graph API; >=1.5s sleep between requests; graceful 429."""
    query = " ".join(terms)
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode({
        "query": query,
        "fields": "title,year,authors,abstract,url,externalIds",
        "limit": 10,
    })
    api_attempts["semantic_scholar"] += 1
    throttle_s2()
    try:
        raw = http_read(url, timeout=25, retries=1)
        data = json.loads(raw.decode("utf-8"))
    except urllib.error.HTTPError as exc:
        reject(f"semantic_scholar_http_{exc.code}", theme, url)
        return []
    except Exception as exc:
        reject(f"semantic_scholar_query_error:{type(exc).__name__}", theme, url)
        return []
    out: list[dict] = []
    for item in data.get("data", []) or []:
        title = clean(item.get("title") or "")
        if not title:
            continue
        year = to_int(item.get("year") or 0)
        authors: list[str] = []
        for a in item.get("authors") or []:
            nm = clean(a.get("name")) if isinstance(a, dict) else clean(a)
            if nm and nm not in authors:
                authors.append(nm)
        abstract = clean(item.get("abstract") or "")
        urlp = clean(item.get("url") or "")
        ext = item.get("externalIds") or {}
        arxiv_id = clean(ext.get("ArXiv") or "")
        doi = clean(ext.get("DOI") or "")
        if not urlp:
            reject("semantic_scholar_missing_url", title, url)
            continue
        out.append({
            "title": title,
            "authors": authors[:12],
            "year": year,
            "source_id": clean(item.get("paperId") or "") or arxiv_id or doi,
            "api_source": "semantic_scholar",
            "url": urlp,
            "abstract": abstract,
            "arxiv_id": arxiv_id,
            "doi": doi,
            "primary_theme": theme,
        })
    return out


def fetch_acl(theme: str, terms: list[str]) -> list[dict]:
    """ACL Anthology search page (HTTP 200 verified); follow any paper links."""
    query = " ".join(terms)
    url = "https://aclanthology.org/search?" + urllib.parse.urlencode({"search": query})
    api_attempts["aclanthology"] += 1
    try:
        raw = http_read(url, timeout=25, retries=1)
    except urllib.error.HTTPError as exc:
        reject(f"aclanthology_http_{exc.code}", theme, url)
        return []
    except Exception as exc:
        reject(f"aclanthology_query_error:{type(exc).__name__}", theme, url)
        return []
    html = raw.decode("utf-8", "replace")
    links = re.findall(r'href="(/[^"]*(?:/abs/|/papers/)[^"]*)"', html)
    out: list[dict] = []
    for link in links[:5]:
        abs_url = "https://aclanthology.org" + link
        try:
            raw2 = http_read(abs_url, timeout=20, retries=1)
            page = raw2.decode("utf-8", "replace")
        except Exception:
            reject("aclanthology_paper_fetch_error", link, abs_url)
            continue
        m = re.search(r"<title>(.*?)</title>", page)
        title = clean(m.group(1)) if m else link
        year = 0
        mm = re.search(r"/abs/(\d{4})", link)
        if mm:
            year = int(mm.group(1))
        out.append({
            "title": title,
            "authors": [],
            "year": year,
            "source_id": link,
            "api_source": "aclanthology",
            "url": abs_url,
            "abstract": "",
            "primary_theme": theme,
        })
    if not out and not links:
        reject("aclanthology_no_results", theme, url)
    return out


# ---------------------------------------------------------------- seed / io

def load_seed() -> list[dict]:
    if not OUT_JSON.exists():
        return []
    try:
        data = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(data, dict):
        papers = data.get("papers")
        return papers if isinstance(papers, list) else []
    if isinstance(data, list):
        return data
    return []


def valid_seed_record(rec: dict) -> bool:
    for f in REQUIRED_PAPER_FIELDS:
        if f not in rec or rec[f] in (None, ""):
            reject(f"seed_missing_field:{f}", rec.get("title", ""), rec.get("url", ""))
            return False
    if rec.get("http_status") != 200:
        reject(f"http_not_200:{rec.get('http_status')}", rec["title"], rec["url"])
        return False
    return True


def main() -> int:
    papers: list[dict] = []
    seen: set[tuple[str, str]] = set()
    prior_reverified = 0

    # 1) Re-verify the previously stored (seed) papers.
    seed = load_seed()
    for rec in seed:
        if not isinstance(rec, dict) or not valid_seed_record(rec):
            continue
        try:
            status, method = verify_url(rec["url"])
        except Exception as exc:
            reject(f"http_verify_error:{type(exc).__name__}", rec["title"], rec["url"])
            continue
        if status != 200:
            reject(f"http_not_200:{status}/{method}", rec["title"], rec["url"])
            continue
        keys = ident_keys(rec)
        if keys & seen:
            reject("duplicate", rec["title"], rec["url"])
            continue
        out = dict(rec)
        out["http_status"] = 200
        out["checked_at_utc"] = utc_now()
        out["themes"] = list(out.get("themes") or [])
        snippet_val = out.get("abstract_snippet") or ""
        if len(snippet_val) > SNIPPET_MAX:
            out["abstract_snippet"] = snippet(snippet_val, SNIPPET_MAX)
        seen.update(keys)
        papers.append(out)
        prior_reverified += 1
        print(f"[seed] {status} {method} {rec['title'][:70]}", flush=True)

    # 2) Live fetch candidates from all four APIs.
    candidates: list[dict] = []
    for theme in THEMES:
        queries = [THEMES[theme]["arxiv"]] + list(THEMES[theme].get("arxiv_extra", []))
        for q in queries:
            candidates.extend(fetch_arxiv(theme, q))
        searches = [THEMES[theme]["openalex"]] + list(THEMES[theme].get("openalex_extra", []))
        for s in searches:
            candidates.extend(fetch_openalex(theme, s))
        terms = [theme.replace("_", " ")]
        for c in fetch_semantic_scholar(theme, terms):
            candidates.append(c)
        for c in fetch_acl(theme, terms):
            candidates.append(c)

    # 3) Deduplicate / rank candidates.
    scored: list[tuple[int, dict]] = []
    for c in candidates:
        title = clean(c.get("title") or "")
        if not title:
            continue
        year = to_int(c.get("year") or 0)
        if not (YEAR_MIN <= year <= YEAR_MAX):
            reject("out_of_year", title, c.get("url", ""))
            continue
        keys = ident_keys(c)
        if keys & seen:
            reject("duplicate", title, c.get("url", ""))
            continue
        seen.update(keys)
        theme = c.get("primary_theme") or ""
        if theme not in THEMES:
            continue
        score = theme_score(theme, title + " " + clean(c.get("abstract") or "")) + 2 * theme_score(theme, title)
        if score < 5:
            continue
        scored.append((score, c))
    scored.sort(key=lambda t: (-t[0], -to_int(t[1].get("year") or 0), t[1]["title"].lower()))

    per_theme = {t: 0 for t in THEMES}
    for rec in papers:
        for t in rec.get("themes") or []:
            if t in per_theme:
                per_theme[t] += 1

    # 4) Select up to caps, verifying each URL with HTTP 200.
    for score, c in scored:
        if len(papers) >= MAX_TOTAL:
            break
        theme = c.get("primary_theme") or ""
        if theme not in THEMES:
            continue
        if per_theme[theme] >= MAX_PER_THEME:
            continue
        try:
            status, method = verify_url(c["url"])
        except Exception as exc:
            reject(f"http_verify_error:{type(exc).__name__}", c["title"], c["url"])
            continue
        if status != 200:
            reject(f"http_not_200:{status}/{method}", c["title"], c["url"])
            continue
        title = clean(c["title"])
        abstract = clean(c.get("abstract") or "")
        labels = [theme]
        for other in THEMES:
            if other != theme and theme_score(other, title + " " + abstract) >= 9:
                labels.append(other)
        rec = {
            "title": title,
            "authors": [a for a in (c.get("authors") or []) if a][:12],
            "year": to_int(c.get("year") or 0),
            "source_id": clean(c.get("source_id") or "") or clean(c.get("arxiv_id") or "") or clean(c.get("doi") or ""),
            "api_source": c.get("api_source", ""),
            "url": c["url"],
            "http_status": 200,
            "checked_at_utc": utc_now(),
            "themes": labels,
            "abstract_snippet": snippet(abstract),
        }
        papers.append(rec)
        per_theme[theme] += 1
        print(f"[verify] {status} {method} {theme} {title[:70]}", flush=True)

    # 5) Stats + outputs.
    by_theme = {t: per_theme[t] for t in THEMES}
    stats = {
        "total": len(papers),
        "target_min": TARGET_MIN,
        "target_max": TARGET_MAX,
        "prior_reverified": prior_reverified,
        "newly_added": len(papers) - prior_reverified,
        "by_theme": by_theme,
        "http_200_verified": len(papers),
    }
    payload = {
        "schema_version": 1,
        "generated_utc": utc_now(),
        "stats": stats,
        "api_attempts": dict(sorted(api_attempts.items())),
        "rejection_reasons": dict(sorted(rejections.items())),
        "rejected_items": rejected_items[:200],
        "papers": papers,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSON.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    with OUT_NDJSON.open("w", encoding="utf-8") as fh:
        for p in papers:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"[scout] wrote {len(papers)} verified papers to {OUT_JSON}")
    print(f"[scout] prior re-verified: {prior_reverified}; newly added: {len(papers) - prior_reverified}")
    print("[scout] per theme:", by_theme)
    print("[scout] api attempts:", payload["api_attempts"])
    print("[scout] rejection reasons:", payload["rejection_reasons"])
    return 0 if len(papers) >= 30 else 1


if __name__ == "__main__":
    sys.exit(main())
