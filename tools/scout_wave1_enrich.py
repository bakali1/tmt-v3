#!/usr/bin/env python3
"""scout_wave1_enrich.py - Targeted 2025/2026 enrichment for Wave-1 lines.

Targets the two surviving Wave-1 research lines:
  * (a) I-21 + I-16: rare-token / byte-level embedding representation collapse,
        anisotropy, embedding degeneration, frequency-weighted loss, logit
        calibration, trust-region / anchored LoRA / PEFT.
        -> theme tag ``wave1_i21_i16``
  * (b) I-18: early-layer / prefix-length routing, short-prefix routing,
        OOD prefix / prompt-shift routing, prototype / centroid routing in
        MoE or continual learning.
        -> theme tag ``wave1_i18``

Python 3 stdlib only.  Queries live arXiv (and OpenAlex when unthrottled),
strictly deduplicates against the existing verified-paper corpus (normalized
arXiv id, normalized URL, normalized title), and only accepts records that
pass the strict citation gate (live HTTP 200 via HEAD with GET fallback,
year in 2025/2026, complete metadata, verbatim abstract snippet <= 400 chars).

Merges new records into docs/research/verified_papers.json and regenerates
docs/research/verified_papers.ndjson (same paper set, one JSON per line).
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VERIFIED_JSON = os.path.join(REPO_ROOT, "docs", "research", "verified_papers.json")
VERIFIED_NDJSON = os.path.join(REPO_ROOT, "docs", "research", "verified_papers.ndjson")

UA = "tmt-v3-wave1-enrich/1.0 (python-urllib; respectful paced)"
REQUEST_TIMEOUT = 30
VERIFY_TIMEOUT = 20
MAX_SNIPPET = 400
MIN_NEW = 15
MAX_NEW = 25
TARGET_NEW = 24
YEAR_MIN = 2025
YEAR_MAX = 2026

BASE_THEMES = [
    "cl_adapters",
    "routing_ood",
    "consolidation_memory",
    "byte_lm",
    "efficiency_fusion",
    "small_scaling",
]
LINE_TO_THEME = {
    "wave1_i21_i16": "wave1_i21_i16",
    "wave1_i18": "wave1_i18",
}

# ---------------------------------------------------------------------------
# pacing / HTTP
# ---------------------------------------------------------------------------

class Pacer:
    """Enforce at least `interval` seconds between consecutive requests."""

    def __init__(self, interval=1.5):
        self.interval = interval
        self.last = None

    def wait(self):
        now = time.monotonic()
        if self.last is not None:
            elapsed = now - self.last
            delay = self.interval - elapsed
            if delay > 0:
                time.sleep(delay)
        self.last = time.monotonic()


PACER = Pacer(1.5)


def http_request(url, params=None, method="GET", timeout=REQUEST_TIMEOUT):
    """Perform one HTTP request.  Returns (status, body_bytes, error_str)."""
    target = url
    if params:
        target = url + ("&" if "?" in url else "?") + urllib.parse.urlencode(params)
    headers = {
        "User-Agent": UA,
        "Accept": "application/atom+xml, application/json, text/html, */*",
    }
    req = urllib.request.Request(target, method=method, headers=headers)
    PACER.wait()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read() if method != "HEAD" else b""
            return resp.status, body, ""
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read() if method != "HEAD" else b""
        except Exception:
            body = b""
        return exc.code, body, "http_%s" % exc.code
    except Exception as exc:
        return None, b"", "%s:%s" % (type(exc).__name__, str(exc)[:120])


def http_ok(url, stats, rejections):
    """Live URL check: HEAD first, GET fallback.  Requires HTTP 200."""
    for attempt in range(1, 3):
        status, body, err = http_request(url, method="HEAD", timeout=VERIFY_TIMEOUT)
        stats["api_attempts"]["url_verify"] += 1
        if status == 200:
            return True
        if status == 429 and attempt == 1:
            time.sleep(8.0)
            continue
        status2, body2, err2 = http_request(url, method="GET", timeout=VERIFY_TIMEOUT)
        stats["api_attempts"]["url_verify"] += 1
        if status2 == 200 and body2:
            return True
        if status2 == 429 and attempt == 1:
            time.sleep(8.0)
            continue
        rejections.append({
            "title": "",
            "url": url,
            "reason": "http_not_200:%s/%s" % (status, status2),
        })
        return False
    rejections.append({"title": "", "url": url, "reason": "http_not_200:429_retries"})
    return False


# ---------------------------------------------------------------------------
# normalization / dedup
# ---------------------------------------------------------------------------

def norm_text(value):
    return re.sub(r"[^a-z0-9]+", "", (value or "").lower())


def norm_url(url):
    u = (url or "").strip().lower()
    u = re.sub(r"^http://", "https://", u)
    u = re.sub(r"^https://www\.", "https://", u)
    u = re.sub(r"/+$", "", u)
    return u


def norm_arxiv_id(value):
    s = (value or "").strip().lower()
    s = re.sub(r"^arxiv[:/]", "", s)
    s = re.sub(r"^https?://(www\.)?arxiv\.org/(abs|pdf)/", "", s)
    s = re.sub(r"\.pdf$", "", s)
    s = re.sub(r"v\d+$", "", s)
    return s


def arxiv_id_from_url(url):
    m = re.search(r"arxiv\.org/(?:abs|pdf)/([^/?#]+)", (url or "").lower())
    if not m:
        return ""
    return norm_arxiv_id(m.group(1))


def paper_dedup_keys(p):
    keys = set()
    t = norm_text(p.get("title"))
    if t:
        keys.add("title:" + t)
    u = norm_url(p.get("url"))
    if u:
        keys.add("url:" + u)
    sid = (p.get("source_id") or "").strip()
    aid = norm_arxiv_id(sid)
    if p.get("api_source") == "arxiv" and aid:
        keys.add("arxiv:" + aid)
    aid2 = arxiv_id_from_url(p.get("url"))
    if aid2:
        keys.add("arxiv:" + aid2)
    return keys


def build_existing_keys(papers):
    keys = set()
    for p in papers:
        keys.update(paper_dedup_keys(p))
    return keys


def record_rejection(stats, reason):
    stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1


# ---------------------------------------------------------------------------
# arXiv
# ---------------------------------------------------------------------------

ARXIV_API = "https://export.arxiv.org/api/query"
ATOM = "{http://www.w3.org/2005/Atom}"

QUERIES = [
    # --- (a) I-21 + I-16 ---
    ("wave1_i21_i16", 'all:"rare token" AND all:embedding', "byte_lm"),
    ("wave1_i21_i16", 'all:"rare byte" AND all:embedding', "byte_lm"),
    ("wave1_i21_i16", 'all:"embedding collapse" AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:anisotropy AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"representation collapse" AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"frequency" AND all:"cross-entropy" AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"logit calibration" AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"rare token" AND all:calibration', "byte_lm"),
    ("wave1_i21_i16", 'all:"trust region" AND all:"LoRA"', "cl_adapters"),
    ("wave1_i21_i16", 'all:anchored AND all:LoRA', "cl_adapters"),
    ("wave1_i21_i16", 'all:PEFT AND all:embedding AND all:"language model"', "cl_adapters"),
    ("wave1_i21_i16", 'all:"embedding degeneration" AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"token frequency" AND all:embedding', "byte_lm"),
    ("wave1_i21_i16", 'all:"long-tail" AND all:embedding AND all:"language model"', "byte_lm"),
    ("wave1_i21_i16", 'all:"logit adjustment" AND all:"language model"', "byte_lm"),
    # --- (b) I-18 ---
    ("wave1_i18", 'all:"early layer" AND all:routing', "routing_ood"),
    ("wave1_i18", 'all:"short prefix" AND all:routing', "routing_ood"),
    ("wave1_i18", 'all:"prompt routing" AND all:"mixture of experts"', "routing_ood"),
    ("wave1_i18", 'all:"out-of-distribution" AND all:routing AND all:"mixture of experts"', "routing_ood"),
    ("wave1_i18", 'all:prototype AND all:routing AND all:"mixture of experts"', "routing_ood"),
    ("wave1_i18", 'all:centroid AND all:routing AND all:"continual learning"', "routing_ood"),
    ("wave1_i18", 'all:"prefix length" AND all:routing', "routing_ood"),
    ("wave1_i18", 'all:router AND all:"distribution shift" AND all:"mixture of experts"', "routing_ood"),
    ("wave1_i18", 'all:"prototype routing"', "routing_ood"),
    ("wave1_i18", 'all:prefix AND all:routing AND all:"language model"', "routing_ood"),
    ("wave1_i18", 'all:routing AND all:"distribution shift" AND all:"language model"', "routing_ood"),
]

OPENALEX_QUERIES = [
    ("wave1_i21_i16", "rare token embedding language model", "byte_lm"),
    ("wave1_i18", "prompt routing mixture of experts", "routing_ood"),
]

# Higher-signal relevance scoring (title phrases dominate; abstract adds support).
LINE_A_GROUPS = [
    (4.0, re.compile(
        r"embedding collapse|representation collapse|embedding degeneration|"
        r"degenerat|anisotrop|isotrop|embedding geometry|narrow cone|"
        r"embedding cone|token embedding|embedding drift", re.I)),
    (4.0, re.compile(
        r"rare[- ]token|rare[- ]byte|byte[- ]level|byte[- ]patch|"
        r"low[- ]frequency token|long[- ]tail token|frequency[- ]weighted|"
        r"inverse[- ]frequen|frequency weighting|frequency-aware|token frequency|"
        r"frequency[- ]aware loss", re.I)),
    (3.5, re.compile(
        r"logit calibration|logit calibrat|calibrat|label smoothing|"
        r"temperature scaling|logit adjustment|bias correction", re.I)),
    (4.0, re.compile(
        r"trust[- ]region|anchored?\s+lora|anchor(?:ed)?\s+finetun|\blora\b|"
        r"\bpeft\b|parameter[- ]efficient|low[- ]rank adapt|\badapter\b", re.I)),
]
LINE_A_OFFTOPIC = re.compile(
    r"image|video|vision|medical|clinical|ultrasound|ehr|health|crop|"
    r"wireless|speech|audio|molecul|chemical|recommendation|trading|"
    r"graph|point cloud|3d|render|view synthesis", re.I)

LINE_B_CORE = re.compile(
    r"\brouting\b|\brouter\b|\brouters\b|mixture[- ]of[- ]experts|\bmoe\b|"
    r"expert[- ]routing|routing[- ]", re.I)
LINE_B_GROUPS = [
    re.compile(
        r"short[- ]prefix|prefix[- ]length|prefix routing|early[- ]layer|"
        r"early[- ]exit|prompt routing|first[- ]\w+[- ]prefix|prefix token", re.I),
    re.compile(
        r"prototype|prototypical|centroid|cluster routing|cluster assignment|"
        r"anchor routing", re.I),
    re.compile(
        r"out[- ]of[- ]distribution|\bood\b|distribution shift|prompt shift|"
        r"domain shift|zero[- ]shot routing|unseen", re.I),
    re.compile(
        r"load[- ]balanc|expert choice|token[- ]level rout|token[- ]wise moe|"
        r"hard[- ]routing|top[- ]k|expert skipping|routing collapse|"
        r"expert masking|expert compression|expert pruning", re.I),
]
LINE_B_OFFTOPIC = re.compile(
    r"crop|disease|medical|clinical|ultrasound|ehr|health|sports|proficiency|"
    r"video|federated|forecasting|sentiment|recommendation|molecul|chemical|"
    r"wireless|image|vision|speech|audio|3d|render", re.I)


def relevance_score(cand):
    """Return (is_relevant, score) using title-dominant topical signals."""
    title = cand.get("title") or ""
    abstract = cand.get("abstract") or ""
    text = title + " " + abstract
    if cand["line"] == "wave1_i21_i16":
        title_score = 0.0
        total = 0.0
        for weight, rx in LINE_A_GROUPS:
            in_title = bool(rx.search(title))
            in_text = bool(rx.search(abstract))
            if in_title:
                title_score += weight
                total += weight
            if in_text:
                total += weight * 0.4
        # anisotropy/geometry signal only counts when embeddings/tokens are discussed
        if re.search(r"anisotrop|isotrop|degenerat", title, re.I) and not re.search(
            r"embedding|representation|token|language model|\bllm", text, re.I
        ):
            return False, 0.0
        if LINE_A_OFFTOPIC.search(title):
            total -= 1.5
        ok = title_score >= 3.5 and total >= 4.5
        return ok, total
    # I-18 routing line
    title_core = bool(LINE_B_CORE.search(title))
    spec_title = sum(1 for rx in LINE_B_GROUPS if rx.search(title))
    spec_text = sum(1 for rx in LINE_B_GROUPS if rx.search(abstract))
    router_word = bool(re.search(r"\brouting\b|\brouter\b", title, re.I))
    score = (4.0 if title_core else 0.0) + 2.5 * spec_title + 1.0 * spec_text
    if router_word:
        score += 1.0
    if LINE_B_OFFTOPIC.search(title):
        score -= 3.0
    ok = title_core and (spec_title >= 1 or (router_word and spec_text >= 1))
    return ok, score


def clean_ws(s):
    return re.sub(r"\s+", " ", (s or "")).strip()


def arxiv_search(query, line, base_theme, stats, rejections):
    params = {
        "search_query": query,
        "start": 0,
        "max_results": 40,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    body = None
    for attempt in range(1, 3):
        status, payload, err = http_request(ARXIV_API, params=params)
        stats["api_attempts"]["arxiv"] += 1
        if status == 200 and payload:
            body = payload
            break
        reason = "arxiv_http_%s" % (status if status is not None else "error")
        record_rejection(stats, reason)
        rejections.append({"title": query, "url": ARXIV_API, "reason": reason})
        if status == 429 or status == 503:
            time.sleep(10.0 * attempt)
            continue
        return []
    if body is None:
        return []
    try:
        root = ET.fromstring(body)
    except Exception:
        record_rejection(stats, "arxiv_invalid_xml")
        rejections.append({"title": query, "url": ARXIV_API, "reason": "arxiv_invalid_xml"})
        return []
    out = []
    for entry in root.findall(ATOM + "entry"):
        raw_id = (entry.findtext(ATOM + "id") or "").strip()
        m = re.search(r"/abs/(.+)$", raw_id)
        if not m:
            record_rejection(stats, "arxiv_missing_id")
            continue
        aid = norm_arxiv_id(m.group(1))
        if not aid:
            record_rejection(stats, "arxiv_missing_id")
            continue
        title = clean_ws(entry.findtext(ATOM + "title"))
        summary = clean_ws(entry.findtext(ATOM + "summary"))
        published = (entry.findtext(ATOM + "published") or "").strip()
        ym = re.match(r"(\d{4})-", published)
        year = int(ym.group(1)) if ym else None
        authors = []
        for a in entry.findall(ATOM + "author"):
            name = clean_ws(a.findtext(ATOM + "name"))
            if name and name not in authors:
                authors.append(name)
        out.append({
            "line": line,
            "base_theme": base_theme,
            "api_source": "arxiv",
            "source_id": aid,
            "title": title,
            "authors": authors,
            "year": year,
            "url": "https://arxiv.org/abs/" + aid,
            "abstract": summary,
        })
    return out


# ---------------------------------------------------------------------------
# OpenAlex
# ---------------------------------------------------------------------------

def reconstruct_abstract(inv):
    if not isinstance(inv, dict) or not inv:
        return ""
    positions = []
    for word, idxs in inv.items():
        if not isinstance(idxs, list):
            continue
        for i in idxs:
            if isinstance(i, int):
                positions.append((i, word))
    if not positions:
        return ""
    positions.sort()
    max_i = max(i for i, _ in positions)
    words = [""] * (max_i + 1)
    for i, w in positions:
        if 0 <= i <= max_i:
            words[i] = w
    return clean_ws(" ".join(w for w in words if w))


def openalex_search(query, line, base_theme, stats, rejections):
    params = {
        "search": query,
        "filter": "from_publication_date:2025-01-01,to_publication_date:2026-12-31",
        "per-page": 25,
    }
    url = "https://api.openalex.org/works"
    status, payload, err = http_request(url, params=params, timeout=REQUEST_TIMEOUT)
    stats["api_attempts"]["openalex"] += 1
    if status == 429:
        record_rejection(stats, "openalex_http_429")
        rejections.append({"title": query, "url": url, "reason": "openalex_http_429"})
        return []
    if status != 200 or not payload:
        reason = "openalex_http_%s" % (status if status is not None else "error")
        record_rejection(stats, reason)
        rejections.append({"title": query, "url": url, "reason": reason})
        return []
    try:
        data = json.loads(payload.decode("utf-8"))
    except Exception:
        record_rejection(stats, "openalex_invalid_json")
        rejections.append({"title": query, "url": url, "reason": "openalex_invalid_json"})
        return []
    out = []
    for work in data.get("results") or []:
        title = clean_ws(work.get("display_name") or work.get("title"))
        abstract = reconstruct_abstract(work.get("abstract_inverted_index"))
        year = work.get("publication_year")
        authors = []
        for a in work.get("authorships") or []:
            name = clean_ws(((a or {}).get("author") or {}).get("display_name"))
            if name and name not in authors:
                authors.append(name)
        wid = (work.get("id") or "").rsplit("/", 1)[-1]
        loc = work.get("primary_location") or {}
        candidate_urls = []
        if loc.get("landing_page_url"):
            candidate_urls.append(loc["landing_page_url"].strip())
        if work.get("doi"):
            candidate_urls.append(work["doi"].strip())
        candidate_urls.append("https://openalex.org/" + wid if wid else "")
        url2 = next((u for u in candidate_urls if u), "")
        out.append({
            "line": line,
            "base_theme": base_theme,
            "api_source": "openalex",
            "source_id": wid,
            "title": title,
            "authors": authors,
            "year": year if isinstance(year, int) else None,
            "url": url2,
            "abstract": abstract,
            "alt_urls": candidate_urls[1:],
        })
    return out


# ---------------------------------------------------------------------------
# validation / selection
# ---------------------------------------------------------------------------

def assign_themes(cand):
    line = cand["line"]
    base = cand.get("base_theme") or ("byte_lm" if line == "wave1_i21_i16" else "routing_ood")
    text = (cand.get("title") or "") + " " + (cand.get("abstract") or "")
    if base not in BASE_THEMES:
        base = "byte_lm" if line == "wave1_i21_i16" else "routing_ood"
    if line == "wave1_i21_i16" and re.search(
        r"\blora\b|adapter|peft|trust[- ]region|anchored|parameter[- ]efficient", text, re.I
    ):
        base = "cl_adapters"
    themes = [base]
    if line == "wave1_i18" and re.search(r"continual learning", text, re.I):
        if "cl_adapters" not in themes:
            themes.append("cl_adapters")
    themes.append(line)
    return themes


def validate_candidate(cand, existing_keys, seen_keys, stats, rejections):
    title = clean_ws(cand.get("title"))
    abstract = clean_ws(cand.get("abstract"))
    authors = [clean_ws(a) for a in (cand.get("authors") or []) if clean_ws(a)]
    year = cand.get("year")
    url = (cand.get("url") or "").strip()
    source_id = (cand.get("source_id") or "").strip()
    api_source = cand.get("api_source")
    if not title:
        record_rejection(stats, "missing_title")
        return None
    if not authors:
        record_rejection(stats, "missing_authors")
        rejections.append({"title": title, "url": url, "reason": "missing_authors"})
        return None
    if not isinstance(year, int) or year not in (YEAR_MIN, YEAR_MAX):
        record_rejection(stats, "year_out_of_range")
        rejections.append({"title": title, "url": url, "reason": "year_out_of_range"})
        return None
    if not abstract:
        record_rejection(stats, "missing_abstract")
        rejections.append({"title": title, "url": url, "reason": "missing_abstract"})
        return None
    if not url or not source_id or api_source not in ("arxiv", "openalex"):
        record_rejection(stats, "invalid_record")
        rejections.append({"title": title, "url": url, "reason": "invalid_record"})
        return None
    ok, score = relevance_score({**cand, "title": title, "abstract": abstract})
    if not ok:
        record_rejection(stats, "irrelevant")
        rejections.append({"title": title, "url": url, "reason": "irrelevant"})
        return None

    themes = assign_themes({**cand, "title": title, "abstract": abstract})
    rec = {
        "title": title,
        "authors": authors,
        "year": year,
        "source_id": source_id,
        "api_source": api_source,
        "url": url,
        "http_status": 200,  # replaced after live verification
        "checked_at_utc": "",  # filled after verification
        "themes": themes,
        "abstract_snippet": abstract[:MAX_SNIPPET],
        "_score": score,
    }
    # dedup by normalized title, normalized URL, normalized arXiv ID
    keys = paper_dedup_keys(rec)
    if keys & existing_keys:
        record_rejection(stats, "duplicate")
        rejections.append({"title": title, "url": url, "reason": "duplicate"})
        return None
    if keys & seen_keys:
        record_rejection(stats, "duplicate")
        rejections.append({"title": title, "url": url, "reason": "duplicate"})
        return None
    return rec


def verify_record(rec):
    """Final strict citation gate check on a built record."""
    problems = []
    if not isinstance(rec.get("title"), str) or not rec["title"].strip():
        problems.append("title")
    if not isinstance(rec.get("authors"), list) or not rec["authors"] or any(
        not isinstance(a, str) or not a.strip() for a in rec["authors"]
    ):
        problems.append("authors")
    y = rec.get("year")
    if not isinstance(y, int) or y not in (YEAR_MIN, YEAR_MAX):
        problems.append("year")
    if not isinstance(rec.get("source_id"), str) or not rec["source_id"].strip():
        problems.append("source_id")
    if rec.get("api_source") not in ("arxiv", "openalex"):
        problems.append("api_source")
    if not isinstance(rec.get("url"), str) or not rec["url"].strip():
        problems.append("url")
    if rec.get("http_status") != 200:
        problems.append("http_status")
    if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", rec.get("checked_at_utc") or ""):
        problems.append("checked_at_utc")
    th = rec.get("themes")
    if (
        not isinstance(th, list)
        or not th
        or any(t not in BASE_THEMES + list(LINE_TO_THEME.values()) for t in th)
        or not any(t in BASE_THEMES for t in th)
        or sum(1 for t in th if t in LINE_TO_THEME) != 1
    ):
        problems.append("themes")
    snip = rec.get("abstract_snippet")
    if not isinstance(snip, str) or not snip.strip() or len(snip) > MAX_SNIPPET:
        problems.append("abstract_snippet")
    return problems


def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    with open(VERIFIED_JSON, "r", encoding="utf-8") as fh:
        store = json.load(fh)
    existing = list(store.get("papers") or [])
    old_total = len(existing)
    existing_keys = build_existing_keys(existing)

    stats = {
        "api_attempts": {"arxiv": 0, "openalex": 0, "url_verify": 0},
        "rejection_reasons": {},
    }
    rejections = []
    candidates = []

    print("scout_wave1_enrich: base corpus=%d unique_keys=%d" % (old_total, len(existing_keys)))
    for line, query, base_theme in QUERIES:
        items = arxiv_search(query, line, base_theme, stats, rejections)
        print("  arxiv %-14s %-75s -> %d" % (line, query, len(items)))
        candidates.extend(items)

    for line, query, base_theme in OPENALEX_QUERIES:
        items = openalex_search(query, line, base_theme, stats, rejections)
        print("  openalex %-11s %-72s -> %d" % (line, query, len(items)))
        candidates.extend(items)

    # pre-dedup / validate candidates into per-line pools
    seen_keys = set()
    pools = {"wave1_i21_i16": [], "wave1_i18": []}
    for c in candidates:
        rec = validate_candidate(c, existing_keys, seen_keys, stats, rejections)
        if rec is None:
            continue
        # keep alt_urls only privately for verification retry
        rec["_cand"] = c
        seen_keys.update(paper_dedup_keys(rec))
        pools[rec["themes"][-1]].append(rec)

    # relevance first, then newest, then deterministic title tiebreak
    for line in pools:
        pools[line].sort(key=lambda r: (
            -r.get("_score", 0.0), -(r.get("year") or 0), r["title"].lower()
        ))

    print("candidate pools: i21_i16=%d i18=%d" % (
        len(pools["wave1_i21_i16"]), len(pools["wave1_i18"])
    ))

    # round-robin interleave for line balance, then remaining in either pool
    ordered = []
    ia = ib = 0
    while len(ordered) < TARGET_NEW and (
        ia < len(pools["wave1_i21_i16"]) or ib < len(pools["wave1_i18"])
    ):
        if ia < len(pools["wave1_i21_i16"]):
            ordered.append(pools["wave1_i21_i16"][ia])
            ia += 1
        if len(ordered) >= TARGET_NEW:
            break
        if ib < len(pools["wave1_i18"]):
            ordered.append(pools["wave1_i18"][ib])
            ib += 1
    # if one pool is short, top up from the other
    if len(ordered) < TARGET_NEW:
        leftovers = pools["wave1_i21_i16"][ia:] + pools["wave1_i18"][ib:]
        ordered.extend(leftovers[: TARGET_NEW - len(ordered)])

    checked = []
    for rec in ordered:
        cand = rec.pop("_cand", {})
        rec.pop("_score", None)
        url_ok = http_ok(rec["url"], stats, rejections)
        used_url = rec["url"]
        if not url_ok and rec["api_source"] == "openalex":
            for alt in cand.get("alt_urls") or []:
                if alt and alt != rec["url"] and http_ok(alt, stats, rejections):
                    rec["url"] = alt
                    url_ok = True
                    used_url = alt
                    break
        if not url_ok:
            record_rejection(stats, "http_not_200")
            rejections.append({"title": rec["title"], "url": used_url, "reason": "http_not_200"})
            continue
        rec["checked_at_utc"] = now_iso()
        problems = verify_record(rec)
        if problems:
            record_rejection(stats, "invalid_record:" + ",".join(problems))
            rejections.append({"title": rec["title"], "url": rec["url"], "reason": "invalid_record"})
            continue
        checked.append(rec)
        if len(checked) >= MAX_NEW:
            break

    if len(checked) < MIN_NEW:
        print("ERROR: only %d new verified papers (< %d required)" % (len(checked), MIN_NEW))
        return 1
    if len(checked) > MAX_NEW:
        checked = checked[:MAX_NEW]

    # final dedup safety against existing + within new
    final_keys = set(existing_keys)
    unique_new = []
    for r in checked:
        keys = paper_dedup_keys(r)
        if keys & final_keys:
            record_rejection(stats, "duplicate")
            rejections.append({"title": r["title"], "url": r["url"], "reason": "duplicate"})
            continue
        final_keys.update(keys)
        # keep exact schema field order matching existing records
        unique_new.append({
            "title": r["title"],
            "authors": r["authors"],
            "year": r["year"],
            "source_id": r["source_id"],
            "api_source": r["api_source"],
            "url": r["url"],
            "http_status": 200,
            "checked_at_utc": r["checked_at_utc"],
            "themes": r["themes"],
            "abstract_snippet": r["abstract_snippet"],
        })

    if not (MIN_NEW <= len(unique_new) <= MAX_NEW):
        print("ERROR: final new count %d outside [%d,%d]" % (len(unique_new), MIN_NEW, MAX_NEW))
        return 1

    all_papers = existing + unique_new
    checked_at = now_iso()

    # recompute stats across merged corpus
    by_theme = {}
    by_year = {}
    api_counts = {}
    for p in all_papers:
        for t in p.get("themes") or []:
            by_theme[t] = by_theme.get(t, 0) + 1
        yk = str(p.get("year"))
        by_year[yk] = by_year.get(yk, 0) + 1
        src = p.get("api_source") or "unknown"
        api_counts[src] = api_counts.get(src, 0) + 1

    new_by_line = {"wave1_i21_i16": 0, "wave1_i18": 0}
    new_by_source = {}
    new_by_year = {}
    for p in unique_new:
        for t in ("wave1_i21_i16", "wave1_i18"):
            if t in p["themes"]:
                new_by_line[t] += 1
        new_by_source[p["api_source"]] = new_by_source.get(p["api_source"], 0) + 1
        new_by_year[str(p["year"])] = new_by_year.get(str(p["year"]), 0) + 1

    merged_stats = dict(store.get("stats") or {})
    merged_stats.update({
        "total": len(all_papers),
        "prior_reverified": old_total,
        "newly_added": len(unique_new),
        "by_theme": by_theme,
        "http_200_verified": sum(1 for p in all_papers if p.get("http_status") == 200),
        "by_year": by_year,
        "api_source_counts": api_counts,
        "wave1_enrichment": {
            "new_papers": len(unique_new),
            "by_line": new_by_line,
            "by_api_source": new_by_source,
            "by_year": new_by_year,
        },
    })

    merged_attempts = dict(store.get("api_attempts") or {})
    for k, v in stats["api_attempts"].items():
        merged_attempts[k] = merged_attempts.get(k, 0) + v

    merged_rejections_map = dict(store.get("rejection_reasons") or {})
    # Keep existing historical reasons; record this run's reasons additively.
    for k, v in stats["rejection_reasons"].items():
        merged_rejections_map[k] = merged_rejections_map.get(k, 0) + v

    merged_rejected_items = list(store.get("rejected_items") or []) + rejections

    out = {
        "schema_version": store.get("schema_version", 1),
        "generated_utc": checked_at,
        "stats": merged_stats,
        "api_attempts": merged_attempts,
        "rejection_reasons": merged_rejections_map,
        "rejected_items": merged_rejected_items,
        "papers": all_papers,
    }

    with open(VERIFIED_JSON, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    with open(VERIFIED_NDJSON, "w", encoding="utf-8") as fh:
        for p in all_papers:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("scout_wave1_enrich: added %d new verified papers (total=%d)" % (
        len(unique_new), len(all_papers)
    ))
    print("  new by line: %s" % json.dumps(new_by_line))
    print("  new by source: %s" % json.dumps(new_by_source))
    print("  new by year: %s" % json.dumps(new_by_year))
    print("  run api_attempts: %s" % json.dumps(stats["api_attempts"]))
    print("  run rejection_reasons: %s" % json.dumps(stats["rejection_reasons"]))
    print("wrote %s" % VERIFIED_JSON)
    print("wrote %s" % VERIFIED_NDJSON)
    return 0


if __name__ == "__main__":
    sys.exit(main())
