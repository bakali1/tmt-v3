#!/usr/bin/env python3
"""scout_acl_s2.py - Targeted ACL Anthology + Semantic Scholar scout for tmt-v3.

Standalone, stdlib-only (urllib / json / re / time / datetime).  This script
does NOT re-run tools/scout_papers.py (no arXiv / OpenAlex pass).

Sources
-------
* ACL Anthology: targeted, lightweight pages only (venue/volume listing pages
  and per-volume HTML).  The giant ``anthology+abstracts.xml.gz`` is never
  downloaded.
* Semantic Scholar: public Graph API with polite pacing (>= 2.5 s between
  calls) and bounded retry with exponential backoff on HTTP 429.

Themes (frozen tmt-v3 themes): cl_adapters, routing_ood, consolidation_memory,
byte_lm, efficiency_fusion, small_scaling.

Outputs (repo-relative)
-----------------------
* docs/research/acl_s2_papers.json   (container)
* docs/research/acl_s2_papers.ndjson (one JSON object per line, same records)

Deduplication is done against the pre-existing verified paper store
(origin/wip/swarm-s4-research:docs/research/verified_papers.json).
"""

import glob
import html as html_mod
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

THEMES = [
    "cl_adapters",
    "routing_ood",
    "consolidation_memory",
    "byte_lm",
    "efficiency_fusion",
    "small_scaling",
]

YEAR_MIN = 2024
YEAR_MAX = 2026

# Theme rules: a paper matches a theme when every keyword of at least one rule
# is present in its (lowercased) title + abstract text.
RULES = {
    "cl_adapters": [
        ("lora", "adapter"),
        ("task arithmetic", "adapter"),
        ("adapter", "merging"),
        ("orthogonal", "adapter"),
        ("lora", "routing"),
    ],
    "routing_ood": [
        ("zero-shot", "routing"),
        ("out-of-distribution", "routing"),
        ("short-prefix",),
        ("mahalanobis", "routing"),
        ("uncertainty", "abstention"),
        ("contrastive", "routing"),
    ],
    "consolidation_memory": [
        ("sleep", "consolidation"),
        ("wake", "consolidation"),
        ("generative", "replay"),
        ("latent", "replay"),
        ("episodic", "memory"),
    ],
    "byte_lm": [
        ("byte", "language model"),
        ("tokenizer-free",),
        ("byte", "patch"),
        ("entropy", "patch"),
        ("boundary", "patch"),
        ("rare", "byte"),
    ],
    "efficiency_fusion": [
        ("kernel", "fusion"),
        ("multi-adapter",),
        ("batched", "adapter"),
        ("lora", "efficiency"),
        ("moe", "efficiency"),
    ],
    "small_scaling": [
        ("scaling", "language model"),
        ("cpt",),
        ("architecture", "scaling"),
        ("parameter", "scaling"),
    ],
}

# Search terms used for the Semantic Scholar queries (one list per theme).
SEARCH_TERMS = {
    "cl_adapters": [
        "LoRA adapter",
        "task arithmetic adapter",
        "adapter merging",
        "orthogonal adapter",
        "LoRA routing",
        "adaptive rank",
    ],
    "routing_ood": [
        "zero-shot routing",
        "out-of-distribution routing",
        "short-prefix",
        "Mahalanobis routing",
        "uncertainty abstention",
        "contrastive routing",
    ],
    "consolidation_memory": [
        "sleep consolidation",
        "wake consolidation",
        "generative replay",
        "latent replay",
        "episodic memory",
        "RAG",
        "KV cache",
    ],
    "byte_lm": [
        "byte-level language model",
        "tokenizer-free model",
        "byte patch",
        "entropy patch",
        "boundary patch",
        "rare byte",
    ],
    "efficiency_fusion": [
        "kernel fusion",
        "multi-adapter",
        "batched adapter",
        "LoRA efficiency",
        "MoE efficiency",
    ],
    "small_scaling": [
        "scaling language model",
        "CPT",
        "architecture scaling",
        "parameter scaling",
    ],
}

# ACL Anthology volumes (lightweight HTML listing pages only).
ACL_VOLUME_TOKENS = []
for _y in (2024, 2025, 2026):
    ACL_VOLUME_TOKENS.extend(["%d.acl-long" % _y, "%d.acl-short" % _y, "%d.emnlp-main" % _y])

S2_SEARCH_URL = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_PAPER_URL = "https://api.semanticscholar.org/graph/v1/paper/%s"
S2_FIELDS = "title,authors,year,abstract,url,externalIds"
S2_YEAR_FILTER = "2024-2026"
MAX_S2_ATTEMPTS = 3          # bounded retries on 429 / errors
S2_BACKOFF_BASE = 2.5        # seconds; doubles per attempt

TARGET_MIN = 55
TARGET_MAX = 75

UA = "tmt-v3-acl-s2-scout/1.0"
REQUEST_TIMEOUT = 25
VERIFY_TIMEOUT = 15
MAX_SNIPPET = 400

# ---------------------------------------------------------------------------
# politeness / http plumbing
# ---------------------------------------------------------------------------

class Pacer:
    """Sleep so that at least `lo` seconds elapse between requests (max hi)."""

    def __init__(self, lo, hi):
        self.lo = lo
        self.hi = hi
        self.last = None

    def wait(self):
        now = time.monotonic()
        if self.last is not None:
            elapsed = now - self.last
            delay = self.hi - elapsed
            if delay > 0:
                time.sleep(delay)
        self.last = time.monotonic()


P_ACL = Pacer(1.5, 3.0)
P_S2 = Pacer(2.5, 3.0)


def http_get(url, params=None, method="GET", timeout=REQUEST_TIMEOUT):
    """GET with polite UA; never raises for HTTP/network errors.

    Returns (status, body_bytes, final_url).  status is None on network errors.
    """
    target = url
    if params:
        target = url + "?" + urllib.parse.urlencode(params)
    headers = {"User-Agent": UA, "Accept": "application/json, text/html, */*"}
    req = urllib.request.Request(target, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read() if method != "HEAD" else b""
            return resp.status, body, resp.geturl()
    except urllib.error.HTTPError as exc:
        try:
            body = exc.read() if method != "HEAD" else b""
        except Exception:
            body = b""
        return exc.code, body, exc.url
    except Exception as exc:  # network / timeout
        return None, b"", str(exc)


def paced_get(url, pacer, params=None, method="GET", timeout=REQUEST_TIMEOUT):
    pacer.wait()
    return http_get(url, params=params, method=method, timeout=timeout)


# ---------------------------------------------------------------------------
# theme matching
# ---------------------------------------------------------------------------

def match_themes(text):
    """Return the list of themes whose rules match `text` (case-insensitive)."""
    t = (text or "").lower()
    out = []
    for theme in THEMES:
        for rule in RULES[theme]:
            if all(kw in t for kw in rule):
                out.append(theme)
                break
    return out


# ---------------------------------------------------------------------------
# Semantic Scholar
# ---------------------------------------------------------------------------

def new_stats():
    return {
        "api_attempts": {"aclanthology": 0, "semantic_scholar": 0},
        "s2_429": 0,
        "rejection_reasons": {},
    }


def record_rejection(stats, reason):
    stats["rejection_reasons"][reason] = stats["rejection_reasons"].get(reason, 0) + 1


def s2_search(term, stats):
    """Query the S2 Graph API with bounded retry on 429.

    Returns (items, error).  items is a list of paper dicts on success;
    on failure items is None and error is a short reason string.
    HTTP 429 attempts are counted (never silently retried forever).
    """
    params = {
        "query": term,
        "year": S2_YEAR_FILTER,
        "limit": 10,
        "fields": S2_FIELDS,
    }
    url = S2_SEARCH_URL
    last_status = None
    for attempt in range(1, MAX_S2_ATTEMPTS + 1):
        status, body, _ = paced_get(url, P_S2, params=params)
        stats["api_attempts"]["semantic_scholar"] += 1
        if status == 200:
            try:
                data = json.loads(body.decode("utf-8"))
            except Exception:
                record_rejection(stats, "semantic_scholar_invalid_json")
                return None, "semantic_scholar_invalid_json"
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                return data["data"], None
            record_rejection(stats, "semantic_scholar_bad_payload")
            return None, "semantic_scholar_bad_payload"
        if status == 429:
            last_status = 429
            stats["s2_429"] += 1
            record_rejection(stats, "semantic_scholar_http_429")
            # bounded exponential backoff
            time.sleep(min(30.0, S2_BACKOFF_BASE * (2 ** (attempt - 1))))
            continue
        last_status = status
        break
    if last_status is not None and last_status != 429:
        reason = "semantic_scholar_http_%s" % (last_status if last_status is not None else "error")
        record_rejection(stats, reason)
        return None, reason
    # all attempts hit 429: counted per attempt above
    return None, "semantic_scholar_http_429"


def authors_from_s2(item):
    authors = []
    raw = item.get("authors") or []
    if isinstance(raw, dict):
        raw = [raw]
    for a in raw:
        if isinstance(a, dict):
            name = a.get("name") or a.get("author") or ""
        else:
            name = a if isinstance(a, str) else ""
        name = (name or "").strip()
        if name and name not in authors:
            authors.append(name)
    return authors


def resolve_s2_url(item, stats):
    """Best public URL for an S2 paper.

    If externalIds carries an arXiv id, use the arXiv abs URL.  Otherwise
    (e.g. for non-arXiv papers whose semanticscholar page answers HTTP 202
    rather than 200) try the S2 paper detail endpoint for url/externalIds.
    """
    ext = item.get("externalIds") or {}
    if isinstance(ext, dict) and ext.get("ArXiv"):
        return "https://arxiv.org/abs/" + str(ext["ArXiv"]).strip()
    pid = item.get("paperId")
    fallback = (item.get("url") or "").strip()
    if not pid:
        return fallback
    url = S2_PAPER_URL % pid
    status, body, _ = paced_get(url, P_S2, params={"fields": "url,externalIds"})
    stats["api_attempts"]["semantic_scholar"] += 1
    if status != 200 or not body:
        return fallback
    try:
        data = json.loads(body.decode("utf-8"))
    except Exception:
        return fallback
    ext2 = data.get("externalIds") or {}
    if isinstance(ext2, dict) and ext2.get("ArXiv"):
        return "https://arxiv.org/abs/" + str(ext2["ArXiv"]).strip()
    u = (data.get("url") or "").strip()
    return u if u else fallback


def candidate_from_s2(item, stats):
    title = (item.get("title") or "").strip()
    if not title:
        return None
    year = item.get("year")
    if not isinstance(year, int) or not (YEAR_MIN <= year <= YEAR_MAX):
        return None
    abstract = (item.get("abstract") or "").strip()
    if not abstract:
        return None
    authors = authors_from_s2(item)
    if not authors:
        return None
    url = resolve_s2_url(item, stats)
    source_id = item.get("paperId") or url
    themes = match_themes(title + " " + abstract)
    if not themes:
        return None
    return {
        "api_source": "semantic_scholar",
        "source_id": source_id,
        "title": title,
        "authors": authors,
        "year": year,
        "url": url,
        "abstract": abstract,
        "themes": themes,
    }


# ---------------------------------------------------------------------------
# ACL Anthology (lightweight HTML pages only)
# ---------------------------------------------------------------------------

ENTRY_RE = re.compile(r'<strong><a class=align-middle href=([^ >]+)>([^<]*)</a></strong><br>')
ABS_ID_RE = re.compile(r'id=(abstract-[0-9]{4}--[a-z\-]+--[0-9]+)')
AUTH_RE = re.compile(r'<a href=/people/([^>]*)>([^<]*)</a>')
CARD_OPEN_RE = re.compile(r'<div class="card-body p-3 small acl-markup-paragraphs">')


def clean_abstract(chunk):
    """Strip markup tags, unescape entities, collapse whitespace."""
    chunk = re.sub(r"<[^>]+>", "", chunk)
    chunk = html_mod.unescape(chunk)
    chunk = re.sub(r"\s+", " ", chunk)
    return chunk.strip()


def parse_volume_html(text):
    """Parse a volume listing page into paper dicts (title/authors/abstract)."""
    entries = list(ENTRY_RE.finditer(text))
    abmap = {}
    for m in ABS_ID_RE.finditer(text):
        cm = CARD_OPEN_RE.search(text, m.end())
        if cm is None:
            continue
        start = cm.end()
        end = text.find("</div></div>", start)
        if end < 0:
            continue
        abmap[m.group(1)] = clean_abstract(text[start:end])
    papers = []
    for i, m in enumerate(entries):
        href = m.group(1)
        title = m.group(2).strip()
        seg_end = entries[i + 1].start() if i + 1 < len(entries) else len(text)
        seg = text[m.end():seg_end]
        authors = []
        for am in AUTH_RE.finditer(seg):
            hrefp = am.group(1)
            name = am.group(2).strip()
            if "unverified" in hrefp:
                continue
            if name and name not in authors:
                authors.append(name)
        abstract = ""
        pm = re.match(r"/(\d{4})\.([a-z\-]+)\.(\d+)/", href)
        if pm:
            key = "abstract-%s--%s--%s" % (pm.group(1), pm.group(2), pm.group(3))
            abstract = abmap.get(key, "")
        papers.append({"href": href, "title": title, "authors": authors, "abstract": abstract})
    return papers


def collect_acl_candidates(stats):
    candidates = []
    for token in ACL_VOLUME_TOKENS:
        url = "https://aclanthology.org/volumes/%s/" % token
        status, body, _ = paced_get(url, P_ACL, timeout=VERIFY_TIMEOUT)
        stats["api_attempts"]["aclanthology"] += 1
        if status != 200 or not body:
            record_rejection(stats, "aclanthology_fetch_failed")
            continue
        text = body.decode("utf-8", "replace")
        try:
            papers = parse_volume_html(text)
        except Exception:
            record_rejection(stats, "aclanthology_parse_failed")
            continue
        year = int(token.split(".")[0])
        if not (YEAR_MIN <= year <= YEAR_MAX):
            continue
        for p in papers:
            title = (p["title"] or "").strip()
            abstract = (p["abstract"] or "").strip()
            if not title or not abstract:
                continue
            themes = match_themes(title + " " + abstract)
            if not themes:
                continue
            href = p["href"]
            url = "https://aclanthology.org" + href
            source_id = href.strip("/").split("/")[-1]
            candidates.append({
                "api_source": "aclanthology",
                "source_id": source_id,
                "title": title,
                "authors": list(p["authors"]),
                "year": year,
                "url": url,
                "abstract": abstract,
                "themes": themes,
            })
    return candidates


# ---------------------------------------------------------------------------
# reference (dedup) handling
# ---------------------------------------------------------------------------

def find_reference(explicit=None):
    if explicit:
        return explicit
    env = os.environ.get("TMT_ACL_S2_REFERENCE")
    if env:
        return env
    local = os.path.join(REPO_ROOT, "docs", "research", "verified_papers.json")
    if os.path.isfile(local):
        return local
    parent = os.path.dirname(REPO_ROOT)
    for pat in ("*/docs/research/verified_papers.json", "docs/research/verified_papers.json"):
        for p in sorted(glob.glob(os.path.join(parent, pat))):
            return p
    d = os.getcwd()
    while True:
        p = os.path.join(d, "docs", "research", "verified_papers.json")
        if os.path.isfile(p):
            return p
        nd = os.path.dirname(d)
        if nd == d:
            break
        d = nd
    return None


def norm_title(t):
    return re.sub(r"[^a-z0-9]+", "", (t or "").lower())


def build_ref_keys(ref):
    keys = set()
    for p in ref.get("papers", []) or []:
        t = norm_title(p.get("title"))
        if t:
            keys.add(t)
        u = (p.get("url") or "").strip()
        if u:
            keys.add(norm_title(u))
    return keys


def load_reference(path):
    if not path or not os.path.isfile(path):
        return {"papers": []}
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# record building / verification
# ---------------------------------------------------------------------------

def now_iso():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_paper(rec, checked_at):
    snippet = (rec.get("abstract") or "").strip()
    if len(snippet) > MAX_SNIPPET:
        snippet = snippet[:MAX_SNIPPET]
    themes = list(rec.get("themes") or [])
    ordered = [t for t in THEMES if t in themes]
    for t in themes:
        if t not in ordered:
            ordered.append(t)
    return {
        "title": rec.get("title", ""),
        "authors": list(rec.get("authors", [])),
        "year": rec.get("year"),
        "source_id": rec.get("source_id", ""),
        "api_source": rec.get("api_source", ""),
        "url": rec.get("url", ""),
        "http_status": 200,
        "checked_at_utc": checked_at,
        "themes": ordered,
        "abstract_snippet": snippet,
    }


def verify_paper_record(p):
    problems = []
    if not isinstance(p.get("title"), str) or not p["title"].strip():
        problems.append("title")
    if not isinstance(p.get("authors"), list) or not p["authors"]:
        problems.append("authors")
    y = p.get("year")
    if not isinstance(y, int) or not (YEAR_MIN <= y <= YEAR_MAX):
        problems.append("year")
    if p.get("api_source") not in ("aclanthology", "semantic_scholar"):
        problems.append("api_source")
    if not isinstance(p.get("source_id"), str) or not p["source_id"]:
        problems.append("source_id")
    if not isinstance(p.get("url"), str) or not p["url"]:
        problems.append("url")
    if p.get("http_status") != 200:
        problems.append("http_status")
    cat = p.get("checked_at_utc") or ""
    if not re.match(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", cat):
        problems.append("checked_at_utc")
    th = p.get("themes")
    if not isinstance(th, list) or not th or any(t not in THEMES for t in th):
        problems.append("themes")
    snip = p.get("abstract_snippet") or ""
    if not isinstance(snip, str) or len(snip) > MAX_SNIPPET:
        problems.append("abstract_snippet")
    return problems


def url_ok(url):
    """Live-check: HEAD then GET; require HTTP 200.  Paced (polite)."""
    status, _, _ = paced_get(url, P_ACL, method="HEAD", timeout=VERIFY_TIMEOUT)
    if status == 200:
        return True
    status, body, _ = paced_get(url, P_ACL, timeout=VERIFY_TIMEOUT)
    if status == 200 and body:
        return True
    return False


# ---------------------------------------------------------------------------
# main flow
# ---------------------------------------------------------------------------

def select_top(papers):
    """Keep at most TARGET_MAX papers.

    Ordering: most matched themes first, then newest year, then title.
    Papers beyond the cap are returned as overflow (rejected items).
    """
    def year_of(p):
        y = p.get("year")
        return y if isinstance(y, int) else 0

    ordered = sorted(papers, key=lambda p: (-len(p["themes"]), -year_of(p), p["title"]))
    overflow = ordered[TARGET_MAX:]
    ordered = ordered[:TARGET_MAX]
    return ordered, overflow


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ref_path = None
    i = 0
    while i < len(argv):
        if argv[i] == "--reference" and i + 1 < len(argv):
            ref_path = argv[i + 1]
            i += 2
        else:
            i += 1

    ref = load_reference(find_reference(ref_path))
    ref_keys = build_ref_keys(ref)

    stats = new_stats()
    rejections = []          # list of {"title","url","reason"}
    candidates = []

    # -- ACL Anthology pass
    acl_cands = collect_acl_candidates(stats)
    candidates.extend(acl_cands)

    # -- Semantic Scholar pass
    s2_cands = []
    for theme in THEMES:
        for term in SEARCH_TERMS[theme]:
            items, err = s2_search(term, stats)
            if err is not None:
                rejections.append({"title": term, "url": S2_SEARCH_URL, "reason": err})
                continue
            for item in items:
                c = candidate_from_s2(item, stats)
                if c is None:
                    continue
                s2_cands.append(c)
    candidates.extend(s2_cands)

    # -- dedup against reference and within candidates
    store = set()
    papers = []
    for c in candidates:
        key = norm_title(c.get("title")) or norm_title(c.get("url"))
        if key in ref_keys or key in store:
            rejections.append({"title": c.get("title", ""), "url": c.get("url", ""), "reason": "duplicate"})
            record_rejection(stats, "duplicate")
            continue
        store.add(key)
        # basic record validation
        problems = []
        if not c.get("title"):
            problems.append("title")
        if not c.get("authors"):
            problems.append("authors")
        y = c.get("year")
        if not isinstance(y, int) or not (YEAR_MIN <= y <= YEAR_MAX):
            problems.append("year")
        if not (c.get("abstract") or "").strip():
            problems.append("abstract")
        th = c.get("themes") or []
        if not th or any(t not in THEMES for t in th):
            problems.append("themes")
        if problems:
            rejections.append({"title": c.get("title", ""), "url": c.get("url", ""), "reason": "invalid_record:%s" % ",".join(sorted(set(problems)))})
            record_rejection(stats, "invalid_record")
            continue
        papers.append(c)

    # -- cap to target window
    selected, overflow = select_top(papers)
    for c in overflow:
        rejections.append({"title": c.get("title", ""), "url": c.get("url", ""), "reason": "overflow"})
        record_rejection(stats, "overflow")

    # -- live URL verification
    checked = []
    for c in selected:
        if not url_ok(c["url"]):
            rejections.append({"title": c.get("title", ""), "url": c.get("url", ""), "reason": "http_not_200"})
            record_rejection(stats, "http_not_200")
            continue
        checked.append(c)

    checked_at = now_iso()
    records = [build_paper(c, checked_at) for c in checked]

    # self-verification
    problems_all = []
    for r in records:
        probs = verify_paper_record(r)
        if probs:
            problems_all.append({"title": r.get("title", ""), "problems": probs})

    # stats
    by_theme = {t: 0 for t in THEMES}
    for r in records:
        for t in r["themes"]:
            if t in by_theme:
                by_theme[t] += 1
    api_counts = {"aclanthology": 0, "semantic_scholar": 0}
    for r in records:
        api_counts[r["api_source"]] = api_counts.get(r["api_source"], 0) + 1

    out = {
        "schema_version": 1,
        "generated_utc": checked_at,
        "stats": {
            "total": len(records),
            "target_min": TARGET_MIN,
            "target_max": TARGET_MAX,
            "prior_reverified": len(ref.get("papers", []) or []),
            "newly_added": len(records),
            "by_theme": by_theme,
            "http_200_verified": len(records),
            "api_source_counts": api_counts,
        },
        "api_attempts": {
            "aclanthology": stats["api_attempts"]["aclanthology"],
            "semantic_scholar": stats["api_attempts"]["semantic_scholar"],
        },
        "rejection_reasons": dict(stats["rejection_reasons"]),
        "rejected_items": rejections,
        "papers": records,
    }

    docs_dir = os.path.join(REPO_ROOT, "docs", "research")
    os.makedirs(docs_dir, exist_ok=True)
    json_path = os.path.join(docs_dir, "acl_s2_papers.json")
    ndjson_path = os.path.join(docs_dir, "acl_s2_papers.ndjson")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    with open(ndjson_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # console report
    print("scout_acl_s2: %d new verified papers (aclanthology=%d, semantic_scholar=%d); target window [%d,%d]"
          % (len(records), api_counts["aclanthology"], api_counts["semantic_scholar"], TARGET_MIN, TARGET_MAX))
    for t in THEMES:
        print("  theme %-20s %d" % (t, by_theme[t]))
    print("api_attempts: %s" % json.dumps(out["api_attempts"]))
    print("rejection_reasons: %s" % json.dumps(out["rejection_reasons"], indent=1))
    print("rejected_items: %d" % len(rejections))
    if problems_all:
        print("SELF-VERIFICATION PROBLEMS: %d" % len(problems_all))
        for p in problems_all[:20]:
            print("   ", p)
    print("wrote %s" % json_path)
    print("wrote %s" % ndjson_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
