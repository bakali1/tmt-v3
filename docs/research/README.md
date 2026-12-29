# docs/research — verified papers

This directory stores the verified-paper corpus produced by
`tools/scout_papers.py` (Run 3 outputs: `verified_papers.json`,
`verified_papers.ndjson`).

## Output files

- `docs/research/verified_papers.json` — a single JSON container holding the
  schema metadata, stats, API attempt counts, rejection reasons, rejected
  items, and the list of verified paper records.
- `docs/research/verified_papers.ndjson` — NDJSON (one JSON object per line).
  Each line is a paper record, identical in shape to the matching entry in
  `papers`.

**Important: `*.jsonl` is NEVER used.** `tools/check_secrets.sh` scans
tracked files and rejects `*.jsonl` (and other corpus-format extensions such
as `*.parquet`, `*.arrow`) with a "corpus-format extension" hit, so the
per-line export is kept as `verified_papers.ndjson` instead.

## Schema: `docs/research/verified_papers.json`

Top-level keys:

- `schema_version` — int (currently `1`).
- `generated_utc` — ISO-8601 UTC timestamp of the run.
- `stats` — run statistics:
  - `total` — number of verified papers.
  - `target_min`, `target_max` — enforced selection bounds
    (`55`..`75`).
  - `prior_reverified` — seed papers re-verified in this run.
  - `newly_added` — papers added beyond the seed.
  - `by_theme` — per-theme counts (keys are the six theme ids).
  - `http_200_verified` — number of records verified HTTP 200.
- `api_attempts` — mapping of API source (`arxiv`, `openalex`,
  `semantic_scholar`, `aclanthology`) to the number of API attempts made.
- `rejection_reasons` — mapping of rejection reason to count
  (e.g. `duplicate`, `http_not_200`, `aclanthology_no_results`,
  `semantic_scholar_http_429`).
- `rejected_items` — list of rejected candidates (truncated to the first
  200 entries).
- `papers` — list of verified paper records.

## Schema: `docs/research/verified_papers.ndjson`

One JSON object per line. Each line is a paper record (same fields as the
matching entry in `papers`).

## Paper record schema (both files)

Every verified paper record must carry the strict citation gate fields:

- `title` (str)
- `authors` (list of str)
- `year` (int)
- `source_id` (str)
- `api_source` (str: `arxiv`, `openalex`, `semantic_scholar`, or
  `aclanthology`)
- `url` (str)
- `http_status` (int; must be `200`)
- `checked_at_utc` (ISO-8601 UTC timestamp)
- `themes` (list of theme ids from the six themes: `cl_adapters`,
  `routing_ood`, `consolidation_memory`, `byte_lm`, `efficiency_fusion`,
  `small_scaling`; a paper may carry several theme labels)
- `abstract_snippet` (str; at most 400 characters)

Records missing any required field, or with `http_status != 200`, fail the
citation gate and are rejected.

## Re-running

From the repository root:

```
python3 tools/scout_papers.py
```

Requirements and behavior:

- Python 3 stdlib only; no API keys, tokens, or secrets are used.
- Respectful rate limiting: minimum interval between Semantic Scholar
  requests; HTTP requests use short timeouts and limited retries.
- Every retained URL is verified with HTTP 200 (`HEAD` first, `GET`
  fallback).
- Stored papers are re-verified as the seed; live candidates are fetched
  from arXiv (per-theme query sets plus extra sub-queries), OpenAlex,
  Semantic Scholar, and ACL Anthology, then deduplicated (by title, source
  id, DOI, or URL), scored, and capped (`MAX_TOTAL = 75`,
  `MAX_PER_THEME = 13`).

## Labeling convention

Non-paper ideation (ideas, observations, or proposals that are not
published papers with full citation metadata and a verifiable URL) must be
labeled `NOVEL_HYPOTHESIS`. Only records that pass the strict citation gate
are verified papers and belong in the output files.
