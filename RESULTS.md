# RESULTS (append-only)

One row per decision. Numeric artefacts are JSON under `results/` (gitignored);
this file records the verdict and points at the artefact. Never edit or delete
a past row; supersede it with a new row.

| date | phase | decision | verdict | evidence |
|---|---|---|---|---|
| YYYY-MM-DD | 0 | example-decision | PASS / NULL / FAIL | results/example.json |
