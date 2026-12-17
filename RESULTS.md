# RESULTS (append-only)

One row per decision. Numeric artefacts are JSON under `results/` (gitignored);
this file records the verdict and points at the artefact. Never edit or delete
a past row; supersede it with a new row.

| date | phase | decision | verdict | evidence |
|---|---|---|---|---|
| YYYY-MM-DD | 0 | example-decision | PASS / NULL / FAIL | results/example.json |
| 2026-12-17 | 0 | bench_kernel FLA wiring + sm75 verdict path | FIXED | FLA defaults to 1/sqrt(d) score scaling while the bench reference is unscaled: T4 parity 0.888 -> 5.61e-04 with scale=1.0; flip_verdict now decides when sm75 is available; 2 new gates fail on the pre-fix code |
| 2026-12-17 | 0 | Kernel gate on a real T4 (SM75, FP16) | FLIP | FLA chunkwise delta 330,638.0 tok/s vs SDPA window 1,124,200.6 tok/s = 3.4x > 2x trigger -> D1 flips to windowed transformer, delta becomes a sequential-only arm; results/kernel_bench_t4.json; ADR-0019 addendum |
| 2026-12-17 | 0 | Phase 0 swarm review (read-only) | PASS-WITH-NOTES | Pre-fix gates spot-checked (W2, W4, W5, W6) all genuinely fail; make gates re-run green in 46 s (128 passed, 4 skipped); no corpora/weights/secrets tracked; ADR provenance honest (D5 arithmetic and n-gram deviations recorded); minor ownership deviations (W6 edited .gitignore, W8 added tools/check_adr_index.py), no collisions |
| 2026-12-17 | 0 | spine: repo skeleton, frozen interfaces, smoke gate | DONE | commit 49672d6; tests/test_smoke.py |
| 2026-12-17 | 0 | config + run_card schema, §11 arithmetic checksum | PASS (36 tests) | tests/test_config.py; configs/example.yaml |
| 2026-12-17 | 0 | formats: life-log slot records + expert packages | PASS (19 tests) | tests/test_formats.py |
| 2026-12-17 | 0 | rulers: CE + order-8 n-gram + retrieval recall@k | PASS (25 tests) | tests/test_ce_ruler.py; tests/test_retrieval.py |
| 2026-12-17 | 0 | CL ruler: ACQUIRE / RETAIN x3 / NO-REGRESSION + controls | PASS (22 tests) | tests/test_cl_ruler.py |
| 2026-12-17 | 0 | checkpoint hub: content-addressed push/pull, resume determinism | PASS (12 tests) | tests/test_checkpoint_hub.py |
| 2026-12-17 | 0 | contamination guard + secrets audit | PASS (5 tests; secrets audit clean) | tests/test_contamination.py; tools/check_secrets.sh |
| 2026-12-17 | 0 | kernel bench: chunkwise delta vs sequential delta vs SDPA window | PENDING(T4) - CPU proxy chunkwise 102710.4 vs window 65138.8 tok/s, parity within 1e-4; FLA module absent offline | results/kernel_bench.json; ADR-0019 addendum |
| 2026-12-17 | 0 | hardware probe: MX150 variant + precision profile | MX150 PASS (mx150-4gb pinned, 4096 MiB); T4 PENDING | results/hardware_profile.json |
| 2026-12-17 | 0 | embedder lock: license, max_seq_length, <=128 wordpieces, latency | PENDING - no offline MiniLM copy; license/max_seq_length UNVERIFIED-OFFLINE | tools/check_embedder.py; tests/test_bench_kernel.py |
| 2026-12-17 | 0 | ADR seed for §0 decisions, §3 principles and D1-D9 | PASS (27 ADRs; index self-check OK) | docs/adr/ |
| 2026-12-17 | 0 | Phase 0 exit: integrated suite + corrupted-checkpoint demo | PASS (CPU gates: 128 passed, 4 skipped, 42-45 s); PENDING: T4 kernel, embedder lock | docs/phase0-exit-report.md |
