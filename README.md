# tmt3

Clean-room successor repo for the TMT continual-learning system.

Current scope: **Phase 0-3 locked base, the active Phase 4a/4b
continual-learning lines, and opt-in Phase 5 preparation**. Phase 0 built the
spine and the ported instruments (CE ruler, CL ruler, order-8 n-gram,
retrieval-recall ruler, checkpoint hub), contamination guard, embedder lock
and SM75 kernel microbenchmark. Phase 2 locked the window substrate and Phase 3
trained and froze the 500M-token window base
(`phase3-window-final-step061035`). Phase 4a (single-adapter CL) and Phase 4b
(Adapter-MoE) are the active lines; Phase 5 preparation (disjoint CE ruler v3
and K=8 sequential-task contracts) is merged behind opt-in flags
(`docs/phase5_k8_v3_design.md`, `docs/phase5_overhead_and_scaling_plan.md`).
Per-phase verdicts and measured numbers live in `RESULTS.md`; decisions are
recorded in `docs/adr/`.

## Layout

```
configs/        one config per run
src/tmt3/
  config.py     config + run_card schema
  checkpoint_hub.py
  eval/         CE ruler, n-gram, CL ruler, retrieval-recall ruler
  data/         contamination guard
  formats/      life-log slot records, expert packages
  core/ store/ experts/ consolidate/ train/ serve/
tests/          parity + ruler gates (each proven to fail pre-fix)
tools/          kernel bench, hardware probe, secret audit
docs/adr/       dated decision records
data/           gitignored; fetch scripts + manifests only
```

## Gates

```bash
make gates          # CPU gate suite, must stay under 10 minutes
make bench-kernel   # SM75 kernel microbenchmark (GPU; CPU proxy always runs)
make probe-hardware # MX150/T4 probe + embedder lock
```

Rules of this repo: no corpora, weights, or secrets in git, ever. Every
worker ships a gate that fails before its change and passes after. UNMEASURED
is not PASS.
