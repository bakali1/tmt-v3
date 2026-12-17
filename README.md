# tmt3

Clean-room successor repo for the TMT continual-learning system.

Current scope: **Phase 0** of the unified plan
(`/home/baku/.opencode/plan/TMT-UNIFIED-PLAN.md` §8) — spine, ported
instruments (CE ruler, CL ruler, order-8 n-gram, retrieval-recall ruler,
checkpoint hub), contamination guard, embedder lock, SM75 kernel
microbenchmark. No model training happens here yet; no claims are made yet.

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
