# Phase 0 Exit Report

- **Date:** 2026-12-17
- **Plan:** `TMT-UNIFIED-PLAN.md` §8 Phase 0; swarm plan §7 exit checklist
- **Repo:** `tmt3`, integration base `a66bb01` (all Wave 1/2 worker output); this
  report and the RESULTS rows are committed in the Phase 0 exit commit.
- **Scope discipline:** Phase 0 only. No corpus pinning/fetching/decontamination
  (a Phase 3 prerequisite), no GPU spend beyond the kernel bench, no Phase 1+ work.

## 1. Gate summary - `make gates`

Command: `make gates` (= `.venv/bin/python -m pytest -q`). The suite runs on CPU.

**Wall time: 42-45 s** across runs (final verification run: 45 s wall clock). The
cap is 10 minutes. (`pyproject.toml` sets `addopts = "-q"` and the Makefile adds
another `-q`, so `make gates` prints no summary line; the counts below come from
the identical run with `-o addopts=`.)

Without `TMT_TORCH_SITE` (torch not importable; final run):

```
128 passed, 4 skipped in 41.95s
```

With `TMT_TORCH_SITE` pointing at the offline torch site-packages (final run):

```
131 passed, 1 skipped in 45.49s
```

(Earlier runs in the same session: 44.38 s and 46.58 s - normal run-to-run noise.)

Skips: without torch, the three torch kernel arms
(`tests/test_bench_kernel.py`) plus the embedder tokenizer test (no offline
all-MiniLM copy); with torch, only the embedder test. Nothing failed in either run.

## 2. Deliverables 1-7 (unified plan §8 Phase 0)

| # | Deliverable | Status | Evidence |
|---|---|---|---|
| 1 | Repo + gitignore/secrets discipline; MX150 variant confirmed on-machine and profile pinned | **PASS** (MX150); **PENDING** for T4 | `results/hardware_profile.json`; `mx150-4gb` pinned (4096 MiB); no local GPU, T4 command recorded |
| 2 | Config + `run_card.json` schema (git SHA, hashes, seed, bpb±SE, CL scores, tok/s, p50/p99, hardware) + §11 checksum | **PASS** | `configs/example.yaml`, `tests/test_config.py` (36 tests) |
| 3 | Ported CE ruler, CL ruler, n-gram, retrieval-recall ruler, checkpoint hub; zero committed corpus lines | **PASS** | `tests/test_ce_ruler.py`, `test_cl_ruler.py`, `test_retrieval.py`, `test_checkpoint_hub.py`; `git ls-files data/` is empty |
| 4 | Embedder lock: license + `max_seq_length` verified, MX150 latency measured, ≤128 wordpieces enforced | **PENDING** | No offline all-MiniLM copy on this machine or the MX150 machine → license/`max_seq_length` **UNVERIFIED-OFFLINE**; latency unmeasurable; ≤128 enforcement is implemented and gated by tests |
| 5 | Contamination guard (overlap checker only) | **PASS** | `tests/test_contamination.py` (5 tests); corpus pinning/decontamination explicitly not done (Phase 3 prerequisite) |
| 6 | SM75 kernel microbenchmark (hard gate) | **PENDING(T4)** - recorded | `results/kernel_bench.json`; CPU proxy numbers + parity below; FLA Triton arm not runnable offline |
| 7 | ADR folder seeded for §0-§3 | **PASS** | 27 ADRs + index; `python tools/check_adr_index.py` → `check_adr_index: OK` |

## 3. Hardware profile

- **This machine:** no local GPU; CPU `x86_64`, Python 3.14.10, FP32 CPU profile
  (rulers, gates, store index, data prep, BM25).
- **MX150 (over ssh, `ssh -o BatchMode=yes mx150`): CONFIRMED ON-MACHINE** -
  `NVIDIA GeForce MX150`, 4096 MiB, driver 580.178.04, compute capability 6.1
  (Pascal GP108). Profile **`mx150-4gb` pinned** (rule: ≥3000 MiB → 4 GB, else the
  2 GB fallback). Precision: FP32 inference (no tensor cores; FP16 crippled).
- **T4 (sm75): PENDING** - no T4/sm75 GPU is reachable in this environment.
  Exact command:
  `ssh <t4-host> 'nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader'`

## 4. Embedder lock status

Target: `sentence-transformers/all-MiniLM-L6-v2` (22M, 384-d).

- **Offline copy:** none found (`$TMT_EMBEDDER_DIR` unset; no HF/sentence-transformers
  cache hits; nothing on the MX150 machine either).
- **License: UNVERIFIED-OFFLINE.** Upstream model card states Apache-2.0, but no
  snapshot metadata exists offline to verify it; `check_embedder.py` records
  `known_upstream: Apache-2.0` without claiming verification.
- **max_seq_length: UNVERIFIED-OFFLINE.** No `sentence_bert_config.json` in any
  offline copy. The plan's arithmetic uses the 256-wordpiece truncation limit
  (trained at 128); this must be re-checked against a real snapshot.
- **≤128 wordpiece cap:** implemented (`enforce_max_wordpieces`) and gated by
  tests (whitespace double always; real WordPiece tokenizer when a copy exists -
  skipped here).
- **Latency:** not measurable without a model copy. Recorded commands:
  - CPU: `TMT_EMBEDDER_DIR=<model dir> python tools/check_embedder.py`
  - MX150: `scp -rq <model dir> mx150:~/models/all-MiniLM-L6-v2 && scp -q tools/check_embedder.py mx150:~/tmt3/tools/ && ssh mx150 'TMT_EMBEDDER_DIR=~/models/all-MiniLM-L6-v2 python3 ~/tmt3/tools/check_embedder.py --latency-only --device mx150'`

## 5. Kernel verdict (D1 substrate ADR-0019 addendum)

**Final verdict: PENDING(T4).** No sm75 GPU here, so the §8 flip rule has **NOT**
been executed - the CPU proxy ratio is informational only and does not flip the
dream-core default. D1 stays hybrid delta+window until the T4 measurement.

Reference shape (single block): `d_model=640`, 8 heads × 80, seq 1024, batch 2,
delta chunk 64, window 512, FP32 on CPU. Parity = relative L2 error vs float64
references, tolerance 1e-4 (§4.4).

| arm | tok/s | parity rel-err | parity |
|---|---|---|---|
| chunkwise delta, pure-PyTorch proxy (**NOT** the FLA kernel) | 102,710.4 | 2.92e-07 | within 1e-4 |
| sequential-recurrent delta, pure PyTorch | 11,555.7 | 3.02e-07 | within 1e-4 |
| SDPA sliding-window attention | 65,138.8 | 1.63e-07 | within 1e-4 |

- **FLA Triton arm: unavailable offline** - `ModuleNotFoundError: No module named
  'fla'`; neither `fla` nor `triton` exists anywhere on this machine (checked in
  the torch site-packages and on disk). Nothing was installed.
- CPU proxy window/chunkwise slowdown factor 0.634 → would not flip even if a T4
  matched the CPU ratio; informational only.
- Exact T4 command:
  `nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader && PYTHONPATH=<t4-env-site-packages-with-fla+triton> python tools/bench_kernel.py --device cuda --dtype float16 --out results/kernel_bench_t4.json`

## 6. Corrupted-checkpoint rejection - end-to-end transcript

Reproduce with `python tools/demo_corrupt_checkpoint.py` (demo, not a gate; the
gates are in `tests/test_ce_ruler.py` and `tests/test_checkpoint_hub.py`).

```
scratch dir: /tmp/opencode/tmt3-demo-33uhak1e (removed on exit)

=== 1. CE ruler checkpoint validation (eval.ce_ruler) ===
wrote valid checkpoint ce_ckpt.npz: sha256=2165f5b7a622dc80...
load_checkpoint(valid): OK (3 context rows)
evaluate_ce(valid): 6.0450 +/- 0.0064 nats/byte (3 slices, 60000 bytes)
flipped ONE byte at offset 3248 (inside the logprob table)
load_checkpoint(corrupt): REJECTED by name -> CheckpointError: cannot read checkpoint /tmp/opencode/tmt3-demo-33uhak1e/ce_ckpt.npz: Bad CRC-32 for file 'logprobs.npy'
evaluate_ce(corrupt): REJECTED by name -> CheckpointError: cannot read checkpoint /tmp/opencode/tmt3-demo-33uhak1e/ce_ckpt.npz: Bad CRC-32 for file 'logprobs.npy'
flipped the byte back: load_checkpoint: OK again
load_checkpoint(tampered table, stale hash): REJECTED by name -> CheckpointError: checkpoint /tmp/opencode/tmt3-demo-33uhak1e/ce_ckpt_resaved.npz: sha256 mismatch (manifest 2165f5b7a622dc80..., content 2408e332551e7b71...) -- the file was corrupted or edited

=== 2. Checkpoint hub (checkpoint_hub.push/verify/pull) ===
push: tag=step3 sha256=5f400212003a2042... size=3306B store_hwm=41
verify(valid): True
pull(valid): OK -> hub/checkouts/5f400212003a2042/step3
pull(manifest pinning store_hwm=42): REJECTED by name -> HubStateMismatchError: step3: store_hwm: manifest pins 42 but checkpoint records 41
flipped ONE byte at offset 16 in the hub blob 5f400212003a...
verify(corrupt blob): False
pull(corrupt blob): REJECTED by name -> HubCorruptionError: step3: hub blob 5f400212003a does not match its manifest

ALL CORRUPTED-CHECKPOINT REJECTIONS NAMED AND DEMONSTRATED
```

## 7. Secrets audit

```
$ bash tools/check_secrets.sh
check_secrets: OK (no secrets, corpora, or checkpoint blobs tracked)
$ git ls-files data/ | wc -l
0
```

## 8. Exit checklist (swarm plan §7)

| Item | Status | Reason |
|---|---|---|
| `make gates` green on CPU, wall time <10 min | **PASS** | 128 passed / 4 skipped (44.4 s) without torch; 131 passed / 1 skipped (46.6 s) with `TMT_TORCH_SITE`; 42 s wall |
| MX150 variant confirmed on-machine and profile pinned (or PENDING with exact command) | **PASS** | MX150 4096 MiB, driver 580.178.04, sm61 → `mx150-4gb` pinned. T4 recorded PENDING with its exact command |
| Config + run_card schema with all pinned fields, §11 checksum gated | **PASS** | 36 config tests; `tests/test_config.py` |
| CE ruler, CL ruler, n-gram, retrieval ruler, checkpoint hub ported; zero committed corpus lines | **PASS** | 25 + 22 + 12 tests; `git ls-files data/` empty |
| Embedder lock: license + `max_seq_length` verified, ≤128 wordpieces enforced, latency harness (CPU measured, MX150 pending) | **PENDING** | No offline MiniLM copy → license/`max_seq_length` UNVERIFIED-OFFLINE and latency unmeasurable; ≤128 enforcement is gated by tests. Exact commands in §4 |
| Contamination guard passes; corpus pinning/decontamination explicitly not done | **PASS** | 5 contamination tests; deferral recorded in ADR-0016/plan |
| Rulers reject a deliberately corrupted checkpoint | **PASS** | Transcript §6; also gated in `tests/test_ce_ruler.py` and `tests/test_checkpoint_hub.py` |
| Kernel bench JSON recorded with parity; ADR states the dream-core default after the flip rule | **PASS (recorded)** / **PENDING(T4)** | JSON has parity for the CPU arms; FLA arm unmeasured offline; ADR-0019 addendum records PENDING(T4) and that the CPU ratio does not flip the default |
| ADR folder seeded for §0-§3 and D1-D9 | **PASS** | 27 ADRs; `check_adr_index: OK` |
| Reviewer verdict committed | **PENDING** | The reviewer is a separate agent in this wave; its verdict is not available to this integrator session |
| `RESULTS.md` has one row per decision, numeric artefacts as JSON | **PASS** | 12 rows appended; `results/*.json` referenced |

## 9. Remaining PENDING items (exact commands)

1. **T4 kernel bench** (sm75, FP16): see §5 command. Verdict then flips or not per
   the §8 rule.
2. **T4 hardware probe:** see §3 command.
3. **Embedder lock:** place an offline snapshot and run
   `TMT_EMBEDDER_DIR=<model dir> python tools/check_embedder.py` (verifies license,
   `max_seq_length`, tokenizer); then the MX150 latency command in §4.
4. **Reviewer verdict:** produced by the reviewer agent, not this session.

## 10. Notes and risks

- `results/*.json` is gitignored by design; the committed summaries are the
  RESULTS rows and the ADR-0019 addendum.
- The Wave 0 example row in `RESULTS.md` is left in place (append-only); real rows
  follow it.
- The embedder lock is the only Phase 0 deliverable that could not be exercised
  at all offline. Its enforcement code path is tested; its metadata verification
  is not - UNMEASURED, not PASS.
- The T4 kernel verdict is the only open question that can change a canonical
  default (D1) in Phase 0.

## Addendum (2026-12-17, appended by the orchestrator after W9): T4 gate executed, reviewer verdict in

This supersedes the T4-PENDING rows above; the original text is left visible.

- A real T4 (Tesla T4, SM75, driver 580.82.07) was reached via the Colab CLI. The
  §8 flip rule executed on hardware: the window arm runs 3.4x faster than the
  FLA chunkwise delta kernel (330,638.0 vs 1,124,200.6 tok/s, FP16, reference
  shape) -> **D1 flips to windowed transformer; delta becomes a sequential-only
  arm** (ADR-0019 T4 addendum; artefact `results/kernel_bench_t4.json`). The
  Colab session was stopped afterwards, releasing the GPU.
- The FLA arm's parity wiring was fixed on the way (FLA's default 1/sqrt(d)
  score scaling vs the bench's unscaled reference: T4 parity 0.888 -> 5.61e-04)
  and the sm75 verdict path now actually decides when SM75 is available; two
  new gating tests fail on the pre-fix code and pass after.
- Reviewer verdict (read-only audit): **PASS-WITH-NOTES** - committed as a
  RESULTS row. Notes: two minor ownership deviations (W6 edited `.gitignore`
  after requesting it in its report; W8 added `tools/check_adr_index.py`), no
  collisions; `/data/` anchoring means nested `*/data/` is no longer ignored
  (tracked as a follow-up, `.gitignore` extended with weight/corpus extensions).
- Checklist rows superseded by this addendum: "Kernel bench JSON recorded with
  parity; ADR states the dream-core default after the flip rule" = **PASS
  (executed on T4)**; "Reviewer verdict committed" = **PASS**.
- Still open: the embedder lock (no offline all-MiniLM copy on either machine;
  license/`max_seq_length` UNVERIFIED-OFFLINE, latency unmeasured).
