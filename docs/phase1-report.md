# TMT Phase 1 Report (1a tracer + 1b fork exit test)

- **Date:** 2026-12-17
- **Plan:** `TMT-UNIFIED-PLAN.md` §8 Phase 1; swarm plan `tmt3-phase1-swarm.md`
- **Budget used:** 2.23 GPU-h of the ≤5 GPU-h Phase 1 allowance (Colab T4 session, 2.91 CU at ~1.3 CU/h; balance 79.37 → 76.46)
- **Status:** complete; reviewer verdict PASS-WITH-NOTES (one documentation defect, corrected)

## 1. What ran

| Wave | Worker | Deliverable |
|---|---|---|
| 0 | parent | Frozen 1a interfaces (`store/slot_store.py`, `store/embedding.py`, `store/read_path.py`, `data/synthetic.py`, `train/tracer.py`), commit `4633f88` |
| 1 | W-A1 | Slot store: role-split writes, probe quarantine, quarantine-aware surprise buffer (`544790a`) |
| 1 | W-A2 | Prepend read-path arms dense/BM25/RRF/no-store with budget caps (`e23290a`) |
| 1 | W-A3 | Synthetic A/B/C fact streams, distractors, lag queries (`fdedfb0`) |
| 1 | W-A4 | Tiny-core tracer: wake → sleep → recall after lags (`a0ec6f3`) |
| 1 | W-B1 | Phase 1b on Colab T4: CL-6a, CL-6b, replay baseline, hardware probe |
| 2 | W-A5 | 1a sweep harness + verdict (`b2e25dd`) |
| 2 | W-A6 | Copy-curriculum sleep; UNRESOLVED-CORE attribution (`43ccdc2`) |
| 3 | reviewer | Read-only audit → PASS-WITH-NOTES |

## 2. 1a results (CPU-first tracer)

- Retrieval plumbing works and is gated separately from end-to-end accuracy:
  BM25 recall@k = 1.000, hybrid RRF = 1.000 at k≥4, dense = 0.77–0.94 (stand-in embedder).
- The first harness run showed the core answering 0/17 queries even with the gold slot
  prepended; W-A6 diagnosed the cause as task formulation (sleep trained a plain LM,
  never the read-out task; capacity and eval matching ruled out) and fixed it with a
  copy-curriculum sleep over deranged id→payload pairs.
- **Verdict: CONTINUE** via BM25 at k=1, slot 32: retrieval 1.000, end-to-end
  **0.804±0.220** over seeds 0/1 (quick seed-0 run: 1.000), no-store 0.000.
- **Limitation (not a pass):** k≥4 end-to-end is 0 for every arm; multi-slot selection is
  unsolved.
- dense/hybrid_rrf verdicts stay **PENDING-D2** by construction (stand-in embedder
  `stand-in:hashing:v1`; never relabelled as MiniLM). D2 itself is now locked
  (`minilm:locked:v1`, encoder hash `50131cfb…`), but the 1a sweep has not been re-run
  with the real embedder.
- Artefact: `results/1a_tracer.json` (gitignored; 24 cells, seeds [0,1]).

## 3. 1b results (fork exit test, Colab T4)

| Arm | Outcome |
|---|---|
| CL-6a (500-step H1, head frozen) | **MIXED** — memory loss 6.00 → 4.17 (reverses the 19-step "no trend"), but frozen head exact-4 ≈ 0, D5 ridge NULL at gap 32 (0.0918 vs null 0.0703); held-out text CE regressed 3.26 → 10.78 |
| CL-6b (D5-style copy circuit, head frozen) | **WEAK SIGNAL** at gap 8: payload 0.2129 vs null 0.0625 (key-cell coverage 0.39), exact-4 0; NULL at gap 32. NOTE: the plan's CL-6b had no implementation in the fork; reconstructed as facts=1/text-frac=0 and judged with `d5_probe.py` |
| Replay baseline (the fork's first) | Board-A retention restored: head exact-4 0.0039 → 0.0898, RETAIN ratio 0.031 → 0.718, at ~4× board-B acquisition cost (0.1055 → 0.0234); held-out CE 9.11 → 8.41 |

**Binding scope note:** a 1b fail closes Level A in the fork's byte-level parallel-block
TMT0 layout only; it does not auto-kill Phase 2 Arm C and does not gate Track M.

The fork's `tools/cl2_train.py` was extended locally (uncommitted in `test-model-thing`)
with `--replay-frac` and `--eval-only`; logs are in `/tmp/opencode/phase1b/`.

## 4. Infrastructure closed along the way

- **D2 embedder lock: closed.** License apache-2.0 and `max_seq_length` 256 verified
  offline; encoder hash identical on both machines; MX150 latency measured on the host
  CPU (p50 8.4/13.6/25.5 ms @ 32/64/128 wp) and on the GPU (p50 **3.66/4.879/8.489 ms**,
  ~2.3–3× faster, via onnxruntime-gpu 1.26 on the existing CUDA 12.6 stack).
  Device labels now come from initialized session providers, never
  `get_available_providers()`.
- **Hardware probe: all three devices MEASURED** (CPU, MX150 4 GB via rima, T4 15 GB via
  Colab). The t4 precision-profile status bug was fixed and gated.
- The MX150 machine is now `rima` (Tailscale: `baku@rima`, root via `root@rima`).

## 5. Reviewer findings

PASS-WITH-NOTES: ownership clean per commit; 3 pre-fix gates spot-checked and each
genuinely fails (W-A1, W-A6, probe fix); scope clean (no bake-off, gestation or real-core
training; empty `data/`; no weights tracked; 2.23 h ≤ 5 GPU-h); provenance honest; RESULTS
append-only with no inflated PASS; binding scope note present; `make gates` green in
2m28s (216 collected, 1 skip).

Corrected defect: the original 1a row quoted quick-mode seed-0 numbers and cited a
missing artefact; a superseding row now records the default-sweep values, and
`results/1a_tracer.json` was regenerated.

Open minor notes (recorded, not blocking): CU accounting exists only in the RESULTS row;
`hardware_profile.json` is a merge without provenance; the CL-6b row cites the key
cell's coverage next to the payload number; the PENDING-D2 reason text predates the D2
lock.

## 6. What is NOT done

- S3 checkpoint-sync end-to-end (Colab T4, bit-identical resume) — pending an HF token on
  the machine; the sync implementation is a separate subagent's deliverable.
- The 1a sweep with the real MiniLM embedder (dense/hybrid verdicts are still
  PENDING-D2 for that reason).
- Multi-slot selection at k≥4.
- Phase 2 (substrate bake-off) has not started and no Phase 2 GPU spend has occurred.
