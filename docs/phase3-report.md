# TMT Phase 3 Report (500M-token gestation pretraining)

- **Date:** 2026-12-26 (reporting completed 2026-12-19 Phase 3 gestation; post-Phase-3 Path 3 bake-off from 2026-12-25 noted in §10)
- **Plan:** `TMT-UNIFIED-PLAN.md` §8 Phase 3 (gestation pretraining); D1 (`docs/adr/0019-d1-dream-core-substrate.md`), D3 (`docs/adr/0021-d3-gestation-corpus.md`), checkpoint mirror (`docs/adr/0028-checkpoint-remote-mirror.md`)
- **Status:** **COMPLETE / FROZEN** — window (Arm A, `n_heads=8` / `head_dim=80`, 49,362,560 params) trained for **61,035 steps = 499,998,720 tokens** (0.8333 epochs on the 600,007,188 B FineWeb-Edu pin). Immutable base anchor `phase3-base-window-61035` -> tag `phase3-window-final-step061035` (`sha256` `3003b015...`, 595,332,396 B, remote `verify() == True`).
- **Source of truth:** `RESULTS.md` (rows 76–89, plus follow-up row 147), `docs/notes/phase3-base-anchor.md`, and git commits `e37d833`..`889b1dd` (+ `61376fe`).
- **Budget:** **10.38 CU** for Phase C (`0.25` aborted staging + `0.54` reclaimed `p3train2` + `2.58` `p3train3` + `6.82` `p3train4` + `0.19` staging), **10.55 CU** including the **0.17 CU** Phase B throughput probe (`58.36 -> 47.81 CU`). Active assignments at closeout: `0`, usage rate `0.00/hr`, well above the `41.0 CU` abort floor (`40.0 CU` hard floor).
- **Scope:** Phase 3 gestation only (plus a short summary of the 2026-12-25 Path 3 100M backbone bake-off confirming `window-49m` over `tmt0-50m` and `hybrid-49m`). Track 4M remained **PAUSED** throughout.

## 1. Executive summary

Phase 3 trained the Phase 2 winner (**window**, Arm A at `8 heads × 80`, `d_model=640`, 12 layers, `d_ff=1280` SwiGLU, `window=512`, byte vocab, `seq_len=1024`) from random initialization to **500M byte tokens** (`61,035` optimizer steps × `8,192` tokens/step = `499,998,720` tokens) on a hash-pinned, decontaminated **FineWeb-Edu-only** corpus (`sample-10BT`, shard `000_00000.parquet`, `600,007,188` B, Gate A1 PASS).

- **Final in-domain held-out val (`val_fraction=0.01`, ~6 MB):** **bpb 1.38411 ± 0.00367** (`val_loss` `0.95939` nats/byte), falling monotonically from `2.08721` at step 1,000 and `1.54464` at step 12,208 (100M) to `1.38411` at step 61,035.
- **Final out-of-domain transfer probes (read-only, step 61,035):**
  - `eval/` (`120,000` B / 6 slices): **1.32470 bpb** (`0.91821 nats/byte`, SE `0.00732 nats/byte` / `0.01056 bpb`), vs order-8 n-gram floor `2.49622` / `2.48966 nats/byte` (1 MiB sample).
  - `eval_shift/` (`60,000` B / 3 slices): **1.30798 bpb** (`0.90662 nats/byte`, SE `0.01057 nats/byte` / `0.01525 bpb`), vs order-8 n-gram floor `2.50406 nats/byte` (1 MiB sample).
- **Throughput & stability:** `b8 + torch.compile` (selected after a 1.4466× T4 probe speedup over eager) sustained **~26,229–26,426 tok/s** post-warmup (`26,243.6 tok/s` at final promotion), with **20 sparse/isolated `skipped_steps`** cumulatively (no NaN, no skip loop, finite losses throughout).
- **Durability:** **27 promoted checkpoints** total (`5` from `p3train3`: 1k, 2.5k, 5k, 7.5k, 10k; `22` from `p3train4`: 12,208, 12.5k..60k, 61,035), all `SYNCED` to `bakali1/tmt3-check-points`. Final checkpoint `phase3-window-final-step061035` (`sha256` `3003b015...`, `595,332,396` B) is frozen as the immutable Phase 4 base anchor.
- **Follow-up validation (2026-12-25 Path 3 bake-off):** At matched 100M-token budget on T4, `window-49m` (`1.54464 ± 0.00404` bpb) decisively beat both `tmt0-50m` (hard-aborted at step 5,000: `1.85481` vs `1.68697`, `+0.16784 > +0.15` abort bar) and `hybrid-49m` (100M `1.64065 ± 0.00470`, `+0.09601 bpb / +15.49σ`). Scaling either rival to 500M was halted.

## 2. Corpus selection and Gate A1 contamination audit

### 2.1 Rejected candidate: `wikistories`

Before pinning FineWeb-Edu, a local candidate (`wiki_tinystories_001..004.txt`, `165,259,856` B, concatenated `sha256` `fc2d982daa065d237e2fbf72ab393c1cd99368467f71937945a8c038cbcc71d0`) was audited and **REJECTED** (`CorpusContaminationError` on `eval/` in 4m35.9s; audit artifact `results/wikistories_contamination_audit.json`, gitignored, `sha256` `e3dfd7c881b877935c190e16bbdd70d663e0d20313ddd2ef8eec93505b1ca6ce`):

| Probe | Bytes | Long lines | Exact hits (%) | 32-byte n-gram flagged (%) | Verdict |
|---|---:|---:|---:|---:|---|
| `eval/` (combined) | 60,109,657 | 341,982 | 9,574 (2.80%) | 6,155,513 (11.31%) | Contaminated |
| `eval/tinystories_valid.txt` | 18,801,393 | 106,483 | 254 (0.24%) | 1,984,471 (11.28%) | Contaminated |
| `eval/wiki_tinystories_005.txt` | 41,308,264 | 235,499 | 9,320 (3.96%) | 4,978,153 (13.16%) | Contaminated |
| `eval_shift/` (`tinystories_v2gpt4_valid.txt`) | 21,158,173 | 110,770 | 153 (0.14%) | 1,873,043 (9.80%) | Not flagged (below 10% trap despite contamination) |

It also lacked a Wikipedia CC BY-SA attribution manifest and would repeat `3.0255` byte epochs (`12.354` SmolLM2 BPE epochs) at 500M tokens.

### 2.2 Pinned corpus: FineWeb-Edu-only (Gate A1 PASS)

No TinyStories, `wikistories`, or `wave2_sample` bytes were included.

| Field | Value |
|---|---|
| Dataset / config | `HuggingFaceFW/fineweb-edu`, `sample-10BT` |
| Resolved revision | `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9` |
| License | `odc-by` (verified from `cardData`) |
| Source shard | `sample/10BT/000_00000.parquet` (`2,152,819,114` B, deleted after streaming) |
| Rows / docs / bytes | rows `0–124,524` / `124,525` docs / `600,007,188` B |
| Filtered docs | none |
| Repeat at 500M byte tokens | `500,000,000 / 600,007,188 = 0.8333` epochs (single pass `<= 1.0`) |
| `doc_ids_sha256` | `37d9fd93813a3cf4a34554ce4b50080abed4b62c421191c3fbcee7a147fbcc72` |
| `manifest.json` sha256 | `5749b814ca5c18a5ff153316bf1e07be290f91608bd7d641a7169aa0d2f367e9` |
| Audit artifact (gitignored) | `results/fineweb_edu_corpus_audit.json` (`21,532,697` B, `sha256` `35b4d5958605f49fe273343bfb69bb8b3c2314571ef79401d49c26f9673775df`) |

Shard files (`data/corpus-phase3`, gitignored; mirrored in private HF dataset `bakali1/tmt3-phase3-staging` alongside `probes.tgz`, `sha256` `69c5d35b5341b7d82488796dacede4ea5a6b66a8b41895bfc605e63718f42294`):

| File | Bytes | sha256 |
|---|---:|---|
| `fineweb_edu_000.txt` | 200,015,797 | `60c1d8b0144cef5000e0674739769f05dc2c915fcfad3dfa85a9529e5c582ff0` |
| `fineweb_edu_001.txt` | 200,002,431 | `3a5b19e289fd02bef142600027e13976bb1d25e6a1bd3b5b0d45fb9884300983` |
| `fineweb_edu_002.txt` | 199,988,960 | `c36f86d5e348a9e1af3bf84b4cf5df43e4ec10d634ea55bb6549181cffb925a2` |

Gate A1 raw contamination check (32-byte n-grams, 40-byte minimum line; chunked 32 MB audit verified to reproduce `_probe_stats` exactly on synthetic cases; gate: `exact_hits == 0` AND `ngram_overlap < 0.005`):

| Probe | Bytes | Long lines | Exact hits | Distinct n-grams | N-gram hits | Overlap | Flagged |
|---|---:|---:|---:|---:|---:|---:|---|
| `eval/` (combined) | 60,109,657 | 341,982 | 0 | 54,407,457 | 18,920 | 0.000348 | false |
| `eval/tinystories_valid.txt` | 18,801,393 | 106,483 | 0 | 17,593,168 | 7,525 | 0.000428 | false |
| `eval/wiki_tinystories_005.txt` | 41,308,264 | 235,499 | 0 | 37,816,045 | 14,470 | 0.000383 | false |
| `eval_shift/` | 21,158,173 | 110,770 | 0 | 19,105,441 | 5,207 | 0.000273 | false |

Max overlap `0.000428 < 0.005` and zero exact hits across every probe -> **GATE A1 PASS**.

## 3. Infrastructure, Phase B probe, and B2 resume smoke

### 3.1 Prerequisites closed on CPU

- **Resume & intermediate sync (`e37d833`):** `SyncPolicy.pretraining()` uploads promoted checkpoints to `bakali1/tmt3-check-points` when `TMT_HUB_REMOTE=hf`; `train_arm` restores weights, AdamW moments/step, `GradScaler`, torch/numpy RNG, shuffled-epoch buffer, and counters (CPU split-run bit-identical; 145 scoped tests).
- **Runner & data hardening (`ab9a3cc`, `023d2d2`, `f36bef4`):** `tools/run_phase3.py` CLI, `uint8` ids cache, batched eval, per-milestone JSON artifacts, local checkpoint pruning, `--resume-from-hub`, `torch.compile` support, and T4 probe/smoke tools (`tools/probe_phase3_t4.py`, `tools/smoke_phase3_resume_hub.py`).
- **Pre-launch privacy & connectivity:** `hf_bootstrap.py --check` exit `0` (`bakali1`); both `bakali1/tmt3-check-points` (model) and `bakali1/tmt3-phase3-staging` (dataset) verified `private=True, gated=False`.

### 3.2 Phase B: T4 throughput probe (`0.17 CU`)

Session `p3probe` (Tesla T4, 14,912 MiB, `torch 2.14.1+cu130`), staged via `git bundle` (`git_sha` `88dda7d0c10dfe0e926961ca94c1e1f827768fd2`), clean subprocess per case, synthetic `uint8` batches, 5 warmup + 20 timed steps, `fp16-amp`, AdamW `lr=3e-4`, `wd=0.1`, `clip=1.0`:

| Config | tok/s | s/step | Compile (s) | Peak alloc / reserved (MiB) | Projected 500M | Role / Verdict |
|---|---:|---:|---:|---:|---:|---|
| `b8` eager | 19,222.25 | 0.426173 | — | 3,874.90 / 3,954 | 7.22 h (9.53 CU) | Baseline |
| **`b8 + torch.compile` (`b8c`)** | **27,806.89** | **0.294603** | **50.447** | **2,927.90 / 2,992** | **4.995 h (6.59 CU)** | **SELECTED (1.4466× >= 1.15×)** |
| `b16` eager | 19,543.73 | 0.838325 | — | 6,977.15 / 7,126 | — | Measurement only |
| `b32` eager | 18,605.69 | 1.761181 | — | 13,241.11 / 13,398 | — | Measurement only |
| `h10/64` eager | 18,588.73 | 0.440697 | — | 3,874.90 / 3,940 | — | Diagnostic only (slower; not promoted) |

Spend: `58.36 -> 58.19 CU` (`0.17 CU <= 0.40 CU` cap).

### 3.3 Phase B2: CUDA FP16-AMP 6-step resume + HF Hub round-trip smoke

Tested against `bakali1/tmt3-check-points` using throwaway tags `phase3-smoke-b8-*` and `phase3-smoke-b8c-*` (`set_latest` suppressed; `latest` untouched), 6 steps split at step 3 with `GradScaler` and CUDA RNG active:

- **`b8` eager (exact PASS):** upload `1.16 MB` in `2.75 s`, download `0.64 s`; max `|diff|` param `0.0`, optimizer `0.0`, `GradScaler` `65536.0 -> 65536.0`, loss `5.5502166748` vs `5.5502166748`, bpb `8.009038513` vs `8.009038513`.
- **`b8c` compile (substantive PASS; strict `1e-5` script noise flag recorded):** backend `inductor`, compile `50.4 s`, `orig_mod_keys []`, `no_orig_mod_prefix true`, `checkpoint_params_match_model true`, finite loss/grads, no skipped-step crash, `GradScaler` `65536.0 -> 65536.0`, optimizer max `|diff|` `2.58e-6`, loss diff `7.6e-6`, bpb diff `2.9e-5` (`8.0090385` vs `8.0090679`), param max `|diff|` `4.78e-5`. The script's strict `1e-5` tolerance flagged params/bpb `MISMATCH` due to inductor cross-process float reduction noise and was recorded honestly rather than suppressed.
- **Hub bandwidth spot check (10 MB object):** upload `2.16 s` (`4.62 MB/s`), download `0.58 s` (`17.25 MB/s`) -> projected `~2.1–2.2 min` per `~592–600 MB` full AdamW checkpoint upload.

## 4. Pre-registered recipe, schedule, and guardrails

- **Architecture:** `window` (Arm A), `d_model=640`, `12` layers, `d_ff=1280` (SwiGLU), `window=512`, `chunk=64`, `n_heads=8` / `head_dim=80`, byte vocab, `seq_len=1024`, **49,362,560 params** (FP32 weights `188.3 MiB`; weights + Adam `m` + `v` ≈ `592.4 MB` of the `~595–608 MB` `.npz` checkpoint).
- **Optimizer & batch:** AdamW, constant **`lr=3e-4`** (never decayed), `wd=0.1`, `grad_clip=1.0`, `seed=0`, `fp16-amp` + `torch.compile`, micro-batch `8 × grad_accum 1 × 1024 = 8,192 tok/step`.
- **Budget:** `61,035` steps = **`499,998,720` tokens** (`0.8333` epochs).
- **Validation & probes:** `val_fraction=0.01` in-domain FineWeb-Edu held-out (~6 MB). Out-of-domain transfer probes (`eval/` `120,000` B / 6 slices and `eval_shift/` `60,000` B / 3 slices) scored read-only at step `12,208` (100M) and step `61,035` (500M) only.
- **Stop & reclaim rules:** Hard wall `11.0 h`, cumulative Phase C cap `<= 15.0 CU`, abort if balance `<= 41.0 CU` (hard floor `40.0 CU`), stop on NaN/persistent skip loop/HF sync failure, post-compile steady state `< 12,000 tok/s` over first 200 steps, or 100M plateau/divergence. External reclaim: max 2 auto-relaunches only if balance `> 42.5 CU`, cumulative spend `< 14.0 CU`, and a verified HF checkpoint exists (never resume from step 0).
- **Initial vs revised pre-registration:**
  - Initial (`88dda7d` / `5dda09f`, `config_hash` `bd861fb3539bce98344922b47f214ad0e7e2c973a05751ab8ac3e9853c8ce5af`): promotions every `5,000` steps + `12,208` + `61,035` (`14` records). Reclaim threshold: checkpoint `>= step 5,000`.
  - Revised (`c1093a9` / `4519c62`, **`config_hash` `cd16ae019c076fc171210e6cfc7ccf56eb7cf9259ea23f957124bebd9f21d0f0`**): added early safety checkpoint at step `1,000` and **`2,500`-step promotions** (`27` boundaries: `1000, 2500, 5000, 7500, 10000, 12208, 12500, 15000, ..., 60000, 61035`), gated local pruning under `--sync` on `SYNCED` manifest state + verified local hub bytes, added `checkpoint_bytes` per promotion, and hash-pinned the reclaim policy requiring a verified HF checkpoint `>= step 1,000`.

## 5. Run timeline and incident recovery

| Segment | Balance | Spend | Outcome |
|---|---:|---:|---|
| Phase B (`p3probe`) | 58.36 -> 58.19 | 0.17 CU | PASS — `b8c` selected (`1.4466×`). |
| `p3train` (staging) | 58.19 -> 57.94 | 0.25 CU | Aborted staging session before training. |
| `p3train2` (attempt 1, `5dda09f`) | 57.94 -> 57.40 | 0.54 CU | **External VM reclaim** (~24.5 min after ~11:07 UTC launch, GPU 95% / 3,145 MiB at 11:13 UTC; 404/401 lost session at 11:39 UTC). No checkpoint reached step 5,000 -> **no auto-relaunch** per policy. Prompted revised 1k/2.5k schedule (`c1093a9`). |
| `p3train3` (attempt 2, `4519c62`) | 57.40 -> 54.82 | 2.58 CU | Launched `12:41:39Z`. Promoted & synced steps **1k, 2.5k, 5k, 7.5k, 10k** (5 checkpoints). At **step 12,208** (13:52Z), local checkpoint saved (`607,533,060` B, val bpb `1.54438 ± 0.00404`), then **probe eval stalled >45 min** (GPU 0%, CPU 98–100%, RSS 11.4/12.9 GB). Manually preserved step 12,208 to HF (`phase3-window-final-step012208`, `sha256` `ddcc45f9...`, `verify() == True`), stopped cleanly. |
| `p3train4` (resume, `1940d96`) | 54.82 -> 47.81 | 6.82 CU (+ 0.19 staging) | Resumed `15:18:45Z` via `--resume-from` from verified **step-10,000** HF checkpoint (`sha256` `236a1c2d...`, `608,084,680` B) after eval-only fix `70b0d9b` (config hash unchanged). Re-entered 12,208 with probes and **COMPLETED step 61,035** in `4.9814 h` (`17,933 s`). Promoted & synced 22 checkpoints (`12,208`..`61,035`). Unconditional `colab stop`. |

### Key operational incidents and fixes

1. **External VM reclaim before step 5,000 (`p3train2`):** First promotion boundary was ~25 min into the run, so reclaim lost all work. Fixed in `c1093a9` with an early step-1,000 safety checkpoint, 2,500-step promotion cadence, and `SYNCED`-gated pruning.
2. **100M probe evaluation stall (`p3train3` -> `70b0d9b`):** `tools/run_phase3.py` passed the full `~600 MB` corpus bytes as `train_data` to `ce_ruler.evaluate_ce`, causing the pure-Python order-8 n-gram baseline to ingest `~600 MB` per probe slice (`~50 KB/s` locally, unviable). The C-level overlap guard itself was not the bottleneck. **Fix (`70b0d9b`):** added optional `ngram_train` to `ce_ruler.evaluate_ce`; kept the **full `600,007,188` B** corpus for the overlap guard and added a deterministic multi-shard **1 MiB** (`1,048,576` B) `corpus_sample` strictly for the n-gram baseline. Training recipe, checkpoint format, promotion schedule, and `config_hash` (`cd16ae01...`) were unchanged.
3. **Resume selector and worst-case balance guard (`p3train4` -> `61376fe`):**
   - `--resume-from-hub` selects the newest tag (which pointed at preserved step 12,208 rather than step 10,000), so `p3train4` passed `--resume-from` explicitly to pull step 10,000 and cleanly re-run the step-12,208 probes.
   - At relaunch (`54.63 CU`), the CLI's balance flag refused the full 11 h worst-case projection, so it was omitted and the floor was enforced manually (min balance `47.81 CU`). Post-completion commit `61376fe` fixed the guard to price only the remaining steps.
4. **Wall-time audit note:** `4.9814 h` (`17,933 s`) is **`p3train4` only** (steps `10,000 -> 61,035`). Total Phase C T4 time across `p3train3` (including the >45 min eval stall) + `p3train4` + staging is `9.59 CU / 1.32 CU/h = 7.27 h`.
5. **Provenance note:** `results/phase3-window.json` recorded `git_sha` `1940d96ca38f498194c4af17147cde8f8451c665` with `git_dirty: true` (data files staged in the run tree only).

## 6. Training trajectory and final evaluation

### 6.1 In-domain validation checkpoints

Recorded across `p3train3` (steps `1,000–10,000`, plus pre-stall local `12,208`) and `p3train4` (re-entered `12,208`..`61,035`):

| Step | Segment | Tokens (M) | In-domain val bpb | SE (bpb) | tok/s | Skipped steps (cum.) | Probes |
|---:|---|---:|---:|---:|---:|---:|---|
| 1,000 | `p3train3` | 8.19 | 2.08721 | — | 21,310.9 | 0 | skipped |
| 2,500 | `p3train3` | 20.48 | 1.83802 | — | 26,425.8 | 0 | skipped |
| 5,000 | `p3train3` | 40.96 | 1.68697 | — | 26,349.2 | 0 | skipped |
| 7,500 | `p3train3` | 61.44 | 1.61227 | — | 26,251.1 | 0 | skipped |
| 10,000 | `p3train3` | 81.92 | 1.56903 | — | 26,228.7 | 1 | skipped |
| 12,208 (pre-stall local) | `p3train3` | 100.01 | 1.54438 | 0.00404 | 26,229.9 | 1 | stalled (not written) |
| 12,208 (100M milestone) | `p3train4` | 100.01 | 1.54464 | — | — | — | **MEASURED** (below) |
| 61,035 (final 500M) | `p3train4` | 500.00 | **1.38411** | **0.00367** | **26,243.6** | **20** | **MEASURED** (below) |

At step 61,035: `val_loss = 0.9593895482129109` nats/byte, `bpb = 1.3841065434874695`, `bpb_se = 0.0036691`, checkpoint size `595,332,396` B. (Intermediate promotion rows `12,500..60,000` are stored in the gitignored `results/phase3-window-step*.json` artifacts; `RESULTS.md` records the milestone values above and confirms val bpb fell monotonically through 61,035.)

The step-10,000 checkpoint (`608,084,680` B, `sha256` `236a1c2d...`) was synced at `13:40:45Z`; the pre-stall step-12,208 checkpoint (`607,533,060` B, `sha256` `ddcc45f9...`) had `loss=1.06963`, `val_loss=1.07049`, `optimizer_steps=12,207`. Re-entering 12,208 on `p3train4` after inductor resume reproduced val bpb within `0.00026` (`1.54438` vs `1.54464`).

### 6.2 Out-of-domain transfer probes (read-only)

Overlap guard checked the full `600,007,188` B corpus; the order-8 n-gram baseline used the deterministic `1,048,576` B (1 MiB) multi-shard sample.

| Milestone | Probe | Bytes / slices | nats/byte | SE (nats/byte) | bpb | SE (bpb) | Order-8 n-gram floor (nats/byte)* |
|---|---|---|---|---|---|---|---|
| 12,208 (100M) | `eval/` | 120,000 / 6 | 1.03790 | 0.00907 | 1.49737 | 0.01309 | — |
| 12,208 (100M) | `eval_shift/` | 60,000 / 3 | 1.03017 | 0.01154 | 1.48622 | 0.01665 | — |
| **61,035 (500M)** | **`eval/` (combined)** | 120,000 / 6 | **0.91821** | **0.00732** | **1.32470** | **0.01056** | 2.49622 / 2.48966 |
| 61,035 (500M) | `eval/tinystories_valid.txt` | — | 0.91503 | 0.01156 | 1.32011 | 0.01668 | 2.49622 |
| 61,035 (500M) | `eval/wiki_tinystories_005.txt` | — | 0.92139 | 0.00897 | 1.32929 | 0.01294 | 2.48966 |
| **61,035 (500M)** | **`eval_shift/`** | 60,000 / 3 | **0.90662** | **0.01057** | **1.30798** | **0.01525** | 2.50406 |

\*`src/tmt3/eval/ngram.py::order8_nll` returns natural-log **nats/byte** (not bpb). Note that the append-only audit row in `RESULTS.md` line 89 casually referred to `~2.49-2.50` as "bpb" in prose; the underlying unit is **nats/byte** (`~3.59–3.61 bpb`).

## 7. Frozen base anchor

Re-verified read-only on `2026-12-19` (`0 CU`, token never printed); documented in `docs/notes/phase3-base-anchor.md`:

| Field | Value |
|---|---|
| Immutable pointer | `phase3-base-window-61035` (no blob duplication; content-addressed) |
| Tag | `phase3-window-final-step061035` |
| HF model repo | `bakali1/tmt3-check-points` (`private=True`) |
| `sha256` | `3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f` |
| Size | `595,332,396` B (final async drain `18.2 s`) |
| Remote `verify()` | `True` |
| LR state | Constant `lr=3e-4` (never decayed) |
| Rule | **NEVER overwrite.** All Phase 4 continual-learning lives fork read-only from this checkpoint. |

## 8. Budget and CU accounting

| Stage | Balance delta | CU spent | Notes |
|---|---|---:|---|
| Phase B (`p3probe`) | 58.36 -> 58.19 | 0.17 | `b8c` selected; cap `<= 0.40 CU` |
| Phase C: `p3train` | 58.19 -> 57.94 | 0.25 | Aborted staging session |
| Phase C: `p3train2` | 57.94 -> 57.40 | 0.54 | External VM reclaim before step 5,000 |
| Phase C: `p3train3` | 57.40 -> 54.82 | 2.58 | Steps 0 -> 12,208 + >45 min eval stall |
| Phase C: `p3train4` + staging | 54.82 -> 47.81 | 7.01 | `6.82` `p3train4` (10k -> 61,035, 4.9814 h) + `0.19` staging |
| **Phase C total** | **58.19 -> 47.81** | **10.38** | Cap `<= 15.0 CU` (reclaim cap `<= 14.0 CU`) |
| **Phase 3 total (B + C)** | **58.36 -> 47.81** | **10.55** | Abort floor `41.0 CU` never approached (min `47.81`) |

Final state after Phase 3 closeout: balance `47.81 CU`, Active assignments `0`, usage rate `0.00/hr`.

## 9. Artifacts and commits

`results/*.json` and `data/corpus-phase3/` are gitignored by design; the committed record is `RESULTS.md` and `docs/notes/phase3-base-anchor.md`.

| Commit | Subject |
|---|---|
| `e37d833` | Add `train_arm` resume and intermediate checkpoint sync |
| `ab9a3cc` | Scaffold `run_phase3` CLI; record corpus rejection and prerequisites |
| `023d2d2` | Harden Phase 3 data path: uint8 ids cache, batched eval, per-milestone artifacts, prune, resume-from-hub |
| `f36bef4` | Add `torch.compile` support and Phase 3 T4 probe/resume-hub smoke tools |
| `88dda7d` | Record FineWeb-Edu corpus pin (Gate A1 PASS) and Phase 3 pre-registration |
| `5dda09f` | Record Phase B probe results and Phase C GO pre-registration (`b8+torch.compile`) |
| `29b9282` | Record Phase C outcome: external reclaim before step 5,000, no auto-relaunch |
| `c1093a9` | Add early 1,000-step checkpoint and 2,500-step promotions; gate pruning on `SYNCED` |
| `4519c62` | Pre-register revised Phase C schedule, `SYNCED` pruning, and reclaim policy |
| `70b0d9b` | Bound the probe n-gram baseline to a 1 MiB corpus sample |
| `1940d96` | Record Phase C 100M eval stall, preserved checkpoint, and eval fix |
| `91dd628` | Record Phase C 500M completion: final bpb 1.38411, probes, 47.81 CU |
| `61376fe` | Price only the remaining steps in the Phase 3 resume guard |
| `889b1dd` | Freeze Phase 3 base anchor, close audit items, draft Phase 4 CL design |

Key HF/external artifacts:
- Model repo `bakali1/tmt3-check-points`: 27 promoted checkpoints (`phase3-window-final-step001000`..`phase3-window-final-step061035`), step-10,000 resume point (`sha256` `236a1c2d...`), preserved pre-stall step-12,208 (`sha256` `ddcc45f9...`), frozen anchor `phase3-base-window-61035` -> `phase3-window-final-step061035` (`sha256` `3003b015...`).
- Staging dataset `bakali1/tmt3-phase3-staging` (`private=True`): verified FineWeb-Edu corpus (3 files + manifest `5749b814...`) and `probes.tgz` (`69c5d35b...`).

## 10. Post-Phase-3 follow-up: Path 3 100M backbone bake-off (2026-12-25)

Because Phase 2 had truncated `tmt0` at 280/2,441 steps and left `hybrid` within `1.55σ` of `window`, a follow-up matched-budget 100M-token bake-off was run on Paid T4 (`archlinux`, `3.14 CU`, `--upload` OFF, unmerged branch `feat/path3-backbone-bakeoff @ 358efa6`; fused-AdamW resume fix `00fec72` cherry-picked to `main` via PR #14 `cd1d293`). This did **not** modify the frozen Phase 3 anchor.

| Backbone | Params | Step 5,000 bpb | Step 12,208 (100M) bpb | OOD `eval` / `eval_shift` (100M) | tok/s | Verdict |
|---|---:|---:|---:|---|---:|---|
| **`window-49m` (Phase 3 anchor)** | 49.36M | 1.68697 | **1.54464 ± 0.00404** | **1.49737 ± 0.01309** / **1.48622 ± 0.01665** bpb | 26,244 | **WINS DECISIVELY** |
| `tmt0-50m` (prereg `b88a9463…`) | 49.79M | 1.85481 ± 0.00565 (`+0.16784`) | — (aborted) | — | 32,669 | **LOSES (`HARD_ABORT_STEP5000`, > `+0.15` bar)** |
| `hybrid-49m` (`reference` kernel, prereg `a9311592…`) | 49.43M | 1.81448 ± 0.00522 | 1.64065 ± 0.00470 (`+0.09601 / +15.49σ`) | 1.70599 ± 0.01664 / 1.71365 ± 0.01661 bpb | 26,781 | **LOSES (`BELOW_COMPETITIVE_BAR`)** |

Scaling either rival from 100M to 500M was halted (`0.00 CU` spent). Note that the companion Phase 3.5 LoRA-upcycling work (`RESULTS.md` lines 148–153; Wave 1/2 consolidated on `main` via PR #16) is separate from Phase 3 pretraining and is not part of this report.
