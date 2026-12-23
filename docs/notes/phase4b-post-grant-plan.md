# Phase 4b post-grant plan: paid-CU budget, synth-fact breakdown, data audit

Status: PLANNING + AUDIT NOTE - 0 CU, CPU only. No Colab VM was booted for
this lane and none is needed. Every CU number here is an **estimate** derived
from a measured anchor unless the row says "measured"; no Phase 4b run is
claimed as new.

- Date: 2026-12-23
- Branch: `wip/phase4b-docs`, forked from `13ff804` (never from
  `wip/phase4b-v2`, which is left untouched)
- Lane constraints: no MX150 GPU work, `RESULTS.md` untouched, `wave2_sample`
  permanently excluded, and only `origin/wip/phase4b-docs` may be pushed
  (`main`, `wip/phase4-cl` and `wip/phase4b-moe` are never pushed).
- T4 price: **1.32 CU/h** (audited). `CU = wall_hours x 1.32`.

## 1. Paid-CU budget matrix

### 1.1 Inputs and stop rules

| Input | Value |
| --- | --- |
| Balance now (planning anchor) | **43.52 CU** |
| Live `colab usage` while writing this note | 42.97 CU, 0.00/hr, 0 active |
| Dec 24 grant | **+50.00 CU** |
| Projected post-grant balance | **93.52 CU** |
| Abort line (stop before this) | **41.00 CU** |
| Hard floor (never cross) | **40.00 CU** |
| Spendable to the abort line | **52.52 CU** |
| Spendable to the floor | **53.52 CU** |

The 43.52 CU anchor is the Phase 4a close-out balance recorded in
`RESULTS.md`; the live reading was 0.55 CU lower when this note was written,
so re-read `colab usage` before every launch and use the live number.

Pre-grant recap (why nothing large could run before Dec 24): at 43.52 CU a
full seed-0 4b pilot (2.8-3.6 CU) ends at 40.72-39.92 CU - below the 41.0
abort line even at the low estimate, and below the 40.0 floor at the high
estimate. Only a 1-2 arm pilot (1.4-1.8 CU) fits today. The grant removes
that constraint entirely.

### 1.2 Cost anchors (measured unless noted)

| Anchor | Value | CU at 1.32 CU/h |
| --- | --- | --- |
| Phase 4a T4 arm (26 min, audited) | 0.43 h | 0.57 |
| 4b `B2_proto` seed 0 wall (RESULTS.md) | 36.6 min | **0.81** |
| 4b `B3_fixed` seed 0 wall (RESULTS.md) | 36.5 min | **0.80** |
| 4b `B0_r64` seed 0 wall (RESULTS.md) | 28.6 min | **0.63** |
| 4b launch-note estimate per arm (B0-B3) | 30-40 min | 0.7-0.9 |
| 500M-token run | 61,035 steps x 8,192 = 499,998,720 tokens | - |
| T4 throughput, window (Phase 3 reference) | 27,806.89 tok/s | 6.59 for 500M |
| T4 throughput, window (optimized, best/sustained) | 37,244 / 36,795 tok/s | 4.92 / 4.98 for 500M |
| T4 throughput, tmt0 (sustained/short) | 44,861 / 51,540 tok/s | 4.09 / 3.56 for 500M |
| T4 throughput, hybrid | **MISSING** | - |
| Phase 3 realized 500M spend (incl. reclaim + eval stall) | 10.38 CU | the honest worst case |

The realized Phase 3 number is the cautionary anchor: the projection was
6.59 CU, the run realized 10.38 CU because of one VM reclaim and a long eval
stall. Plan with the projection but hold a reserve for the realized delta.

### 1.3 Phase 4b arm options (paid T4)

`v2` means a rerun on the post-audit v2 configuration (dropless capacity,
proto router); `B2_proto_v2` and `B3_v2` are the v2 lineages of the seed-0
`B2_proto` / `B3_fixed` runs recorded at `13ff804`. `B0_asym` is not yet in
the tree - it is priced from the B0/B0_r64 envelope and its prereg must be
pinned before launch. One arm-run = 1,800 steps x 8,192 tokens = 14.75M
tokens, seed 0 unless noted.

| Option | Basis | Wall | CU plan | CU worst |
| --- | --- | --- | --- | --- |
| `B2_proto_v2` s0 | measured 36.6 min | 0.61 h | 0.81 | 0.90 |
| `B3_v2` s0 | measured 36.5 min | 0.61 h | 0.80 | 0.90 |
| `B0_asym` s0 | B0_r64 28.6 min + rank-mix overhead (assumption) | 0.48-0.61 h | 0.63-0.81 | 0.90 |
| Seed-0 subtotal (3 arms) | | 1.6-1.8 h | **2.24-2.42** | 2.70 |
| `s1`/`s2` replication, per arm | 2 x the s0 cost | - | 1.26-1.62 | 1.80 |
| `s1`/`s2` for all 3 arms | 6 arm-runs | 3.2-3.6 h | **4.48** | 5.40 |

Multi-seed priority follows the seed-0 audit: `B0_r64` (clean upper bound)
and `B3_fixed` (best MoE BWT) are worth replicating first, then the proto arm.

### 1.4 `main @ d8a259f` 500M options (paid T4)

All three are full pretraining runs on the current `main` tip (no Phase 4a/4b
harness on main). "500M" means 499,998,720 tokens; `500M->1B` means continuing
from the existing 500M window checkpoint by another 500M tokens (61,035
steps), reaching 1B total. Throughput anchors are the T4 measurements above.

| Option | Anchor | Wall | CU plan | CU worst |
| --- | --- | --- | --- | --- |
| `tmt0` rematch 500M | 44,861 tok/s sustained | 3.10 h | **4.09** | 5.31 (+30%) |
| `window` 500M->1B (+500M) | 27,807-37,244 tok/s | 3.73-4.99 h | **4.92-6.59** | 7.58 (+15% on Phase 3 ref) |
| `window` 1B from scratch | 2 x the above | 7.46-9.99 h | 9.85-13.18 | 15.16 |
| `hybrid` +500M | MISSING; window x 0.95-1.08 (MX150 proxy) | 3.5-5.4 h | **4.68-7.09** | 8.15 |

`hybrid` has no T4 throughput measurement; its plan row is a sensitivity
built from the MX150 ratio (hybrid 2,383-2,699 ms/step vs window 2,506 ms).
A 10-minute T4 micro-benchmark must pin it before it is scheduled - treat
the row as an assumption, not a price.

### 1.5 Scenario totals against the 93.52 CU projection

| Scenario | CU plan | End balance | Above 41.00 abort? |
| --- | --- | --- | --- |
| S0: pre-grant, 4b seed-0 pilot 2.8-3.6 | 2.8-3.6 | 40.72-39.92 | **NO** |
| S1: v2 seed-0 completion (3 arms) | 2.24-2.42 | 91.10-91.28 | yes |
| S2: S1 + `s1`/`s2` replication | 6.72-6.90 | 86.62-86.80 | yes |
| S3: S2 + `tmt0` rematch | 10.81-10.99 | 82.53-82.71 | yes |
| S4: S3 + `window` 500M->1B | 15.73-17.58 | 75.94-77.79 | yes |
| S5: S4 + `hybrid` +500M | 20.41-24.67 | 68.85-73.11 | yes |
| S6: all-in worst case | 29.14 | 64.38 | yes |

The grant covers the entire programme with at least 23.4 CU of margin above
the abort line even in the all-in worst case. No option is ever budget-bound
after Dec 24; discipline matters only for the pre-grant window and for
keeping the reserve intact if the deposit slips.

### 1.6 Priority order and launch gates

1. **P0 - close the 4b audit**: `B2_proto_v2`, `B3_v2`, `B0_asym` seed 0
   (2.24-2.42 CU). Each answers an open question from the seed-0 audit
   (proto vs learned router, spawn/sleep with a working router, rank mix).
2. **P1 - replication**: `s1`/`s2` for `B0_r64`, `B3_fixed`, then `B2_proto`
   (4.48 CU). Seed spread is what turns a single-arm delta into a claim.
3. **P2 - architecture rematch**: `tmt0` 500M on the same recipe (4.09 CU).
   Cheapest 500M option and the only arm with a measured T4 throughput.
4. **P3 - scaling curve**: `window` 500M->1B (4.92-6.59 CU).
5. **P4 - hybrid**: only after a T4 micro-benchmark replaces the MISSING
   throughput; otherwise the row stays an assumption (4.68-7.09 CU).

Launch gate, before every option (no exceptions):

- `colab usage` live; `Active assignments: 0` before starting.
- `balance - worst_case >= 41.00 CU`; skip the option if not.
- The 40.00 CU floor is never crossed, even mid-run: the harness pre-regs an
  unconditional stop.
- Paid runs are T4/Colab only. The MX150 is never a paid target.
- If the Dec 24 deposit has not landed, fall back to the pre-grant rule: one
  or two arms (<=1.8 CU) fit above the abort line; everything else waits.

## 2. `synth_fact_eval`: consolidated breakdown

### 2.1 Composition (audited from `data/phase4a/synth_fact_eval.txt`, 36,485 B)

| Item | Count | Domains |
| --- | --- | --- |
| Held-out fact cards | 64 | T1 22 / T2 21 / T3 21 |
| Queries | 256 | T1 88 / T2 84 / T3 84 |
| `exact_span` queries | 128 | 2 per fact; gold is the 8-hex value |
| `generation` queries | 128 | 2 per fact; gold is the code or the entity |

Per domain and kind: T1 44 exact_span + 44 generation, T2 42 + 42,
T3 42 + 42. Every query is `prompt + " "` context with the gold continuation.
The facts are held out by construction: `synth_fact_eval` cards never occur in
`synth_train.txt` (registry draws fresh entities/codes/values).

### 2.2 Exact-span vs generation - two different rulers, one file

- **Primary CE ruler** (`score_synth_fact_eval`): every query, both kinds, is
  teacher-forced and scored as cross-entropy over its gold bytes only. Gold
  bytes: `exact_span` is always 8 B (128 x 8 = 1,024 B); `generation` is 5-15 B
  (mean 8.2, 1,049 B total; 64 golds are codes at exactly 7 B, 64 are entity
  names at 5-15 B, mean 9.39). Total scored gold =
  2,073 B. The reported `bpb` / `fact_bpb` is the mean over all 256 queries,
  with `by_kind` and `by_domain` breakdowns in the artifact.
- **Secondary generation-recall ruler** (`generation_recall`): greedy decode
  of the same queries through the serving path; exact match / prefix recall /
  prefix fraction. It is NOT part of the bpb aggregate. Measured ~0 for
  A0/A1/A2 - the held-out facts are unlearnable from the prompt alone, so this
  ruler does not discriminate arms at this scale.
- No truncation applies: the longest prompt + space + gold is **69 B**, far
  below any eval limit, so all 256 queries are always scored in full.
- Reference: A0 (frozen base) `synth_fact_eval` bpb **6.80486**.

### 2.3 A4 caveat (120 KB)

A4 (retrieval-only) ran with `--max-eval-bytes 80,003` - the CE ruler's
minimum slice (3 x 20,001 B disjoint slices) - not the 120,000 B used by every
other arm. The 120,000 B re-run was attempted on rima and **timed out at
300 s (exit 124)**; A4 therefore remains at 80,003 B
(`A4_REMAINS_80003_SKIPPED`, the 80,003 B run itself took 2,103.85 s).

Consequences, stated precisely:

- A4's T1/T2/T3_eval, `fw_retain_eval`, `eval/` and `eval_shift/` bpb are
  scored on a different byte slice than the other arms and are **not
  comparable** - never quote them in the same column as A0-A3.
- `synth_fact_eval` is **not** bounded by `--max-eval-bytes` (all 256 queries
  are always scored), so A4's synth-fact numbers are comparable; the caveat is
  about the eval blobs, not the synth ruler.
- Any table that includes A4 must carry the caveat inline or leave the row
  marked `80,003 B - not comparable`.

### 2.4 `MergedServingModel` reload contract: `proto_centroids` + slot locks

Shipped behavior at `13ff804` (`src/tmt3/moe/serving.py`):

1. refuses an inactive expert (`active_mask[expert_index] == 0`) - the first
   lock check;
2. `infer_pretrain_config` accepts **window arms only**;
3. builds a seeded scratch `ArmModel`, moves it to the source device/dtype;
4. copies only source `state_dict()` entries **not** starting with `moe.`
   (base weights; experts and router are never copied);
5. folds one expert's A/B into qkv (offset slices), o, gate, up, down;
6. `forward` runs the scratch model.

It never touches `proto_centroids`, `proto_counts`, `proto_filled`,
`proto_probation`, `active_mask`, or `SlotManager`. That is a real gap for the
proto and slot arms:

- **Proto bank is not a parameter.** `MoERouter` in proto mode has
  `proj = None`, and the centroid bank/counters are registered buffers.
  `export_router_state()` / `hotswap_router_()` iterate `named_parameters()`
  only, and `package.py` packs only `moe.router.*` parameters - so a
  `B2_proto` / `B3_fixed` package has no router tensors at all and loading it
  raises `package carries no router tensors`. The learned routing state is
  silently absent.
- **`active_mask` is `persistent=False`.** It is deliberately absent from
  `state_dict()`; a freshly built stack starts with all slots active and an
  empty bank, so routing there would claim slot 0 or take `argmax` over an
  all-masked (`-inf`) bank - wrong even when the folded expert weights are
  right.
- **Slot mode indexes by physical slot, not expert id.** With `S < K`,
  `ExpertStack` tensors hold whichever expert `SlotManager` swapped in;
  `assignment` / `slot_of` are authoritative and evicted experts live in
  `host`. Folding `expert_index` without resolving it can fold the wrong
  expert, and a concurrent `ensure()` can evict the slot mid-decode.

Required reload contract before serving a proto/slot arm:

1. **Quiesce** - no forward, optimizer step or spawn in flight;
   `slots.flush()` first so resident slots match the host snapshots.
2. **Restore in place, in order, on the source stack** (never on the merged
   scratch - it has no MoE stack and does not route): `proto_centroids`
   (`(K, d_model)` float32), `proto_counts` (int64), `proto_filled` (bool),
   `proto_probation` (int64), then `active_mask` on both the stack and the
   router. `copy_` only: never assign, never reallocate. Assert every buffer
   `data_ptr` before and after (the compiled graph depends on it). Validate
   every shape/dtype/device first, then copy; a mismatch raises and leaves
   the destination untouched (all-or-nothing).
3. **Resolve and lock** - `slot = slot_of[expert]`; if `-1`,
   `ensure([expert])` then flush again. **Lock** that slot set for the served
   model's lifetime; `ensure()` must refuse to evict a locked slot (a
   `SlotCapacityError` is preferable to silent eviction).
4. **Validate** - `stack.active_mask[expert]` is true and
   `slot.assignment[slot] == expert`; abort otherwise.
5. **Fold** - construct `MergedServingModel` with the resolved slot and the
   restored stack.
6. **Serve read-only** - during wake serving the bank is never updated
   (`proto_assign(update=False)`) and no slot is swapped, so decode is
   bit-reproducible.
7. **Teardown** - unlock, flush slots back to host, drop the merged model.
8. **Packaging** - persist a `proto_router` record (centroids, counts,
   filled, probation, active mask) plus the slot->expert assignment next to
   `moe.router.*`; never rely on `named_parameters()` alone.

Acceptance tests to add with the implementation: a package -> live-stack
round trip that keeps every `data_ptr` and re-routes replay documents to the
same slots; a slot-mode merged-serving parity check against the unmerged
hooked forward (today only non-slot window parity is tested).

## 3. Offline CPU data audit: shards 001/002 + synth facts

Method: blank-line document split (`parse_documents`), sha256 per document for
exact duplicates, line Counter for repeats, and the 1,024-byte `seq_len`
window as the truncation threshold. The `wave2_sample` directory was never
read. The FineWeb parquet shards themselves are not retained locally (ADR
0016: no corpora in git; no FineWeb parquet cache is present), so the audit
runs on the **staged Phase 4a derivatives** whose manifest provenance records
the source shard, row range and document-id digest. Both file sha256 values
match `phase4a_manifest.json` exactly, so the audited bytes are the pinned
bytes.

### 3.1 FineWeb-Edu shard derivatives

| Stat | `fw_replay` (shard 001, rows 0-672) | `fw_retain_eval` (shard 002, rows 0-405) |
| --- | --- | --- |
| File bytes / sha256 | 3,498,824 / `828671ba...` | 1,796,003 / `b76bf9e5...` |
| Documents | 673 | 406 |
| Doc bytes (sum) | 3,497,480 (+1,344 separators) | 1,795,193 (+810 separators) |
| Doc length min / p50 / p90 / p99 / max | 356 / 3,423 / 10,535 / 34,882 / 47,201 | 310 / 2,383 / 9,490 / 33,315 / 54,232 |
| Mean doc length | 5,196.85 B | 4,421.66 B |
| Duplicate documents | **0** | **0** |
| Docs > 1,024 B (`seq_len`) | **625 / 673 (92.9%)**, 3,463,258 B (99.0% of doc bytes) | **348 / 406 (85.7%)**, 1,751,226 B (97.6%) |
| Repeated non-empty lines | 44 kinds, 83 extra instances, max repeat 14 | 21 kinds, 31 extra instances, max repeat 7 |
| Eval-ruler truncation | n/a (training pool) | 120,000 / 1,796,003 = **6.68%** of the blob is scored |

Notes:

- **Duplicates**: no exact duplicate documents in either shard derivative, so
  the replay pool has no intra-pool repetition. Line repeats are boilerplate
  (max 14 copies of one line), not document duplication.
- **Cross-set overlap**: 0 shared document sha256 between replay and retain
  (Gate A1's `exact_hits == 0`); only 2 non-empty boilerplate lines are shared.
- **Truncation**: the stream samples 1,024-byte windows from concatenated
  bytes (`read_window`), so a long document is not dropped - it spans several
  windows. The 92.9% / 85.7% "> 1,024 B" rows mean almost every document is
  seen across window boundaries; only 48 replay / 58 retain documents fit in
  one window. On the eval side the CE ruler scores 3 x 20,001 B interleaved
  slices inside the first 120,000 B, i.e. 6.68% of the retain blob.
- **Stream reuse** (audit arithmetic, per arm): replay is 25% of 14,745,600
  tokens = 3,686,400 B over a 3,497,480 B pool = **1.05 passes** per arm;
  synth is 10% = 1,474,560 B over the 207,572 B stream = **7.10 passes** per
  arm. The synth cards are therefore heavily repeated while replay is barely
  over one pass - worth remembering when reading synth-fact numbers.

### 3.2 Synthetic facts

| Stat | `synth_train.txt` | `synth_fact_eval.txt` |
| --- | --- | --- |
| File bytes / sha256 | 223,820 / `61549de1...` | 36,485 / `42bf8b2a...` |
| Records | 1,080 cards (360/domain) | 64 cards + 256 queries |
| Stream bytes (text field only) | 207,572 | n/a |
| Text length min / p50 / p90 / p99 / max | 169 / 190 / 206 / 216 / 222 | max prompt+gold 69 |
| Mean text length | 191.2 B | n/a |
| Duplicate texts | **0** | **0 duplicate prompts** |
| Distinct codes / values / bindings | 1,080 / 1,080 / 1,080 | n/a |
| Records > 1,024 B | **0** | **0** |

Determinism cross-check: `tools/make_synth_facts.py --check` regenerated both
files and the regenerated sha256 values equal the staged ones byte for byte
(`61549de1...` train, `42bf8b2a...` eval), so the audited synth data is exactly
what the committed generator produces at seed 0.

## 4. Verification for this lane (0 CU)

| Check | Command | Result |
| --- | --- | --- |
| Secrets / corpora / blobs | `tools/check_secrets.sh` | **OK** (rc 0) |
| Shell syntax | `bash -n tools/phase4b_t4_run.sh` | OK |
| CPU unit suite (CUDA hidden) | `CUDA_VISIBLE_DEVICES="" pytest` with `TMT_TORCH_SITE` = offline torch CPU site | **789 passed, 4 skipped, 0 failed** (648.59 s) |
| Synth determinism | `make_synth_facts.py --check` | PASS, byte-identical |
| Colab usage | `colab usage` | **42.97 CU, 0.00/hr, Active assignments: 0** |

The test run used the CPU build of torch (`2.14.0+cpu`) with
`CUDA_VISIBLE_DEVICES=""`, so every CUDA test skipped (4 skips) and no GPU was
touched. The 4 skips are the CUDA-only cases; there were no failures.

## 5. Open items this note does not resolve

- `B0_asym` has no definition or prereg in the tree yet; its price is an
  envelope, not a pre-registration.
- `hybrid` T4 throughput is MISSING; do not schedule it from this note.
- The proto/slot serving reload contract (section 2.4) is a specification,
  not an implementation; `MergedServingModel` still supports window non-slot
  serving only.
- `A4` stays at 80,003 B until a 120,000 B run is authorized and completes.
