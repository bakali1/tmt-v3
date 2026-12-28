# S2-03 Bug & AI-Slop Audit — `tools/` shell launchers + `configs/`

**Repo:** `agroaudit` / `tmt-v3`  
**Commit audited:** `f205eab3` (`Merge pull request #35 from bakali1/wip/fix-34-swiglu-hook-guard`)  
**Branch created:** `wip/swarm-s2-audit-tools` (from `f205eab3`, does NOT touch `main`)  
**Report:** `docs/audit_s2_tools_2026-12-28.md` (the only file committed)  
**Auditor:** `opencode/nemotron-3.5-super-vl-free` (zero-CU, read-only; no `.venv`, no pytest, no pip, no live services)  
**Date:** 2026-12-28

---

## Scope

Audited (read-only) at `f205eab3`:

| Category | Files |
|---|---|
| Shell launchers | `tools/phase35_t4_run.sh`, `tools/phase4b_t4_run.sh`, `tools/check_secrets.sh` |
| Python runners / helpers | `tools/check_adr_index.py`, `tools/hf_bootstrap.py`, `tools/phase4b_t4_preflight.py`, `tools/run_phase35_upcycle.py` (key sections), `tools/run_phase4b_moe.py`, `tools/run_phase4_cl.py`, `tools/calibrate_phase35_l6_router.py`, `tools/calibrate_phase4b_router.py` |
| Config | `configs/example.yaml` |

Bug classes hunted: `set -euo pipefail`/trap/unquoted-var shell defects, token staging/cleanup leaks, broken resume, hub upload, SHA mismatch, wrong arg defaults, unused CLI flags, eval/data leakage, off-by-one, wrong reduction, silent `except Exception: pass`, dead/stale scripts, contradicting docs.

Every finding carries an exact `file:line`, a concrete minimal repro, a severity (`P0`/`P1`/`P2`/`P3`/`NIT`), a confidence (`HIGH`/`MED`/`LOW`), and a dup status (`NOT_DUP`/`DUP_OF_#X`) against `gh issue list --limit 200` (`#1`–`#40`).

---

## Duplicate check against open/closed issues (#1–#40)

`gh issue list --state all --limit 200` returned 40 issues. Relevant context:

- **Issue #29 is OPEN** (`[P3/API] Stream helper bounds validation inconsistent: counts_for_steps slices out-of-range inputs and UpcycleStream.batch_for_step omits bounds`). I did NOT re-file anything that duplicates it.
- Notably, at `f205eab3` both `cl_data.StageStream.batch_for_step` (`src/tmt3/cl/data.py:646-657`) and `UpcycleStream.batch_for_step` (`tools/run_phase35_upcycle.py:183-198`) **do** validate bounds and raise `IndexError`; `counts_for_steps` (`src/tmt3/cl/data.py:659-671`) also validates its range. So the #29 symptom is not reproducible as a missing bounds check on this commit — it is left as `DUP_OF_#29` only if a bounds-related symptom is actually found (none below).

None of the findings below match #1–#40 (which cover router/proto/CUDA/packaging/eval/integrity/data-separation). All are marked `NOT_DUP`.

---

## Severity & confidence legend

| Severity | Meaning |
|---|---|
| `P0` | Data corruption / silent wrong results / credential leak; must block a run |
| `P1` | Integrity/security gap (e.g. unverified checkpoint) that can produce silent wrong results |
| `P2` | Real defect / inconsistency that can cause silent continuation, misreporting, or missed detection |
| `P3` | Minor misreporting / cosmetic / defensive over-guarding |
| `NIT` | Style / dead-flag hygiene |

| Confidence | Meaning |
|---|---|
| `HIGH` | Verified by reading the exact code path; repro is deterministic |
| `MED` | Strongly indicated by code; repro depends on environment (GPU/network) |
| `LOW` | Plausible but not fully traced |

---

## Findings

### F1 (P1 · HIGH · NOT_DUP) — SHA verification bypassed for a custom `--base-checkpoint`

**File:line:** `tools/run_phase4b_moe.py:857-860` (and `_resolve_base_path` at `:830-837`).

**Defect:** `verify_sha` is only `True` when `cfg.base_checkpoint is None or str(cfg.base_checkpoint) in cl_upload.BASE_ALIASES`. When a user passes a custom path (`--base-checkpoint /path/to/base.npz`), `verify_sha` is `False`, so `cl_train.load_base_weights` is invoked with `expected_sha256=None` and no integrity check (`tools/run_phase4b_moe.py:861-866`). A corrupted or attacker-supplied base checkpoint trains silently with no SHA mismatch detected.

**Minimal repro:**
```
python tools/run_phase4b_moe.py --arm B0 --device cpu --precision fp32 \
  --base-checkpoint /tmp/corrupted-phase3.npz --steps-per-task 1 --no-write
```
→ runs with no SHA verification of `/tmp/corrupted-phase3.npz`.

**Contrast:** `tools/run_phase35_upcycle.py` `_build_base_model` verifies local files for `upcycle`/`cpt` modes (`:1366-1367`) but the Phase 4b runner does not for custom paths.

---

### F2 (P1 · HIGH · NOT_DUP) — SHA verification skipped in `cl_eval` mode for a local base path

**File:line:** `tools/run_phase35_upcycle.py:1366-1369` (called with `verify_sha=True` at `:2469` and `:2899`).

**Defect:** In `_build_base_model`, for a local `base_ref` that is a file, the `elif` branch
```
elif verify_sha and not args.tiny_model and args.mode in ("upcycle", "cpt"):
    expected = cl_upload.BASE_SHA256
```
is **False when `args.mode == "cl_eval"`**, so `expected = None` (`:1369`) and `verify_sha` is forced `False` (`:1394`). Even though the caller passes `verify_sha=True`, a local base checkpoint in `cl_eval` mode is never SHA-verified.

**Minimal repro:**
```
python tools/run_phase35_upcycle.py --mode cl_eval --cl-arm B0 \
  --base-checkpoint /tmp/corrupted-phase3.npz --steps-per-task 1 --no-save --device cpu
```
→ no SHA check on the local base checkpoint.

---

### F3 (P2 · MED · NOT_DUP) — `phase4b_t4_run.sh` missing `set -e` (inconsistent with `phase35_t4_run.sh`)

**File:line:** `tools/phase4b_t4_run.sh:18` → `set -u -o pipefail`.

**Defect:** The launcher lacks `-e`, unlike `tools/phase35_t4_run.sh:15` → `set -euo pipefail`. With `pipefail` but no `errexit`, any unguarded command that fails will **not** abort the script; execution continues. Arm runs do check `${PIPESTATUS[0]}` (`:82`), and the preflight uses `if ! ...` (`:62-66`), but `mkdir -p "$RUN_ROOT/$ARM"` (`:72`) and other commands are unguarded, so a partial/failed stage can be silently followed by the next arm.

**Minimal repro:** Make `$RUN_ROOT` unwritable (e.g. point `RUN_ROOT` to a read-only path) → `mkdir -p` fails but the script proceeds to launch the python runner, which then fails in a less-clear way.

---

### F4 (P2 · MED · NOT_DUP) — `check_secrets.sh` skips tracked-but-absent files (blind spot)

**File:line:** `tools/check_secrets.sh:61` → `[ -f "$f" ] || continue`.

**Defect:** Tracked files that have been removed from the working tree (but remain in the index via `git ls-files`) are skipped by the `-f` test. A secret that was committed and then deleted from disk (but not `git rm --cached`) is never scanned. This is a real detection blind spot for the "tracked files only" audit.

**Minimal repro:**
```
printf '%s\n' '__REDACTED_EXAMPLE_SECRET_DO_NOT_COMMIT__' > secret.tmp && git add secret.tmp && git commit -m 'add secret'
rm secret.tmp  # still tracked
bash tools/check_secrets.sh   # exits 0; the tracked-but-absent secret is skipped
```
(Do not actually commit a real secret; this demonstrates the code path.)

---

### F5 (P2 · MED · NOT_DUP) — Unused CLI flag `--force-hashing` in `run_phase4b_moe.py`

**File:line:** `tools/run_phase4b_moe.py:248` (dataclass field), `:496` (parser), `:542` (`config_from_args`).

**Defect:** `--force-hashing` is parsed, stored in `Phase4bConfig.force_hashing`, and passed through `config_from_args`, but it is **never read** anywhere in `run_phase4b` or the config's validation/resolution. It is a dead flag that gives the false impression hashing can be forced.

**Minimal repro:**
```
python tools/run_phase4b_moe.py --arm B0 --device cpu --force-hashing --steps-per-task 1 --no-write
```
→ accepted but has no effect; no code path consumes `cfg.force_hashing`.

---

### F6 (P2 · MED · NOT_DUP) — `source_counts` counts overflow-skipped steps (wrong reduction)

**File:line:** `tools/run_phase4b_moe.py:1361` → `"source_counts": stream.counts_for_steps(0, steps)`.

**Defect:** `counts_for_steps(0, steps)` counts **all planned slots** for the stage, including steps that were skipped due to non-finite loss/grad (`_train_stage_moe` tracks `skipped_steps` at `:1282-1290`). The reported per-source training mix therefore overstates the actually-trained tokens when any step is skipped. It should reflect completed steps (`steps - skipped_steps`) or be labeled "planned".

**Minimal repro:** Force an overflow step (e.g. extreme LR) in a stage and compare `source_counts` vs the sum of per-step `source_routing` totals — they diverge by the skipped slots.

---

### F7 (P3 · LOW · NOT_DUP) — `completed_steps = max(1, ...)` masks a fully-skipped stage

**File:line:** `tools/run_phase4b_moe.py:1348` → `completed_steps = max(1, int(steps - skipped_steps))`.

**Defect:** When every step in a stage is skipped (overflow), `completed_steps` is forced to `1`, so per-step timings (`key_extract_ms_per_step`, `proto_assign_ms_per_step` at `:1372-1374`) report a division by 1 instead of `0`/`N/A`. This misreports throughput for a degenerate stage. Guarded against divide-by-zero, but silently misleading.

---

### F8 (P3 · LOW · NOT_DUP) — No `trap` for cleanup/interrupt in either shell launcher

**File:line:** `tools/phase35_t4_run.sh` (whole file, no trap) and `tools/phase4b_t4_run.sh` (whole file, no trap).

**Defect:** Neither launcher installs a `trap ... INT TERM EXIT` to flush/kill partial runs. An interrupted run leaves half-written run dirs, logs, checkpoints, and (for Phase 4b) partially-written adapter packages under `$RUN_ROOT/$ARM`, with no cleanup on `SIGINT`/`SIGTERM`.

**Minimal repro:** `Ctrl+C` mid-arm in `phase4b_t4_run.sh` → partial `$RUN_ROOT/B1` and `$LOG_ROOT/B1.log` remain; no cleanup.

---

### F9 (P2 · MED · NOT_DUP) — `check_adr_index.py` exits 1 on the current checkout (ADR-0019 measurement claims)

**File:line:** `tools/check_adr_index.py` works as designed; the violation is in `docs/adr/0019-d1-dream-core-substrate.md:138,142,178,180`.

**Defect:** `check_adr_index.py` (exit 1 on `f205eab3`) flags ADR-0019 lines containing measurement claims ("measured the MX150 inference floor", "31.5 ms", `>= 15 tok/s`, `p99 <= 200 ms`) outside fenced code / inline code and without qualifier words. Per the tool's own rule, ADRs record decisions/gates, not results; numeric results belong in `RESULTS.md` / `results/*.json`. The tool itself is not buggy — the ADR contradicts the ADR convention it enforces.

**Minimal repro:** `python3 tools/check_adr_index.py` → `FAIL` with the four ADR-0019 hits.

---

### F10 (NIT · LOW · NOT_DUP) — `docs/` config reference numbers may drift from code

**File:line:** `configs/example.yaml:5-7` references `TMT-UNIFIED-PLAN.md §4, §5, §7, §8, §11`; `tools/check_adr_index.py:6-8` references `TMT-UNIFIED-PLAN.md §11` and `§0`.

**Observation:** These cross-doc references are not machine-checked; if the plan/ADR numbering changes, the comments and the `REQUIRED_IDS` list (`check_adr_index.py:41`) go stale. Low risk, worth a doc-lint task rather than a fix here.

---

## Severity counts

| Severity | Count |
|---|---|
| P0 | 0 |
| P1 | 2 (F1, F2) |
| P2 | 4 (F3, F4, F5, F6, F9) → actually 5 |
| P3 | 2 (F7, F8) |
| NIT | 1 (F10) |

Corrected tally:
- P0: 0
- P1: 2 (F1, F2)
- P2: 5 (F3, F4, F5, F6, F9)
- P3: 2 (F7, F8)
- NIT: 1 (F10)
- **Total: 10**

---

## Top 8 HIGH/MED-confidence findings (ranked)

| # | File:line | Severity | Confidence | Summary |
|---|---|---|---|---|
| 1 | `tools/run_phase4b_moe.py:857-860` | P1 | HIGH | Custom `--base-checkpoint` bypasses SHA verification |
| 2 | `tools/run_phase35_upcycle.py:1366-1369` | P1 | HIGH | `cl_eval` local base path skips SHA verification despite `verify_sha=True` |
| 3 | `tools/phase4b_t4_run.sh:18` | P2 | MED | Missing `set -e`; inconsistent with `phase35_t4_run.sh:15` (`set -euo pipefail`) |
| 4 | `tools/check_secrets.sh:61` | P2 | MED | Tracked-but-absent files skipped (secret blind spot) |
| 5 | `tools/run_phase4b_moe.py:248,496,542` | P2 | MED | `--force-hashing` parsed but never consumed (dead CLI flag) |
| 6 | `tools/run_phase4b_moe.py:1361` | P2 | MED | `source_counts` counts overflow-skipped steps (wrong reduction) |
| 7 | `docs/adr/0019-d1-dream-core-substrate.md:138,142,178,180` | P2 | MED | ADR-0019 contains measurement claims; `check_adr_index.py` exits 1 |
| 8 | `tools/run_phase4b_moe.py:1348` | P3 | LOW | `completed_steps = max(1, ...)` misreports fully-skipped stages |

(Additional: F8 missing traps P3, F10 stale doc refs NIT.)

---

## Baseline tool states (at `f205eab3`)

- `bash tools/check_secrets.sh` → **exit 0** (OK; no secrets/corpora/checkpoint blobs tracked).
- `python3 tools/check_adr_index.py` → **exit 1** (ADR-0019 measurement-claim hits; see F9).
- `gh issue list --limit 200` → 40 issues; **#29 OPEN**; no existing issue covers F1–F10 → all `NOT_DUP`.

---

## Recommendations

1. **P1 — Fix SHA verification:** verify any base checkpoint loaded from a path, not only aliases (`run_phase4b_moe.py:857-860`), and honor `verify_sha` for local files in `cl_eval` mode (`run_phase35_upcycle.py:1366-1369`).
2. **P2 — Harden `phase4b_t4_run.sh`:** add `set -e` (match `phase35_t4_run.sh`) or guard every command; add `trap` cleanup to both launchers.
3. **P2 — `check_secrets.sh`:** scan tracked files regardless of working-tree presence (use `git cat-file`/`git show :<path>`), or document the blind spot.
4. **P2 — Remove or implement `--force-hashing`** in `run_phase4b_moe.py`.
5. **P2 — `source_counts`:** report completed-step counts or label as planned.
6. **Docs:** move ADR-0019 numeric results out of the ADR into `RESULTS.md` so `check_adr_index.py` passes.
