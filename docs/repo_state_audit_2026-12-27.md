# Repo, Worktree & HF State Audit (`2026-12-27`)

- **Audit Branch:** `wip/phase5-prep-0cu-audit` (branched from `9effc9b5`; **0 deletions performed**)
- **Scope:** Read-only inventory across `archlinux`, `rima`, `agroaudit`, `bakali1/p4b-verify-scratch`, `bakali1/tmt3-check-points` (list-only), and `docs/adr/*` vs `src/tmt3/`.
- **PR Status:** ADR-0006 unmerged PR opened at `https://github.com/bakali1/tmt-v3/pull/18` (`wip/adr0006-gap-to-joint @ 173aaae` → `main @ cf70d1d0`).

## 1. Remote Branches vs `origin/main` (`cf70d1d0`)

| SHA | Date | Behind/Ahead | Branch | Status / Recommendation |
|---|---|---:|---|---|
| `5dbc259` | 2026-12-27 | `0/4` | `origin/wip/phase5-sprint-dec27` | **ACTIVE** — Mission C sprint work; keep |
| `173aaae` | 2026-12-27 | `0/4` | `origin/wip/adr0006-gap-to-joint` | **ACTIVE** — Unmerged PR #18; keep |
| `0fb8c30` | 2026-12-26 | `0/1` | `origin/docs/phase3-report` | Unmerged doc commit; review/merge or close |
| `cf70d1d` | 2026-12-26 | `0/0` | `origin/main` | Default mainline |
| `176eb6f` | 2026-12-26 | `1/0` | `origin/chore/p35-b2-frozen-slots-consolidate` | Merged via PR #16; safe to prune later |
| `55f475d` | 2026-12-26 | `19/8` | `origin/wip/p35-w2a-unconfounded-s1` | Superseded by PR #16; archive tag or prune |
| `9a2d902` | 2026-12-26 | `19/8` | `origin/wip/p35-wave2b-synthfix` | Superseded by PR #16; archive tag or prune |
| `397dc13` | 2026-12-26 | `19/6` | `origin/wip/p35-wave2-locked-slots` | Superseded by PR #16; archive tag or prune |
| `bf05984` | 2026-12-26 | `19/4` | `origin/wip/p35-overnight-main` | Superseded by PR #16; archive tag or prune |
| `8f1dbb9` | 2026-12-25 | `19/2` | `origin/feat/phase35-lora-upcycle` | Historical Phase 3.5; tag or keep read-only |
| `0cf4522` | 2026-12-25 | `13/0` | `origin/docs/append-path3-phase35-results` | Fully merged into `main`; safe to prune later |
| `3a6cf51` | 2026-12-25 | `17/0` | `origin/fix/fused-adamw-resume-step-device` | Fully merged (PR #14); safe to prune later |
| `358efa6` | 2026-12-25 | `19/3` | `origin/feat/path3-backbone-bakeoff` | Unmerged Path 3 experiment; keep or tag |
| `6bad51f` | 2026-12-25 | `19/0` | `origin/wip/phase4b-v2` | Fully merged into `main`; safe to prune later |
| `69cd658` | 2026-12-23 | `36/1` | `origin/wip/phase4b-docs` | Stale 1-commit doc branch; inspect & prune |
| `13ff804` | 2026-12-22 | `36/0` | `origin/wip/phase4b-moe` | Fully merged into `main`; safe to prune later |
| `c207128` | 2026-12-21 | `47/2` | `origin/wip/phase4-cl` | Stale Phase 4 CL branch; tag or prune |

## 2. Three-Host Worktree Inventory (Read-Only, 0 Deletions)

### `archlinux` & `rima` (shared filesystem: `/home/baku/programing/opensource/new-llm/tmt3`)
- **Total worktrees:** `33` (`3` detached, `2` clean, `31` dirty).
- **Root repo (`main @ 083effc9`):** ahead `1` of `origin/main` (local merge commit `083effc`), `2` untracked result directories (`results/path3_bakeoff/`, `results/phase35/`). Do **not** overwrite or reset.
- **Active sprint worktrees:**
  - `t3-0d1408ca-55ab6450ff315d3f`: Mission A (this audit branch `wip/phase5-prep-0cu-audit`).
  - `t3-376b25e5-db7596b7cd5e189d`: Mission B (`t3/sub-orchestrator-mission-b-bug-audit`, `9effc9b5`).
  - `t3-d5312e1c-1653cf01259691b4`: Mission C (`wip/phase5-sprint-dec27`, `5dbc259c`, active edits).
  - `t3-65be68c3-d940b8ce07efb4cd`: holds local `refs/heads/wip/adr0006-gap-to-joint @ 9effc9b5` (**do not remove** while PR #18 is open).
- **Stale / cleanup candidates (deferred — 0 deleted):**
  - `15` linked worktrees pinned at `d8a259f2` (Phase 0–4 recon/review threads; only untracked `.venv` & `data` symlinks).
  - `3` detached worktrees: `.t3/worktrees/tmt3/main` (`e4039698`), `t3-a03e0e8a-77dc1781ef8190d6` (`1dee7078`), `t3-d6e8bbb3-07c90b1dc80c3485` (`6bc919b0`).
  - `5` superseded Phase 3.5/4b worktrees (`t3-089766c0`, `t3-0f1f45e1`, `t3-99868cc1`, `wip-p35-overnight-wave1`, `fix-phase4b-calib-cache`).
  - `2` clean read-only/main worktrees (`t3-f8d97a31`, `.t3/worktrees/tmt3/main`).

### `agroaudit` (`/home/baku/project/new-llm/tmt-v3`)
- **Host health:** `Mem: 3.7Gi total, 2.6Gi used, 1.1Gi available`; `Swap: 5.5Gi total, 1.0Gi used`; `/proc/pressure/memory`: `some avg10=0.00 avg60=0.34 avg300=0.25`, `full avg10=0.00 avg60=0.29 avg300=0.21`.
- **Total worktrees:** `5` (all thin & clean of `.venv`/`data`/`.npz`):
  - `/home/baku/project/new-llm/tmt-v3`: `e403969 [main]` (behind `origin/main` by `12`).
  - `t3-45e17d91-be7e524f8f078451`: `03bc1c4 [wip/adr0006-gap-to-joint]` (behind `origin/wip/adr0006-gap-to-joint` by `3` after PR #18 push).
  - `t3-c70a6a57-db3e8a9d02fa1335`: `e55c323` (detached HEAD).
  - `t3-d45ab515-bef4bfa5a5eb4ee0`: `cf70d1d [t3/launch-stage-2-paid-t4-supervisor-on-1]`.
  - `/tmp/opencode/wt-p35-wave2b-synthfix`: `4dc39a0 [wip/p35-wave2b-synthfix]`.

## 3. HuggingFace Repository Inventory (Read-Only)

### `bakali1/p4b-verify-scratch` (`106` files, `1,352.2 MB` total)

| Prefix | Files | Bytes | MB | Notes |
|---|---:|---:|---:|---|
| `p4b-v2-s0-runs` | 15 | 604,663,154 | 604.66 | Largest prefix; Phase 4b v2 run artifacts |
| `phase35_l6fix_stage` | 2 | 394,967,934 | 394.97 | Staging blob(s); verify before pruning |
| `p4b-s0-runs` | 12 | 218,389,932 | 218.39 | Phase 4b seed-0 pilot |
| `adr0006_gap_to_joint` | 20 | 74,207,099 | 74.21 | Active PR #18 evidence (5 runs + 5 bundles) |
| `<root>` | 10 | 31,039,917 | 31.04 | Misc root files |
| `phase35_wave2b_synthfix` | 8 | 21,597,368 | 21.60 | PR #16 evidence |
| `phase35_w2a_unconfounded_s1` | 9 | 1,903,374 | 1.90 | PR #16 evidence |
| `phase35_l6fix_results_r3b` | 11 | 1,839,192 | 1.84 | Phase 3.5 `r3b` results |
| `phase35_wave2_locked_slots` | 9 | 1,807,301 | 1.81 | PR #16 evidence |
| `phase35_overnight_dec26` | 9 | 1,794,650 | 1.79 | Phase 3.5 Wave 1 results |
| `phase35_l6fix_results_r3` | 1 | 1,693 | 0.00 | Tiny r3 metadata |

### `bakali1/tmt3-check-points` (list-only, read-only — `101` files, `19.05 GB`)
- `blobs/`: `49` files (`19,036,732,780 B` / `19,036.73 MB`).
- `manifests/`: `49` files (`11,413 B`).
- `phase3-smoke-bw/`: `1` file (`10,485,760 B` / `10.49 MB`).
- `refs/`: `1` file (`237 B`).
- `<root>`: `1` file (`6,441 B`).

## 4. `docs/adr/*` vs `src/tmt3/` Drift Summary

- **ADRs 0001–0018 (`accepted`):** Generally aligned with `src/tmt3/` (`param_roles.py`, `contamination.py`, `ce_ruler.py`, `cl_ruler.py`, `checkpoint_hub.py`, `RESULTS.md` append-only).
- **ADRs 0019–0027 (`proposed - default pinned, locks at the gate`) & 0028 (`proposed`):**
  - **ADR-0027 (expert config):** Draft specifies `430,080` params/expert (`down_proj` × 12 + window `o_proj` × 3, `r=16`) and has a minor arithmetic typo (`16 × 430,080 = 6,880,000`, exact product `6,881,280`). Actual code uses 7 linear targets/layer (`174,080/layer`): `2,088,960` full-depth (`src/tmt3/moe/arms.py:65` `A3_ADAPTER_PARAMS`) and `1,044,480` split-L6 (Phase 3.5 / ADR-0006). Amended in PR #18 (`173aaae`).
  - **ADR-0028 (checkpoint mirror):** Matches `src/tmt3/checkpoint_hub.py` + `src/tmt3/train/sync_hook.py` + `bakali1/tmt3-check-points` content-addressed layout.
  - **Empty scaffold packages:** `src/tmt3/experts/` and `src/tmt3/serve/` contain only `__init__.py` (active expert/serving code lives in `src/tmt3/moe/`).
  - **Gate lock-in gap:** ADRs `0019–0028` are still marked `proposed` despite Phase 0–3.5 gates having already selected windowed-transformer + split-L6 proto routing; recommend a dedicated status-lock PR after PR #18 merges.

## 5. Top Cleanup Recommendations (Deferred — 0 Deletions Executed)

1. **Prune `5` already-merged remote branches** (`chore/p35-b2-frozen-slots-consolidate`, `docs/append-path3-phase35-results`, `fix/fused-adamw-resume-step-device`, `wip/phase4b-v2`, `wip/phase4b-moe`) after verifying no active worktrees track them.
2. **Archive/tag then remove `15` stale `d8a259f2` linked worktrees** + `3` detached worktrees on `archlinux`/`rima` (reduces 33 → ~10 active worktrees; note `.venv`/`data` symlinks only).
3. **Sync `agroaudit` `main`** (`e403969` → `cf70d1d0`, behind 12) and remove `/tmp/opencode/wt-p35-wave2b-synthfix` once confirmed unneeded.
4. **Review `bakali1/p4b-verify-scratch/phase35_l6fix_stage/` (`394.97 MB`)** for archival/removal — largest non-active staging prefix.
5. **Reconcile root `main @ 083effc`** (`ahead 1` local merge commit) and decide whether `results/path3_bakeoff/` & `results/phase35/` belong in HF scratch before syncing root `main` to `origin/main`.
6. **Leave `bakali1/tmt3-check-points` untouched** (`49` blobs / `19.04 GB`) except optionally reviewing the `10.49 MB` `phase3-smoke-bw/` smoke file.
