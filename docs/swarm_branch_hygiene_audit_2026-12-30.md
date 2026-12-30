# Swarm Branch Hygiene & Secret-Scan Audit — 2026-12-30

- **Date:** 2026-12-30
- **Host:** `archlinux`
- **`origin/main` anchor:** `3ff68a86ffc682acd41fef19f2c1dc71016c7e23` (`Merge pull request #57 from bakali1/wip/b2-proto-n-experts`)
- **Branch:** `wip/swarm-s6-hygiene`
- **Base:** `fd5a6a265a3052f4569ac4b93b82cb4cac358ca8`
- **Cost:** `0.00 CU`
- **Mode:** **read-only advisory audit** — no refs, branches, worktrees, `src/`, `RESULTS.md`, or ADR files were modified. Only this report was written.

> **Method.** Every branch was inspected via `git rev-parse`, `git rev-list --left-right --count origin/main...<branch>`,
> `git diff --name-only`, `git ls-tree -r --name-only`, and `git log origin/main..<branch> -- <locked anchors>`.
> For `tools/check_secrets.sh`, a temporary detached worktree (`/tmp/s6_05_scan_wt`) was checked out at each branch tip
> and the branch's **tracked** script was run from that worktree root (identical to `git ls-files`-based scanning);
> the temp worktree was removed afterwards. No branch was fetched, merged, rebased, committed to, or pushed.

---

## §1 Per-branch hygiene & secret-scan (all 16 unique branches)

Counts are vs `origin/main` = `3ff68a86`. "Ahead/behind" = commits only on branch / commits only on `origin/main`.
Forbidden extensions checked: `*.jsonl`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`, `*.npz`, `*.safetensors`.
Locked anchors checked: `RESULTS.md`, `docs/adr/0019-d1-dream-core-substrate.md`, `docs/adr/README.md`,
`configs/example.yaml`, `docs/notes/phase4a-data-manifest.json`, `docs/notes/phase4b-results-manifest.json`
(checked both tree diff and per-commit `git log origin/main..<branch> -- <anchors>`).

| Branch | PR | Exact SHA | Ahead / Behind | Files changed | Forbidden ext | `check_secrets.sh` (exit / script) | Locked-anchor commits | Status |
|---|---:|---|---:|---:|---:|---|---|---|
| `origin/wip/swarm-s1-backlog` | — | `a8caa803b0707a1d82d2c2c7e3688a3f84f050fc` | 7 / 3 | 4 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s2-bugs-slop` | — | `7fc60fc89fd06e1d633a8fce3f15289a57393ae3` | 7 / 3 | 4 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s3-fuzz-evals` | #67 (Draft) | `9ef0fcd5ba446d9f1f34937379bf47a3e7004f02` *(post-audit tip moved to `87f7e86410d0546bf9283cb922f33943d3ac3bb6`; `merge-tree` vs `origin/main` still exit `0`)* | 8 / 3 | 9 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s3-refill-core-train` | — | `bd3fdddcc4228267d1498f3bdab9e7136d2474b3` | 22 / 3 | 21 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s4-research` | — | `146a817b3bff0167b010847c0a8070fd4df7a02e` | 36 / 3 | 56 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s5-visuals-paper` | — | `f5d9011d9f1958ead050c5807540c865ba309de0` | 15 / 3 | 14 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-s6-hygiene` | — | `fd5a6a265a3052f4569ac4b93b82cb4cac358ca8` | 3 / 3 | 4 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-v1-issue-verify` | — | `80e1101b88def3a6b96063e5915838bea660a41d` | 12 / 3 | 3 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/swarm-hub-dec29` | — | `c069c3281cc24202f2220f33ce0709e505431406` | 28 / 3 | 7 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/fix-p0-p1-p2-guards` | #61 (Draft) | `6b88d192639c91fff7a609938ae5bf368ac4193d` | 2 / 3 | 7 | 0 | 0 / own, **differs from main** | none | CLEAN (see W4) |
| `origin/wip/fix-37-38-39-40-moe-guards` | #62 (Draft) | `d8b8e8b04524f01459cd68cbd899856096398fe2` | 8 / 3 | 5 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/phase5-package-prep` | #63 (Draft) | `94d9d620c08d11b71f8dc559419ffebf96886d63` | 4 / 3 | 2 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/fix-36-triton-hook-guards` | #64 (Draft) | `adc680c096bb679aa6727effcd42f426b40b6bcd` | 3 / 3 | 3 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/fix-48-50-53-bench` | #65 (Draft) | `e69af8a1648dc2c7ed53445f9737dbbf207d5d92` | 5 / 3 | 6 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/fix-59-54-55-slop` | #66 (Draft) | `0f55efc9370a556ffe006f3e5c05f34e560d07e8` | 5 / 3 | 2 | 0 | 0 / own, identical to main | none | CLEAN |
| `origin/wip/fix-w2-p1-sync-corpus-smoke` | #74 (Draft) | `77105d666fe34e8355c1561d7d9918dd54050f2c` | 3 / 0 | 5 | 0 | 0 / own, identical to main | none | CLEAN |

**Summary:** 16/16 branches have **0 forbidden artifacts**, **`check_secrets.sh` exit 0**, **0 locked-anchor commits**,
and **every branch's own `tools/check_secrets.sh` was present** (no fallback needed). 15 branches' script blob is identical
to `origin/main`'s; `#61` carries a modified copy (blob `f258b698b07a35553a070020a4af82b88291584a`; see W4).
`origin/main` remained at `3ff68a86ffc682acd41fef19f2c1dc71016c7e23` throughout.

---

## §2 Draft PR (`#61–#67, #74`) merge-tree cleanliness

### 2.1 `git merge-tree --write-tree origin/main <branch>` (current `origin/main` = `3ff68a86`)

| PR | Branch | Exit code | Result |
|---:|---|---:|---|
| #61 | `origin/wip/fix-p0-p1-p2-guards` | 0 | CLEAN |
| #62 | `origin/wip/fix-37-38-39-40-moe-guards` | 0 | CLEAN |
| #63 | `origin/wip/phase5-package-prep` | 0 | CLEAN |
| #64 | `origin/wip/fix-36-triton-hook-guards` | 0 | CLEAN |
| #65 | `origin/wip/fix-48-50-53-bench` | 0 | CLEAN |
| #66 | `origin/wip/fix-59-54-55-slop` | 0 | CLEAN |
| #67 | `origin/wip/swarm-s3-fuzz-evals` | 0 | CLEAN |
| #74 | `origin/wip/fix-w2-p1-sync-corpus-smoke` | 0 | CLEAN |

All 8 Draft PRs merge cleanly against current `origin/main` in isolation.

### 2.2 Pairwise matrix (`git merge-tree --write-tree <branch A> <branch B>`, 28 pairs)

Legend: `C` = merge clean + no overlapping changed files; `O` = merge clean in isolation but **overlapping changed files**;
`X` = merge conflict.

Order: A=#61, B=#62, C=#63, D=#64, E=#65, F=#66, G=#67, H=#74.

| | A #61 | B #62 | C #63 | D #64 | E #65 | F #66 | G #67 | H #74 |
|---|---|---|---|---|---|---|---|---|
| **A #61** | — | C | C | C | **O** | **X** | C | C |
| **B #62** | | — | **O** | C | C | C | C | C |
| **C #63** | | | — | C | C | C | C | C |
| **D #64** | | | | — | C | C | C | C |
| **E #65** | | | | | — | C | C | C |
| **F #66** | | | | | | — | C | C |
| **G #67** | | | | | | | — | C |
| **H #74** | | | | | | | | — |

**Non-trivial pairs (exact detail):**

| Pair | Exit | Overlapping files | Conflict |
|---|---:|---|---|
| #61 `fix-p0-p1-p2-guards` vs #66 `fix-59-54-55-slop` | **1** | `tools/run_phase4b_moe.py` | `CONFLICT (content): Merge conflict in tools/run_phase4b_moe.py` |
| #61 `fix-p0-p1-p2-guards` vs #65 `fix-48-50-53-bench` | 0 | `src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py` | none in isolation |
| #62 `fix-37-38-39-40-moe-guards` vs #63 `phase5-package-prep` | 0 | `src/tmt3/moe/package.py` | none in isolation |

The remaining 25 pairs have zero overlapping changed files and merge cleanly in isolation.

---

## §3 `docs/proposed_results_and_adr0019_sync_2026-12-29.md` applicability vs `origin/main` (`3ff68a86`)

- **Presence:** the proposal document is **not on `origin/main`** and not in `90d1e1b9`; it lives only on
  `origin/wip/swarm-s6-hygiene` (added by commit `5e702580085314c3c163767b2268abe6bc45676d`, branch tip `fd5a6a26`).
- **Anchor byte-identity confirmed:** `origin/main` and `90d1e1b9` have identical blobs for both audited anchor files:
  - `RESULTS.md`: `98b2c5e849818d4b0a7933f383334f188fdcb3d7` (both) — `git diff --exit-code 90d1e1b9 origin/main -- RESULTS.md ...` = empty.
  - `docs/adr/0019-d1-dream-core-substrate.md`: `0ddc001404276e2e9a7d47068b2ff32c2034fe64` (both) — identical.
- **Checker context confirmed:** `tools/check_adr_index.py` is also byte-identical at `90d1e1b9` and `origin/main`
  (blob `9ec4e328fb3fc06b81db4d8644a5a6207b597a33`), so the Option A diff context still applies.
- **Proposal preconditions verified live at `origin/main`:**
  - `RESULTS.md` is 154 lines and ends at the existing `2026-12-27` ADR-0006 row (appending the 4 proposed rows would not edit prior rows).
  - `docs/adr/0019-d1-dream-core-substrate.md` is 245 lines; lines 138, 142, 178, 180 match the Option B snippets verbatim.
- **Delta between `90d1e1b9` and `origin/main`:** only `tools/run_phase35_upcycle.py` and `tests/test_p5_o1_reserve_het.py`
  (PR #57). No anchor file, no `tools/check_adr_index.py`, and no line context used by the proposal changed.
- **Conclusion:** **APPLICABLE — no conflict.** The append-only `RESULTS.md` rows and the Option A (preferred checker exemption;
  ADR-0019 untouched) / Option B (4-line qualifier edits if append-only waived) ADR-0019 remediation notes apply cleanly against
  `origin/main` = `3ff68a86`. The proposal remains advisory only; it has not been applied.

---

## §4 Findings

### Defects (blocking)
- **None for tracked hygiene/secret scans.** All 16 branches: 0 forbidden extensions, `check_secrets.sh` exit 0,
  0 locked-anchor modifications, no untracked artifact errors.
- **Merge-order defect (non-blocking for individual Draft PRs, blocking for naive bulk merge):**
  Draft PR **#61** (`fix-p0-p1-p2-guards`) and Draft PR **#66** (`fix-59-54-55-slop`) both edit
  `tools/run_phase4b_moe.py` and **conflict** (`git merge-tree --write-tree` exit 1). Do not merge both without
  resolving this file; land one, rebase the other, and re-run `git merge-tree` before the second merge.

### Warnings
- **W1 — Overlap pairs that are clean only in isolation:** #61/#65 (`src/tmt3/eval/cl_ruler.py`,
  `src/tmt3/train/tracer.py`) and #62/#63 (`src/tmt3/moe/package.py`) merge cleanly as tip-vs-tip pairs, but after the first
  of each pair lands, re-check the second against the updated `origin/main`; pairwise cleanliness does not guarantee
  cumulative cleanliness for overlapping files.
- **W2 — Branch lag:** 15 of 16 branches are behind `origin/main` by 3 commits (base `fd5a6a26`); only #74
  (`fix-w2-p1-sync-corpus-smoke`) is at behind 0. All 8 Draft PRs still merge cleanly against `3ff68a86`. A rebase/update
  before merge is optional hygiene, not strictly required for the tested pairs.
- **W3 — Proposal document location:** `docs/proposed_results_and_adr0019_sync_2026-12-29.md` exists only on
  `wip/swarm-s6-hygiene` (not on `origin/main`). It also records earlier snapshot SHAs for some branches (e.g., s6-hygiene
  `8a4f74ac`, s1-backlog `0eecc359`), while current tips differ; its audited anchor blobs are still identical (see §3).
- **W4 — #61 modifies `tools/check_secrets.sh`:** blob `f258b698b07a35553a070020a4af82b88291584a` replaces bash-4-only
  `${f,,}` lowercasing with `tr '[:upper:]' '[:lower:]'` and adds a `WARN` (instead of silent skip) when a tracked file is
  missing from the working tree. Scan behavior for tracked-tree hygiene is equivalent; #61 was scanned with its **own**
  script and exited 0.

### Benign notes
- `origin/wip/swarm-s3-fuzz-evals` is Draft PR #67 and was counted once in the 16 unique branches (9 swarm + 7 additional
  Draft PR branches).
- All 7 locked-anchor paths are untouched across every commit on `origin/main..<branch>` for all 16 branches.
- Temporary detached scan worktree `/tmp/s6_05_scan_wt` was used read-only for scans and removed after the audit.

---

## §5 Turnkey post-merge operator checklist (human-gated)

> All steps below are proposals for a maintainer/operator. Nothing here was executed against `origin/main`.
> Stop and hand back to a human on any non-zero `merge-tree`, failed test, or unexpected diff.

1. **Pre-flight (human gate)**
   ```bash
   git fetch origin --prune
   test "$(git rev-parse origin/main)" = "3ff68a86ffc682acd41fef19f2c1dc71016c7e23"
   bash tools/check_secrets.sh                                   # expect exit 0
   git ls-tree -r --name-only origin/main | grep -E '\.(jsonl|pt|pth|bin|ckpt|npz|safetensors)$'   # expect 0 lines
   ```
   If `origin/main` moved, re-run the §2 merge-tree checks against the new tip before merging anything.

2. **Merge order for Draft PRs (#61–#67, #74) — conflict-aware**
   - Safe non-overlapping first: `#74`, `#64`, `#67`, `#62`, `#63`, `#65`, then `#61`, then `#66` (or `#66` before `#61`).
   - **Critical:** `#61` and `#66` conflict on `tools/run_phase4b_moe.py`. Land one, then **rebase the other** onto the
     updated `origin/main` and resolve `tools/run_phase4b_moe.py` in that rebase before merging.
   - Before **each** merge, re-run (expect exit 0; if non-zero, stop and rebase that PR):
     ```bash
     git merge-tree --write-tree origin/main origin/wip/<branch>
     ```
   - Pay special attention to the overlap pairs when one side lands: `#61`/`#65`
     (`src/tmt3/eval/cl_ruler.py`, `src/tmt3/train/tracer.py`) and `#62`/`#63` (`src/tmt3/moe/package.py`).

3. **Per-merge verification**
   - After each merged PR:
     ```bash
     bash tools/check_secrets.sh
     git ls-tree -r --name-only HEAD | grep -E '\.(jsonl|pt|pth|bin|ckpt|npz|safetensors)$'   # expect 0
     git diff --stat 3ff68a86 HEAD -- RESULTS.md docs/adr/0019-d1-dream-core-substrate.md \
       docs/adr/README.md configs/example.yaml docs/notes/phase4a-data-manifest.json \
       docs/notes/phase4b-results-manifest.json                                                 # expect empty
     ```
   - Run the PR's targeted tests and relevant smoke checks per PR description.

4. **Optional maintainer-approved RESULTS/ADR sync (separate PR only)**
   - Apply §1 append-only rows from `docs/proposed_results_and_adr0019_sync_2026-12-29.md` to `RESULTS.md` only after
     maintainer sign-off; do not rewrite prior rows.
   - For ADR-0019 remediation prefer **Option A** (checker exemption for frozen historical lines 138/142/178/180;
     ADR-0019 bytes untouched). Option B only with explicit maintainer waiver of the append-only rule.
   - Verify:
     ```bash
     python tools/check_adr_index.py     # expect exit 0 after Option A/B is applied
     bash tools/check_secrets.sh         # expect exit 0
     ```

5. **Post-merge cleanup (human-gated, no automated branch/worktree/HF deletion)**
   ```bash
   git worktree list                    # inspect manually; remove only stale swarm worktrees one by one
   git branch --merged origin/main      # inspect; delete only merged local branches
   ```
   Do not delete unmerged branches, Draft PR heads, or any HF artifacts without explicit human approval.
   Leave `origin/wip/swarm-*` branches and PR draft status decisions to the maintainer.

6. **Final audit snapshot**
   - Confirm `origin/main` contains all intended merges; re-run `bash tools/check_secrets.sh` and forbidden-extension scan
     on the new `origin/main`; archive this report alongside the other 2026-12-29/30 s6 hygiene documents.
