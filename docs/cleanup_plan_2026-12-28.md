# Cleanup Plan — Read-Only Repository & Worktree Inventory (`2026-12-28`)

- **Host:** `archlinux`
- **Repo root:** `/home/baku/programing/opensource/new-llm/tmt3`
- **Base commit:** `f205eab3c02e4113527ba6bba5f8f4784b1340c0` (`origin/main`, merge of PR #35)
- **Deliverable branch:** `wip/swarm-s6-cleanup-plan`
- **Prior inventory:** `origin/wip/phase5-prep-0cu-audit @ 1fe3971` → `docs/repo_state_audit_2026-12-27.md` (present on that branch, **not** on `origin/main`)
- **Mode:** **Read-only inventory; 0 deletions, 0 prunes, 0 branch/worktree/HF mutations.** The only write was adding this Markdown report on a new branch.
- **Snapshot timing:** Worktree/branch tables were captured before creating `wip/swarm-s6-cleanup-plan`. At snapshot time this task's worktree `t3-241b2225-96b751c1463362b3` was on `t3/s6-02-cleanup-guide-deepseek @ 05357da`; it was then repointed to `wip/swarm-s6-cleanup-plan` (base `f205eab3`) solely to commit this report. No other worktree was touched.

## 1. Summary counts

| Item | Count | Notes |
|---|---:|---|
| Worktrees total (`git worktree list`) | **50** | 1 main repo root + 49 linked worktrees |
| — `KEEP` | **12** | Swarm (8) + unmerged Phase 5/prep/p5-o1 (4) |
| — `ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK` | **37** | Merged/superseded/stale; tag before any ref prune |
| — `DO_NOT_TOUCH` | **1** | Main repo root with 2 untracked `results/` dirs |
| Detached worktrees | 3 | `.t3/worktrees/tmt3/main`, `t3-a03e0e8a...`, `t3-d6e8bbb3...` |
| Clean worktrees (`git status --short` empty) | 2 | `.t3/worktrees/tmt3/main`, `t3-f8d97a31` |
| Worktrees with tracked edits | 1 | `t3-5792b25f` (` M swarm/PROGRESS.md`) |
| Worktrees with untracked symlinks only | 46 | `?? .venv` + `?? data` only |
| Worktrees with untracked `results/` dirs | 1 | Root repo: `results/path3_bakeoff/`, `results/phase35/` → `DO_NOT_TOUCH` |
| Worktrees pinned at `d8a259f` | 18 | All merged into `origin/main`; stale Phase 0–4 threads |
| Local branches (`refs/heads`) | **67** | 42 merged into `origin/main`, **25 not merged** |
| Remote branches (`refs/remotes/origin`) | **27** | excludes symbolic `origin/HEAD`; 12 merged, **15 not merged** |
| Commits in `1fe3971..origin/main` | 18 | `origin/main` advanced from `cf70d1d` to `f205eab` |

Note on untracked entries: in linked worktrees `?? .venv` and `?? data` are symlinks to the shared root `.venv` and `data` directories; they are not results and should not be committed. The two untracked `results/` directories in the root repo are different: `results/path3_bakeoff/` (~332K) and `results/phase35/` (~454M) and are **`DO_NOT_TOUCH`**.

## 2. Full worktree inventory (50 entries)

Recommendation legend:
- `KEEP` — active swarm/Phase 5 work or unmerged branch that should stay where it is.
- `ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK` — candidate only after a human creates/pushes archive tags for any non-merged tip and confirms no active thread/ref uses it.
- `DO_NOT_TOUCH` — contains untracked results or must not be reset/cleaned.

| # | Path | Branch | HEAD SHA | `git status --short` | Recommendation | Notes |
|---:|---|---|---|---|---|---|
| 1 | `/home/baku/programing/opensource/new-llm/tmt3` | `main` | `f205eab3c02e4113527ba6bba5f8f4784b1340c0` | `?? results/path3_bakeoff/; ?? results/phase35/` | **DO_NOT_TOUCH** | Holds 2 untracked `results/` dirs: `results/path3_bakeoff/` (~332K) and `results/phase35/` (~454M). Mainline working copy; **never reset/clean/remove**. |
| 2 | `/home/baku/.t3/worktrees/tmt3/feat-path3-backbone-bak-835b17a0624d0014` | `feat/path3-backbone-bakeoff` | `358efa66403ff95bf5188fd986bcb9c28a16d917` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | **3 unique (`+`) commits not in mainline**; archive-tag branch tip before any prune. |
| 3 | `/home/baku/.t3/worktrees/tmt3/fix-phase4b-calib-cache-e74a693cc45868ce` | `fix/phase4b-calib-cache-decode` | `06d5c79993eb532d4f52bc485a3e550e9c28698c` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main`; remote tracking ref is `gone`. |
| 4 | `/home/baku/.t3/worktrees/tmt3/main` | `DETACHED` | `e403969840a0602a9db04cb0f127e7ee7aaaf8e9` | `CLEAN` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached at merged `e403969` (PR #15); fully clean; stale. |
| 5 | `/home/baku/.t3/worktrees/tmt3/t3-03a747ef-7593ee864689c1ab` | `t3/s6-02-cleanup-archive-guide` | `e2b0819a2fa4e31df19724c21b29344fa1e0aefd` | `?? .venv; ?? data` | **KEEP** | Swarm S6 sibling; untracked symlinks only. |
| 6 | `/home/baku/.t3/worktrees/tmt3/t3-089766c0-da083e864c7183a4` | `chore/p35-b2-frozen-slots-consolidate` | `176eb6f6e9e9dba24dab99b790afbef6a6bc9941` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #16). |
| 7 | `/home/baku/.t3/worktrees/tmt3/t3-0d1408ca-55ab6450ff315d3f` | `wip/phase5-prep-0cu-audit` | `1fe39718d89287cd942d8e40bd40a2cb9e80032b` | `?? .venv; ?? data` | **KEEP** | Prior audit branch `wip/phase5-prep-0cu-audit @ 1fe3971`, referenced by this plan; keep. |
| 8 | `/home/baku/.t3/worktrees/tmt3/t3-0f1f45e1-1909bed69bbce15b` | `wip/p35-wave2b-synthfix` | `9a2d9022b622a8e9dad07ceeaa3c33b33977c9bc` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Unmerged ancestry but all 8 patches already in mainline (`git cherry` `-`); superseded by PR #16. Tag branch tip before any ref prune. |
| 9 | `/home/baku/.t3/worktrees/tmt3/t3-1341c037-626eea4bb9576f1a` | `t3/archlinux-research-recon-phase4` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 10 | `/home/baku/.t3/worktrees/tmt3/t3-1fe6a7a3-890d6f132c8702a0` | `wip/fix-34-swiglu-hook-guard` | `1c15b18e421786a6ef57c795dcecf792e11bfdf1` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #35). |
| 11 | `/home/baku/.t3/worktrees/tmt3/t3-241b2225-96b751c1463362b3` | `t3/s6-02-cleanup-guide-deepseek` | `05357dada2b595b9093d4759c583132b70bd6b67` | `?? .venv; ?? data` | **KEEP** | This task worktree; snapshot branch `t3/s6-02-cleanup-guide-deepseek @ 05357da`; repointed to `wip/swarm-s6-cleanup-plan` (base `f205eab3`) for this deliverable. |
| 12 | `/home/baku/.t3/worktrees/tmt3/t3-24f93059-ccd570ba9f5bc768` | `t3/24f93059` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 13 | `/home/baku/.t3/worktrees/tmt3/t3-2ceb2829-3d2cda7bbca4a94c` | `t3/2ceb2829` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 14 | `/home/baku/.t3/worktrees/tmt3/t3-2e5a4887-a64b4f6a601ce7b3` | `t3/compare-mini-agi-implementation` | `e403969840a0602a9db04cb0f127e7ee7aaaf8e9` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #15). |
| 15 | `/home/baku/.t3/worktrees/tmt3/t3-301e2d62-b57018701099d076` | `t3/review-phase4b-key-cache-decode-1` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 16 | `/home/baku/.t3/worktrees/tmt3/t3-376b25e5-db7596b7cd5e189d` | `t3/sub-orchestrator-mission-b-bug-audit` | `9effc9b5ca54983dd05b0448cb7dd294c4e00622` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #18). |
| 17 | `/home/baku/.t3/worktrees/tmt3/t3-3f9a8252-391bb3a4c4bf7f9e` | `wip/swarm-s4-papers` | `e2b0819a2fa4e31df19724c21b29344fa1e0aefd` | `?? .venv; ?? data` | **KEEP** | Swarm S4 papers; unmerged swarm-init commit. |
| 18 | `/home/baku/.t3/worktrees/tmt3/t3-50aa3e04-71bf6764786a5f59` | `t3/50aa3e04` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 19 | `/home/baku/.t3/worktrees/tmt3/t3-50ba54ff-552bc2e41dd1f939` | `t3/review-phase4b-key-cache-decode` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 20 | `/home/baku/.t3/worktrees/tmt3/t3-57660748-c7a937d20b532df9` | `wip/fix-24-29-data-sep` | `245cd24876dfa51436180921e6063eafc0352a90` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Unmerged ancestry but patch already in mainline (`git cherry` `-`; PR #32). Tag tip first. |
| 21 | `/home/baku/.t3/worktrees/tmt3/t3-5792b25f-1e053fd45d4d3d2c` | `wip/swarm-hub-dec28` | `05357dada2b595b9093d4759c583132b70bd6b67` | ` M swarm/PROGRESS.md; ?? .venv; ?? data` | **KEEP** | Swarm hub; **uncommitted tracked edit** to `swarm/PROGRESS.md` — do not reset/clean. |
| 22 | `/home/baku/.t3/worktrees/tmt3/t3-58f11c94-b89ed62e2826c1d7` | `t3/58f11c94` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 23 | `/home/baku/.t3/worktrees/tmt3/t3-5926cc46-e87c85561d317684` | `t3/sub-orchestrator-p1p3-bugfix-parallel` | `15d6751faa77d3008bc061051bcccd2a4a717c35` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #30). |
| 24 | `/home/baku/.t3/worktrees/tmt3/t3-598d0573-b68d237bc81a3862` | `t3/s2-01-bug-slop-audit-moe-cl` | `e2b0819a2fa4e31df19724c21b29344fa1e0aefd` | `?? .venv; ?? data` | **KEEP** | Swarm S2 audit; unmerged swarm-init commit. |
| 25 | `/home/baku/.t3/worktrees/tmt3/t3-65be68c3-d940b8ce07efb4cd` | `wip/adr0006-gap-to-joint` | `9effc9b5ca54983dd05b0448cb7dd294c4e00622` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #18); previous audit held until PR merge — now an archive candidate after human OK. |
| 26 | `/home/baku/.t3/worktrees/tmt3/t3-66a43a04-e806e17818925637` | `t3/66a43a04` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 27 | `/home/baku/.t3/worktrees/tmt3/t3-77c28e71-c59dd302bb14fade` | `wip/fix-22-23-27-28-upcycle` | `934abf1776638f46c3d28d4e90632337cce9b368` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Unmerged ancestry but both patches already in mainline (`git cherry` `-`; PR #33). Tag tip first. |
| 28 | `/home/baku/.t3/worktrees/tmt3/t3-8a1d2cff-a5a4ce0ae23265f6` | `t3/8a1d2cff` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 29 | `/home/baku/.t3/worktrees/tmt3/t3-99868cc1-8057725758867be1` | `wip/p35-w2a-unconfounded-s1` | `55f475deeda8cc2fddace44d068728f393e67d08` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Unmerged ancestry but all 8 patches already in mainline (`git cherry` `-`); superseded by PR #16. Tag branch tip first. |
| 30 | `/home/baku/.t3/worktrees/tmt3/t3-9c620629-d99b8ffa59befc8d` | `t3/9c620629` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 31 | `/home/baku/.t3/worktrees/tmt3/t3-9dcb965e-897081ea9c89a063` | `t3/phase35-upcycling-dataset` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 32 | `/home/baku/.t3/worktrees/tmt3/t3-a03e0e8a-77dc1781ef8190d6` | `DETACHED` | `1dee7078928ac32cb015b0bcbe3f08ccf452c523` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached at merged `1dee7078`; untracked symlinks only. |
| 33 | `/home/baku/.t3/worktrees/tmt3/t3-b4063a0e-ab9421c6ab077bef` | `wip/p5-o1-reserve-het` | `243cffe96f77c7e8610391301b9c8a18ed4db89e` | `?? .venv; ?? data` | **KEEP** | Unmerged p5-o1 reserve-het; 3 unique commits. |
| 34 | `/home/baku/.t3/worktrees/tmt3/t3-b46ecde7-c244f9ea71336e47` | `t3/b46ecde7` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 35 | `/home/baku/.t3/worktrees/tmt3/t3-b60a685d-5eabda9d2f588fdb` | `wip/swarm-s6-adr-drift` | `bd28b9cf8fbf3102c576bd6b1fced40601b2bdbd` | `?? .venv; ?? data` | **KEEP** | Swarm S6 ADR drift; unique commit `bd28b9c`. |
| 36 | `/home/baku/.t3/worktrees/tmt3/t3-be633b88-a67fe9761ac65ace` | `t3/sub-orchestrator-pr31-33-rebase-cleanup` | `d2f95b13e332131bc5119873e0db7ff97b60b798` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #30). |
| 37 | `/home/baku/.t3/worktrees/tmt3/t3-bfa5c7ee-510f68770457bc49` | `t3/s6-01-revise-adr-drift-audit` | `05357dada2b595b9093d4759c583132b70bd6b67` | `?? .venv; ?? data` | **KEEP** | Swarm S6-01 revise; at `05357da`. |
| 38 | `/home/baku/.t3/worktrees/tmt3/t3-d5312e1c-1653cf01259691b4` | `wip/phase5-sprint-dec27` | `9d86228bacbccdca5136ab56d4b209575259253c` | `?? .venv; ?? data` | **KEEP** | Unmerged Phase 5 sprint; 9 unique commits. |
| 39 | `/home/baku/.t3/worktrees/tmt3/t3-d5eee638-5909b0ca2de00c50` | `t3/d5eee638` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 40 | `/home/baku/.t3/worktrees/tmt3/t3-d6c5b39c-7e80e56c66865c25` | `t3/research-hf-bootstrap-check` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 41 | `/home/baku/.t3/worktrees/tmt3/t3-d6e8bbb3-07c90b1dc80c3485` | `DETACHED` | `6bc919b0f6005a4255109d1dc722d9747a5a2447` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached at merged `6bc919b0`; untracked symlinks only. |
| 42 | `/home/baku/.t3/worktrees/tmt3/t3-d78f4ac2-a9296f77c4a72e35` | `t3/s2-02-core-eval-train-audit-deepseek` | `05357dada2b595b9093d4759c583132b70bd6b67` | `?? .venv; ?? data` | **KEEP** | Swarm S2-02 audit; at `05357da`. |
| 43 | `/home/baku/.t3/worktrees/tmt3/t3-da322b69-7514cdc763f2c4b9` | `t3/sub-orchestrator-p5-o1-gate-and-run` | `15d6751faa77d3008bc061051bcccd2a4a717c35` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #30). |
| 44 | `/home/baku/.t3/worktrees/tmt3/t3-efc18c3b-4ed49fc7d8d93e8c` | `t3/efc18c3b` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 45 | `/home/baku/.t3/worktrees/tmt3/t3-f1726472-f80a95eb334efbc0` | `wip/p5-prereq-fixes` | `15d6751faa77d3008bc061051bcccd2a4a717c35` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Branch merged into `origin/main` (PR #30). |
| 46 | `/home/baku/.t3/worktrees/tmt3/t3-f3f77cd9-1864e5ab4f0696b2` | `t3/f3f77cd9` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 47 | `/home/baku/.t3/worktrees/tmt3/t3-f4f7d2d2-a15c2c45faa8aa52` | `wip/phase5-prep-0cu` | `13595378ec80b4e634d25bd4e81c8244d3bcbdbc` | `?? .venv; ?? data` | **KEEP** | Unmerged Phase 5 prep; 5 unique commits. |
| 48 | `/home/baku/.t3/worktrees/tmt3/t3-f8d97a31-c02d3f63e8bd4430` | `t3/tmtv3-readonly-audit` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `CLEAN` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; **clean** (no untracked symlinks); stale read-only audit. |
| 49 | `/home/baku/.t3/worktrees/tmt3/t3-fb7f4c73-8b38d8b826343fcd` | `t3/phase0-readonly-bootstrap-scout` | `d8a259f2d26e68368cc424558a1e555861ffeb5a` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged at `d8a259f`; untracked symlinks only; stale Phase 0–4 recon/review thread. |
| 50 | `/home/baku/.t3/worktrees/tmt3/wip-p35-overnight-wave1-ef6818afd3436a28` | `wip/p35-overnight-wave1` | `ca778086ba2553c8f5c27242a3fdfcf0015c5cb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Unmerged ancestry but all 3 patches already in mainline (`git cherry` `-`); superseded by PR #16. Tag branch tip first. |

## 3. Branch inventory

### 3.1 Merged into `origin/main` (no unique commits by ancestry)

**Local `refs/heads` merged — 42 branches:**

`chore/p35-b2-frozen-slots-consolidate`, `fix/phase4b-calib-cache-decode`, `main`, `t3/24f93059`, `t3/2ceb2829`, `t3/50aa3e04`, `t3/58f11c94`, `t3/66a43a04`, `t3/8a1d2cff`, `t3/9c620629`, `t3/archlinux-research-recon-phase4`, `t3/b46ecde7`, `t3/compare-mini-agi-implementation`, `t3/d5eee638`, `t3/efc18c3b`, `t3/f3f77cd9`, `t3/lane-2-fix-24-and-29-data-sep`, `t3/lane-3-fix-22-23-27-28-upcycle`, `t3/master-orchestrator-charter`, `t3/phase0-readonly-bootstrap-scout`, `t3/phase35-upcycling-dataset`, `t3/research-hf-bootstrap-check`, `t3/review-phase4b-key-cache-decode`, `t3/review-phase4b-key-cache-decode-1`, `t3/sub-orchestrator-adr0006-gap-to-joint`, `t3/sub-orchestrator-issue34-sync-and-audit`, `t3/sub-orchestrator-mission-a-adr0006-pr`, `t3/sub-orchestrator-mission-b-bug-audit`, `t3/sub-orchestrator-p1p3-bugfix-parallel`, `t3/sub-orchestrator-p35-consolidate-pr`, `t3/sub-orchestrator-p5-o1-gate-and-run`, `t3/sub-orchestrator-p5-o1-stage1-run`, `t3/sub-orchestrator-p5-prereq-0cu`, `t3/sub-orchestrator-phase5-sprint-gpu`, `t3/sub-orchestrator-pr31-33-rebase-cleanup`, `t3/tmtv3-readonly-audit`, `t3/verify-phase4b-merge-worktree-cleanup`, `t3/verify-phase4b-v2-cpu-gates`, `wip/adr0006-gap-to-joint`, `wip/fix-34-swiglu-hook-guard`, `wip/p5-prereq-fixes`, `wip/phase4b-moe`

**Remote `refs/remotes/origin` merged — 12 branches:**

`origin/chore/p35-b2-frozen-slots-consolidate`, `origin/docs/append-path3-phase35-results`, `origin/fix/fused-adamw-resume-step-device`, `origin/main`, `origin/wip/adr0006-gap-to-joint`, `origin/wip/fix-22-23-27-28-upcycle`, `origin/wip/fix-24-29-data-sep`, `origin/wip/fix-25-26-moe-serving`, `origin/wip/fix-34-swiglu-hook-guard`, `origin/wip/p5-prereq-fixes`, `origin/wip/phase4b-moe`, `origin/wip/phase4b-v2`

### 3.2 NOT merged into `origin/main` — local `refs/heads` (25)

Behind/Ahead is against `origin/main @ f205eab3`. **Unique commits** summarizes `git log --oneline origin/main..<branch>`. `cherry` column: `+` = patch not in mainline; `-` = patch-equivalent commit already in mainline (`git cherry`), so content exists upstream even though the local SHA is not an ancestor.

| Branch | Tip SHA | Date | Behind/Ahead | Unique commits | `cherry` | Summary of unique commits |
|---|---|---|---|---|---:|---|
| `feat/path3-backbone-bakeoff` | `358efa66403f` | 2026-12-25 | 40/3 | 3 | `+3` | `191d4d4` feat(phase3): bake-off presets/stop-at-step/hub prune/T4 preflight; `00fec72` fix(pretrain): restore fused AdamW step scalars on param.device; `358efa6` test(pretrain): remove duplicate fused AdamW step-device test |
| `t3/s2-01-bug-slop-audit-moe-cl` | `e2b0819a2fa4` | 2026-12-28 | 0/1 | 1 | `+1` | Stack `SWARM1`: `e2b0819` init zero-CU Flint-only swarm hub state |
| `t3/s2-02-core-eval-train-audit-deepseek` | `05357dada2b5` | 2026-12-28 | 0/6 | 6 | `+6` | Stack `SWARM6` (6 telemetry/hub commits; full list §3.4) |
| `t3/s4-01-api-paper-scout` | `e2b0819a2fa4` | 2026-12-28 | 0/1 | 1 | `+1` | Stack `SWARM1` |
| `t3/s6-01-adr-vs-code-drift-audit` | `e2b0819a2fa4` | 2026-12-28 | 0/1 | 1 | `+1` | Stack `SWARM1` |
| `t3/s6-01-revise-adr-drift-audit` | `05357dada2b5` | 2026-12-28 | 0/6 | 6 | `+6` | Stack `SWARM6` |
| `t3/s6-02-cleanup-archive-guide` | `e2b0819a2fa4` | 2026-12-28 | 0/1 | 1 | `+1` | Stack `SWARM1` |
| `t3/s6-02-cleanup-guide-deepseek` | `05357dada2b5` | 2026-12-28 | 0/6 | 6 | `+6` | Stack `SWARM6` (pre-task branch of this worktree) |
| `t3/sub-orchestrator-mission-d-phase5` | `4ecc13b370c3` | 2026-12-27 | 18/1 | 1 | `+1` | `4ecc13b` docs(adr0006): add 0-CU router anatomy, SYNTH shift, T1, E49, and LoRA diagnostics |
| `t3/sub-orchestrator-p35-w2a-unconfounded-s1` | `9a2d9022b622` | 2026-12-26 | 40/8 | 8 | `-8` | Stack `P35_8B` (same tip as `wip/p35-wave2b-synthfix`) |
| `t3/sub-orchestrator-p35-wave2b-synthfix` | `397dc137ccb9` | 2026-12-26 | 40/6 | 6 | `-6` | Stack `P35_6` (same tip as `origin/wip/p35-wave2-locked-slots`) |
| `wip/fix-22-23-27-28-upcycle` | `934abf177663` | 2026-12-27 | 12/2 | 2 | `-2` | `6b65883` fix(upcycle): issues #22/#23/#27/#28/#29 UpcycleStream bounds; `934abf1` fix(upcycle): Tier-2 review blockers/should-fix |
| `wip/fix-24-29-data-sep` | `245cd24876df` | 2026-12-27 | 12/1 | 1 | `-1` | `245cd24` fix(#24,#29): disjoint separability windows and counts_for_steps bounds |
| `wip/p35-overnight-wave1` | `ca778086ba25` | 2026-12-26 | 40/3 | 3 | `-3` | Stack `P35_3` |
| `wip/p35-w2a-unconfounded-s1` | `55f475deeda8` | 2026-12-26 | 40/8 | 8 | `-8` | Stack `P35_8A` |
| `wip/p35-wave2b-synthfix` | `9a2d9022b622` | 2026-12-26 | 40/8 | 8 | `-8` | Stack `P35_8B` |
| `wip/p5-o1-reserve-het` | `243cffe96f77` | 2026-12-27 | 11/3 | 3 | `+3` | `f2eb1d7` feat(p5-o1): task-order/HF prefix/dual CE/verify_t4; `504b3a1` chore(p5-o1): detached Paid T4 supervisor; `243cffe` docs(p5-o1): Step 0 gate, 3-arm reserve-replay, HF SHAs, E49 |
| `wip/phase4-cl` | `c207128464ee` | 2026-12-21 | 68/2 | 2 (1 non-merge) | `+1` | `1f250f0` Merge main into wip/phase4-cl; `c207128` cleanup: drop removed TMT_MX150_KERNELS gate refs |
| `wip/phase4b-docs` | `69cd658f1155` | 2026-12-23 | 57/1 | 1 | `+1` | `69cd658` docs: Phase 4b post-grant CU matrix, synth-fact breakdown and 0-CU data audit |
| `wip/phase5-prep-0cu` | `13595378ec80` | 2026-12-27 | 18/5 | 5 (4 non-merge) | `+4` | `1fe3971` prior 3-host audit; `4ecc13b` mission-d diagnostics; `51f4eb3` phase5 readiness blueprint/ADR-0027 draft/prototypes; `2dff894` merge audit branch; `1359537` finalize Batch 3 + headroom |
| `wip/phase5-prep-0cu-audit` | `1fe39718d892` | 2026-12-27 | 18/1 | 1 | `+1` | `1fe3971` docs(audit): add 3-host repo, worktree, HF, and ADR drift inventory (0 deletions) |
| `wip/phase5-sprint-dec27` | `9d86228bacbc` | 2026-12-27 | 18/9 | 9 | `+9` | `5dbc259` Stage-1 T1 flags/HF prefix; `9e8baee` `--task-order`; `bb913e2` fix synth fixtures; `e240c16` avoid `eval` in tmp_path; `3815b23` max-eval-bytes=80100; `16a67fc` accept SKIPPED/None bpb; `b623145` Batch 1 s2; `0f4961f` Batch 2 T1 rank-vs-horizon; `9d86228` Batch 3 reverse-order/r64 ceiling |
| `wip/swarm-hub-dec28` | `05357dada2b5` | 2026-12-28 | 0/6 | 6 | `+6` | Stack `SWARM6` |
| `wip/swarm-s4-papers` | `e2b0819a2fa4` | 2026-12-28 | 0/1 | 1 | `+1` | Stack `SWARM1` |
| `wip/swarm-s6-adr-drift` | `bd28b9cf8fbf` | 2026-12-28 | 0/2 | 2 | `+2` | Stack `SWARM_ADR2`: `e2b0819` init; `bd28b9c` docs: ADR drift audit 2026-12-28 |

### 3.3 NOT merged into `origin/main` — remote `refs/remotes/origin` (15)

| Remote branch | Tip SHA | Date | Behind/Ahead | Unique commits | `cherry` | Summary of unique commits |
|---|---|---|---|---|---:|---|
| `origin/docs/phase3-report` | `0fb8c30e54d8` | 2026-12-26 | 21/1 | 1 | `+1` | `0fb8c30` docs: add Phase 3 gestation report |
| `origin/feat/path3-backbone-bakeoff` | `358efa66403f` | 2026-12-25 | 40/3 | 3 | `+3` | Same 3 commits as local `feat/path3-backbone-bakeoff` (see §3.2) |
| `origin/feat/phase35-lora-upcycle` | `8f1dbb9e6c0c` | 2026-12-25 | 40/2 | 2 | `-2` | Stack `P35_2` |
| `origin/wip/p35-overnight-main` | `bf059848e872` | 2026-12-26 | 40/4 | 4 | `-4` | Stack `P35_4` |
| `origin/wip/p35-w2a-unconfounded-s1` | `55f475deeda8` | 2026-12-26 | 40/8 | 8 | `-8` | Stack `P35_8A` |
| `origin/wip/p35-wave2-locked-slots` | `397dc137ccb9` | 2026-12-26 | 40/6 | 6 | `-6` | Stack `P35_6` |
| `origin/wip/p35-wave2b-synthfix` | `9a2d9022b622` | 2026-12-26 | 40/8 | 8 | `-8` | Stack `P35_8B` |
| `origin/wip/p5-o1-reserve-het` | `243cffe96f77` | 2026-12-27 | 11/3 | 3 | `+3` | Same 3 commits as local `wip/p5-o1-reserve-het` (see §3.2) |
| `origin/wip/phase4-cl` | `c207128464ee` | 2026-12-21 | 68/2 | 2 (1 non-merge) | `+1` | Same 2 commits as local `wip/phase4-cl` |
| `origin/wip/phase4b-docs` | `69cd658f1155` | 2026-12-23 | 57/1 | 1 | `+1` | `69cd658` docs: Phase 4b post-grant CU matrix, synth-fact breakdown and 0-CU data audit |
| `origin/wip/phase5-prep-0cu` | `13595378ec80` | 2026-12-27 | 18/5 | 5 (4 non-merge) | `+4` | Same 5 commits as local `wip/phase5-prep-0cu` |
| `origin/wip/phase5-prep-0cu-audit` | `1fe39718d892` | 2026-12-27 | 18/1 | 1 | `+1` | `1fe3971` docs(audit): add 3-host repo, worktree, HF, and ADR drift inventory (0 deletions) |
| `origin/wip/phase5-sprint-dec27` | `9d86228bacbc` | 2026-12-27 | 18/9 | 9 | `+9` | Same 9 commits as local `wip/phase5-sprint-dec27` |
| `origin/wip/swarm-hub-dec28` | `05357dada2b5` | 2026-12-28 | 0/6 | 6 | `+6` | Stack `SWARM6` |
| `origin/wip/swarm-s2-audit-moe-cl` | `324fbe6c0c7b` | 2026-12-28 | 0/1 | 1 | `+1` | `324fbe6` docs(audit): S2-01 bug & AI-slop audit of src/tmt3/moe/ and src/tmt3/cl/ |

### 3.4 Shared commit stacks (complete commit lists, oldest → newest)

- **`SWARM1` (1):** `e2b0819` chore(swarm): initialize zero-CU Flint-only swarm hub state
- **`SWARM_ADR2` (2):** `e2b0819` init; `bd28b9c` docs: ADR drift audit 2026-12-28 (ADR vs live code reconciliation)
- **`SWARM6` (6):**
  1. `e2b0819` chore(swarm): initialize zero-CU Flint-only swarm hub state
  2. `d761c08` chore(swarm): log OpenCode Flint free usage limit backoff
  3. `3683ac1` chore(swarm): record archlinux Flint quota pause and S6-01 spot-check
  4. `1c2e699` chore(swarm): HB#1 telemetry, issues #37-#40, retry rima & archlinux probes
  5. `d947692` chore(swarm): park S1-00 (3/3 rima DNS) and record agroaudit Flint quota pause
  6. `05357da` chore(swarm): HB#2 telemetry row
- **`P35` stack (all patch-equivalent to mainline per `git cherry` `-`, but SHAs are not ancestors):**
  1. `a5ebbd4` feat(phase35): Core-v2 split-trunk cosine-linear router, e_shared, upcycle runner and tests
  2. `8f1dbb9` feat(phase35): add leak-free centered L6 proto router (proto_mean) and B2_PROTO Option-A CLI/calibration
  3. `ca77808` feat(phase35): add leak-free cl_train proto_mean source
  4. `bf05984` docs(phase35): record overnight autonomous run results (r3b + Wave 1)
  5. `cbae978` feat(phase35): add opt-in --freeze-locked-slots (dominant task slot)
  6. `397dc13` docs(phase35): record Wave 2a locked-slot results and Stage 0 SYNTH audit
  7. `4dc39a0` fix(phase35): route synth_fact_eval before scoring + fw-slot probe diag + frozen-slot source telemetry
  - **`P35_2`** = 1–2 (`feat/phase35-lora-upcycle`)
  - **`P35_3`** = 1–3 (`wip/p35-overnight-wave1`)
  - **`P35_4`** = 1–4 (`wip/p35-overnight-main`)
  - **`P35_6`** = 1–6 (`t3/sub-orchestrator-p35-wave2b-synthfix` local, `origin/wip/p35-wave2-locked-slots`)
  - **`P35_8A`** = 1–7 + `55f475d` docs(phase35): record Wave 2a unconfounded seed-1 results (3/3 arms) (`wip/p35-w2a-unconfounded-s1` local, `origin/wip/p35-w2a-unconfounded-s1`)
  - **`P35_8B`** = 1–7 + `9a2d902` docs(phase35): record Wave 2b synthfix results and T3 slot1 skip telemetry (`wip/p35-wave2b-synthfix` local, `t3/sub-orchestrator-p35-w2a-unconfounded-s1`, `origin/wip/p35-wave2b-synthfix`)

## 4. Cross-check against prior audit (`origin/wip/phase5-prep-0cu-audit @ 1fe3971`)

The prior inventory document `docs/repo_state_audit_2026-12-27.md` exists at `1fe3971` on branch `wip/phase5-prep-0cu-audit` only (not in `origin/main`). It was based on `origin/main @ cf70d1d0` and recorded 33 shared-filesystem worktrees. Live state on `archlinux` has **50 worktrees** and `origin/main @ f205eab3` (18 commits in `1fe3971..origin/main`, PRs #18, #30, #31, #32, #33, #35).

**Prior root repo note vs live:** prior audit recorded root `main @ 083effc9` ahead 1 of `origin/main` and 2 untracked result dirs. Live root is `main @ f205eab3` with 2 untracked result dirs (`results/path3_bakeoff/`, `results/phase35/`) — those two dirs remain **`DO_NOT_TOUCH`**.

**Prior remote branch table vs live:**

| Prior entry (at `1fe3971`) | Prior SHA | Live state (2026-12-28) |
|---|---|---|
| `origin/wip/phase5-sprint-dec27` | `5dbc259` | Advanced to `9d86228`; still not merged (9 unique commits, `+9`) |
| `origin/wip/adr0006-gap-to-joint` | `173aaae` | **Merged** into `origin/main` via PR #18 (`a3fdd20`) |
| `origin/docs/phase3-report` | `0fb8c30` | Unchanged; still not merged (1 unique commit, `+1`) |
| `origin/main` | `cf70d1d` | Advanced to `f205eab` (PR #35) |
| `origin/chore/p35-b2-frozen-slots-consolidate` | `176eb6f` | Merged; unchanged tip |
| `origin/wip/p35-w2a-unconfounded-s1` | `55f475d` | Unchanged tip; still non-ancestor but all patches in mainline (`-8`) |
| `origin/wip/p35-wave2b-synthfix` | `9a2d902` | Unchanged tip; non-ancestor, patches in mainline (`-8`) |
| `origin/wip/p35-wave2-locked-slots` | `397dc13` | Unchanged tip; non-ancestor, patches in mainline (`-6`) |
| `origin/wip/p35-overnight-main` | `bf05984` | Unchanged tip; non-ancestor, patches in mainline (`-4`) |
| `origin/feat/phase35-lora-upcycle` | `8f1dbb9` | Unchanged tip; non-ancestor, patches in mainline (`-2`) |
| `origin/docs/append-path3-phase35-results` | `0cf4522` | Merged; unchanged tip |
| `origin/fix/fused-adamw-resume-step-device` | `3a6cf51` | Merged; unchanged tip |
| `origin/feat/path3-backbone-bakeoff` | `358efa6` | Unchanged; still not merged (3 unique `+`) |
| `origin/wip/phase4b-v2` | `6bad51f` | Merged; unchanged tip |
| `origin/wip/phase4b-docs` | `69cd658` | Unchanged; still not merged (1 unique `+`) |
| `origin/wip/phase4b-moe` | `13ff804` | Merged; unchanged remote tip (local `wip/phase4b-moe` is at `cb0899a`, behind 5) |
| `origin/wip/phase4-cl` | `c207128` | Unchanged; still not merged (2 commits, 1 non-merge `+`) |

**New remote branches since `1fe3971` (live):** `origin/wip/fix-22-23-27-28-upcycle` (merged), `origin/wip/fix-24-29-data-sep` (merged), `origin/wip/fix-25-26-moe-serving` (merged), `origin/wip/fix-34-swiglu-hook-guard` (merged), `origin/wip/p5-prereq-fixes` (merged), `origin/wip/phase5-prep-0cu` (unmerged, 5 commits), `origin/wip/phase5-prep-0cu-audit` (unmerged, 1 commit), `origin/wip/swarm-hub-dec28` (unmerged, 6 commits), `origin/wip/swarm-s2-audit-moe-cl` (unmerged, 1 commit).

### 4.1 Prior entries not directly verifiable from `archlinux` — **last recorded at `1fe3971`, re-verify live**

- **`rima`** (shared-filesystem view in prior audit): **last recorded at `1fe3971`, re-verify live.**
- **`agroaudit`** (`/home/baku/project/new-llm/tmt-v3`): prior audit recorded 5 worktrees (`main @ e403969` behind 12; `t3-45e17d91...`; `t3-c70a6a57...`; `t3-d45ab515...`; `/tmp/opencode/wt-p35-wave2b-synthfix`), plus memory/swap/Pressure stats — **last recorded at `1fe3971`, re-verify live.**
- **HuggingFace `bakali1/p4b-verify-scratch`:** prior audit recorded 106 files / 1,352.2 MB across prefixes `p4b-v2-s0-runs` (604.66 MB), `phase35_l6fix_stage` (394.97 MB), `p4b-s0-runs` (218.39 MB), `adr0006_gap_to_joint` (74.21 MB), root (31.04 MB), `phase35_wave2b_synthfix` (21.60 MB), `phase35_w2a_unconfounded_s1` (1.90 MB), `phase35_l6fix_results_r3b` (1.84 MB), `phase35_wave2_locked_slots` (1.81 MB), `phase35_overnight_dec26` (1.79 MB), `phase35_l6fix_results_r3` (0.0017 MB) — **last recorded at `1fe3971`, re-verify live. No HF objects were touched.**
- **HuggingFace `bakali1/tmt3-check-points`:** prior audit recorded 101 files / 19.05 GB (49 `blobs/` totaling 19,036.73 MB, 49 `manifests/`, 1 `phase3-smoke-bw/` file, 1 `refs/` file, 1 root file) — **last recorded at `1fe3971`, re-verify live. Leave untouched unless a human explicitly approves. No HF objects were touched.**

## 5. Human-only safe cleanup checklist (COMMENTED OUT — NONE OF THESE WERE RUN)

Everything below is intentionally commented out. Run only as a human, after confirming no active T3/swarm thread depends on the target worktree/branch and after pushing archive tags for every non-merged tip.

```bash
# =====================================================================
# HUMAN-ONLY CHECKLIST — ALL COMMANDS ARE COMMENTED OUT / NOT RUN
# Run from /home/baku/programing/opensource/new-llm/tmt3
# =====================================================================

# 0) Inspect live state and confirm no other agent/thread is active:
# git worktree list
# git status --short
# git branch -vv
# git -C /home/baku/programing/opensource/new-llm/tmt3 status --short
#
# NEVER touch the main repo root's untracked results dirs:
#   results/path3_bakeoff/  and  results/phase35/
# NEVER run git clean / git reset / git checkout -- . in the root repo.

# 1) Make a complete backup bundle before ANY prune/delete (contains all refs):
# mkdir -p /tmp/opencode/tmt3-archive
# git bundle create /tmp/opencode/tmt3-archive/tmt3-all-refs-2026-12-28.bundle --all
# git bundle verify /tmp/opencode/tmt3-archive/tmt3-all-refs-2026-12-28.bundle

# 2) Create & push archive tags for non-merged tips BEFORE removing any worktree/ref.
#    (Use one tag per branch; example pattern, substitute each SHA from §3.2/§3.3.)
# git tag archive/2026-12-28/feat-path3-backbone-bakeoff 358efa66403ff95bf5188fd986bcb9c28a16d917
# git tag archive/2026-12-28/wip-phase5-sprint-dec27 9d86228bacbccdca5136ab56d4b209575259253c
# git tag archive/2026-12-28/wip-phase5-prep-0cu 13595378ec80b4e634d25bd4e81c8244d3bcbdbc
# git tag archive/2026-12-28/wip-phase5-prep-0cu-audit 1fe39718d89287cd942d8e40bd40a2cb9e80032b
# git tag archive/2026-12-28/wip-p5-o1-reserve-het 243cffe96f77c7e8610391301b9c8a18ed4db89e
# git tag archive/2026-12-28/wip-swarm-hub-dec28 05357dada2b595b9093d4759c583132b70bd6b67
# git tag archive/2026-12-28/wip-swarm-s6-adr-drift bd28b9cf8fbf3102c576bd6b1fced40601b2bdbd
# git tag archive/2026-12-28/origin-wip-swarm-s2-audit-moe-cl 324fbe6c0c7bc54baa6153dca91c0749a1d73949
# git tag archive/2026-12-28/origin-wip-phase5-sprint-dec27 9d86228bacbccdca5136ab56d4b209575259253c
# git tag archive/2026-12-28/origin-wip-phase5-prep-0cu 13595378ec80b4e634d25bd4e81c8244d3bcbdbc
# git tag archive/2026-12-28/origin-wip-phase5-prep-0cu-audit 1fe39718d89287cd942d8e40bd40a2cb9e80032b
# git tag archive/2026-12-28/origin-docs-phase3-report 0fb8c30e54d8f3a2a3aa04b899e7acf8c016f1d6
# git tag archive/2026-12-28/origin-feat-path3-backbone-bakeoff 358efa66403ff95bf5188fd986bcb9c28a16d917
# git tag archive/2026-12-28/origin-feat-phase35-lora-upcycle 8f1dbb9e6c0c1c35a77513a12b107da38b5a376f
# git tag archive/2026-12-28/origin-wip-p35-w2a-unconfounded-s1 55f475deeda8cc2fddace44d068728f393e67d08
# git tag archive/2026-12-28/origin-wip-p35-overnight-main bf059848e872c4ff2af9613c8f99b1f7f7943a9b
# git tag archive/2026-12-28/origin-wip-p35-wave2-locked-slots 397dc137ccb9bd28a291aa34dd86fcbfba4de6df
# git tag archive/2026-12-28/origin-wip-p35-wave2b-synthfix 9a2d9022b622a8e9dad07ceeaa3c33b33977c9bc
# git tag archive/2026-12-28/origin-wip-phase4-cl c207128464ee5caff716d5239231f801e2064472
# git tag archive/2026-12-28/origin-wip-phase4b-docs 69cd658f115597dde9354a9e26ca2babfd81c1ad
# git tag archive/2026-12-28/origin-wip-p5-o1-reserve-het 243cffe96f77c7e8610391301b9c8a18ed4db89e
# git tag archive/2026-12-28/origin-wip-swarm-hub-dec28 05357dada2b595b9093d4759c583132b70bd6b67
# git push origin 'refs/tags/archive/2026-12-28/*'

# 3) Refresh remote refs read-only (NO --prune):
# git fetch origin

# 4) Remove stale linked worktrees only after human approval (one at a time).
#    --force is needed because .venv/data are untracked symlinks; double-check path!
#    Never remove /home/baku/programing/opensource/new-llm/tmt3 (root).
# git worktree remove --force /home/baku/.t3/worktrees/tmt3/<stale-worktree-name>
# git worktree prune
#
#    Stale/merged groups from §2:
#    - 18 worktrees pinned at d8a259f
#    - detached: .t3/worktrees/tmt3/main, t3-a03e0e8a-..., t3-d6e8bbb3-...
#    - merged branches: t3-089766c0, fix-phase4b-calib-cache, t3-2e5a4887,
#      t3-1fe6a7a3, t3-376b25e5, t3-65be68c3, t3-5926cc46, t3-da322b69,
#      t3-f1726472, t3-be633b88, t3-0f1f45e1, t3-99868cc1,
#      wip-p35-overnight-wave1, t3-77c28e71, t3-57660748, feat-path3-backbone-bak
#    - DO NOT TOUCH t3-241b2225 (deliverable branch) or the 12 KEEP worktrees.

# 5) Delete local branches only after archive tags are pushed and merged safety confirmed:
# git branch -d <merged-local-branch>          # safe: only merged
# git branch -D <patch-equivalent-local-branch> # only after human verifies tag/patch-equivalence
# git push origin --delete <remote-branch>      # only after human approval + archive tag pushed

# 6) Never delete/prune HuggingFace repos or files as part of this checklist.
#    Re-verify rima/agroaudit/HF state live; previous numbers are from 1fe3971 only.

# 7) Post-cleanup validation:
# bash tools/check_secrets.sh
# git status --short
# git worktree list
```

## 6. Non-negotiable guardrails

1. **`DO_NOT_TOUCH`:** root `/home/baku/programing/opensource/new-llm/tmt3` and its untracked `results/path3_bakeoff/` and `results/phase35/` directories. No reset, clean, checkout-overwrite, or deletion there.
2. **No branch/worktree/ref/HF deletion or pruning without human approval** and pushed archive tags for every non-merged tip.
3. **Unique commits are tracked above** (`git cherry` `+` markers matter): `feat/path3-backbone-bakeoff`, `docs/phase3-report`, `wip/p5-o1-reserve-het`, `wip/phase4-cl`, `wip/phase4b-docs`, `wip/phase5-prep-0cu`, `wip/phase5-prep-0cu-audit`, `wip/phase5-sprint-dec27`, `SWARM6`, `SWARM_ADR2`, `wip/swarm-s4-papers`, `swarm-s2-audit-moe-cl`, and the per-branch unique commits in §3.2–§3.4.
4. **Patch-equivalent ≠ ancestor:** Phase 3.5 (`P35*`) and local `fix-22`/`fix-24` SHAs are not ancestors of `origin/main` even though `git cherry` reports `-`. Tag the exact SHAs before pruning refs if preserving SHA history matters.
5. **`bash tools/check_secrets.sh`** must pass before any commit/push.
