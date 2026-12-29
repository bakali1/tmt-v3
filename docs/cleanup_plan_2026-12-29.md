# Cleanup Plan — Read-Only Multi-Host Repository, Worktree & HF Inventory (`2026-12-29`)

- **Base commit:** `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` (`origin/main`, post-PRs `#41–#47`; inventory snapshot base. Current `origin/main` is now `3ff68a86` after PR `#57` merged — see PRs snapshot below.)
- **Prior inventory:** `origin/wip/swarm-s6-cleanup-plan:docs/cleanup_plan_2026-12-28.md` (base `f205eab3`)
- **Deliverable branch:** `wip/swarm-s6-hygiene` (S6-02)
- **Mode:** **STRICTLY READ-ONLY — 0 deletions, 0 prunes, 0 branch/worktree/HF mutations.**
- **Snapshot note:** Live worktree/branch counts fluctuate while the `2026-12-29` swarm runs (`archlinux` snapshot below: 64 worktrees / 88 local / 41 remote; post-audit check: 75 worktrees / 104 local / 51 remote excl. `origin/HEAD`).
- **Hosts covered:** `archlinux` (live), `Mac M4` (`iMac-de-ADMIN.local`, live), `agroaudit` (live), `rima` (**ONLINE** — live `RIMA-05` snapshot).
- **GitHub PRs snapshot (live read-only `gh pr list`, 2026-12-29):** PR `#57` is **MERGED** at `3ff68a86` (merge commit `3ff68a86ffc682acd41fef19f2c1dc71016c7e23`, merged `2026-12-29T17:19:32Z`); open Draft PRs `#61–#67` at their final `V1-R4`-certified SHAs: `#61` `6b88d192`, `#62` `d8b8e8b0`, `#63` `6cd2c8a2`, `#64` `adc680c0`, `#65` `e69af8a1`, `#66` `0f55efc9`, `#67` `2ca9838f`. (`origin/wip/swarm-s1-backlog` is at `2cf9278300629e51fffb45572d111cc1e348dbc3`; pre-existing non-draft PR `#17` is also open per `gh pr list`.)
- **Open GitHub issues at snapshot:** `#29`, `#36`, `#37`, `#38`, `#39`, `#40` (6 open; `#27` closed; PRs `#41–#47` and `#57` merged; Draft PRs `#61–#67` open).

> [!CAUTION]
> **Zero-deletion policy:** Every `ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK` entry is a **candidate only** for a future human-approved pass after pushing archive tags for any unmerged commits and confirming no active thread references the worktree/branch. Never run `git reset --hard`, `git clean`, or delete HF files/prefixes autonomously.

## 1. Cross-Host Summary Counts

| Host | Status | Worktrees | Local Branches (merged / unmerged) | Remote Branches (merged / unmerged) | Notes |
|---|---|---:|---:|---:|---|
| `archlinux` | Live | **64** (21 KEEP / 40 candidate / 3 DNT) | **88** (55 / 33) | **41** (19 / 22) | Up from 50 wt / 67 local / 27 remote on `2026-12-28`. Untracked `results/` in root repo (`DO_NOT_TOUCH`). |
| `Mac M4` | Live | **3** (1 KEEP / 2 candidate / 0 DNT) | **3** (3 / 0) | *(same origin)* | `main` is clean at `f205eab3` (27 commits behind `origin/main`). `results/` empty. |
| `agroaudit` | Live | **16** (5 KEEP / 6 candidate / 5 DNT) | **24** (17 / 7) | *(same origin)* | Disk `/dev/sda1` 81% used (29G/38G, 7G free). No `results/` dir. 4 dirty + 1 detached `DO_NOT_TOUCH`. |
| `rima` | **Live (ONLINE)** | Not separately counted in `RIMA-05` (root + pre-existing `.t3` worktrees; temporary RIMA worktrees cleaned/pruned) | Not counted (`RIMA-05` summarized) | *(same origin)* | Root `/home/baku/Projects/new-llm/tmt-v3` on `wip/phase4b-v2` @ `6bad51f` clean; pre-existing `/home/baku/.t3/worktrees/tmt-v3/...` worktrees present; temporary RIMA worktrees cleaned/pruned; `/tmp/tmt3_swarm_wt` absent. Disk: `/` `457G` total / `261G` used / `173G` avail (`61%`); `/tmp` `5.8G` total / `1.5G` used / `4.4G` avail (`25%`). |

## 2. `archlinux` — Full Worktree Inventory (64 entries)

Untracked `?? .venv` and `?? data` in linked worktrees are shared symlinks and are not results. Root repo untracked `results/` directories (`results/path3_bakeoff/` ~332K, `results/phase35/` ~454M) and `docs/notes/mini-agi-slow-core-learning.md` are strictly **`DO_NOT_TOUCH`**. (`results/phase4b/` is ~402M on disk and ignored/not shown in `git status --short`.)

| # | Path | Branch | HEAD | `git status --short` | Recommendation | Notes |
|---:|---|---|---|---|---|---|
| 1 | `/home/baku/programing/opensource/new-llm/tmt3` | `main` | `90d1e1b` | `?? docs/notes/mini-agi-slow-core-learning.md; ?? results/path3_bakeoff/; ?? results/phase35/` | **DO_NOT_TOUCH** | Main repo root; holds untracked `results/path3_bakeoff/` (332K), `results/phase35/` (454M), and `docs/notes/mini-agi-slow-core-learning.md`. |
| 2 | `/home/baku/.t3/scratch/2026-12-26-orchestrator-pr-review-automation-339c5edb/arm4-doc` | `docs/p5-o1-arm4-results` | `cd88d90` | `clean` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 3 | `/home/baku/.t3/scratch/2026-12-26-orchestrator-pr-review-automation-339c5edb/scale` | `wip/phase5-scale-prep` | `b2ee0f3` | `clean` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 4 | `/home/baku/.t3/worktrees/tmt3/feat-path3-backbone-bak-835b17a0624d0014` | `feat/path3-backbone-bakeoff` | `358efa6` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 5 | `/home/baku/.t3/worktrees/tmt3/fix-phase4b-calib-cache-e74a693cc45868ce` | `fix/phase4b-calib-cache-decode` | `06d5c79` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 6 | `/home/baku/.t3/worktrees/tmt3/main` | `(detached HEAD)` | `e403969` | `clean` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached HEAD; verify no active thread before pruning. |
| 7 | `/home/baku/.t3/worktrees/tmt3/t3-03a747ef-7593ee864689c1ab` | `t3/s6-02-cleanup-archive-guide` | `e2b0819` | `?? .venv; ?? data` | **KEEP** | Unmerged branch; tag/review before any prune. |
| 8 | `/home/baku/.t3/worktrees/tmt3/t3-089766c0-da083e864c7183a4` | `chore/p35-b2-frozen-slots-consolidate` | `176eb6f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 9 | `/home/baku/.t3/worktrees/tmt3/t3-0d1408ca-55ab6450ff315d3f` | `wip/phase5-prep-0cu-audit` | `1fe3971` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 10 | `/home/baku/.t3/worktrees/tmt3/t3-0f1f45e1-1909bed69bbce15b` | `wip/p35-wave2b-synthfix` | `9a2d902` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 11 | `/home/baku/.t3/worktrees/tmt3/t3-1341c037-626eea4bb9576f1a` | `t3/archlinux-research-recon-phase4` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 12 | `/home/baku/.t3/worktrees/tmt3/t3-1fe6a7a3-890d6f132c8702a0` | `wip/fix-34-swiglu-hook-guard` | `1c15b18` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 13 | `/home/baku/.t3/worktrees/tmt3/t3-241b2225-96b751c1463362b3` | `wip/swarm-s6-cleanup-plan` | `d9652df` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 14 | `/home/baku/.t3/worktrees/tmt3/t3-24f93059-ccd570ba9f5bc768` | `t3/24f93059` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 15 | `/home/baku/.t3/worktrees/tmt3/t3-2ceb2829-3d2cda7bbca4a94c` | `t3/2ceb2829` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 16 | `/home/baku/.t3/worktrees/tmt3/t3-2e5a4887-a64b4f6a601ce7b3` | `t3/compare-mini-agi-implementation` | `e403969` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 17 | `/home/baku/.t3/worktrees/tmt3/t3-301e2d62-b57018701099d076` | `t3/review-phase4b-key-cache-decode-1` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 18 | `/home/baku/.t3/worktrees/tmt3/t3-376b25e5-db7596b7cd5e189d` | `t3/sub-orchestrator-mission-b-bug-audit` | `9effc9b` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 19 | `/home/baku/.t3/worktrees/tmt3/t3-3f9a8252-391bb3a4c4bf7f9e` | `wip/swarm-s4-papers` | `e2b0819` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 20 | `/home/baku/.t3/worktrees/tmt3/t3-4430692c-c5b06e68436b6586` | `t3/re-review-corrected-benchmarks-and` | `7e2deb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 21 | `/home/baku/.t3/worktrees/tmt3/t3-50aa3e04-71bf6764786a5f59` | `t3/50aa3e04` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 22 | `/home/baku/.t3/worktrees/tmt3/t3-50ba54ff-552bc2e41dd1f939` | `t3/review-phase4b-key-cache-decode` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 23 | `/home/baku/.t3/worktrees/tmt3/t3-57660748-c7a937d20b532df9` | `wip/fix-24-29-data-sep` | `245cd24` | `?? .venv; ?? data` | **KEEP** | Unmerged branch; tag/review before any prune. |
| 24 | `/home/baku/.t3/worktrees/tmt3/t3-5792b25f-1e053fd45d4d3d2c` | `wip/swarm-hub-dec28` | `05357da` | `M swarm/PROGRESS.md;  M swarm/board.json; ?? .venv; ?? data` | **DO_NOT_TOUCH** | Dirty worktree: M swarm/PROGRESS.md;  M swarm/board.json |
| 25 | `/home/baku/.t3/worktrees/tmt3/t3-58f11c94-b89ed62e2826c1d7` | `t3/58f11c94` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 26 | `/home/baku/.t3/worktrees/tmt3/t3-5926cc46-e87c85561d317684` | `t3/sub-orchestrator-p1p3-bugfix-parallel` | `15d6751` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 27 | `/home/baku/.t3/worktrees/tmt3/t3-598d0573-b68d237bc81a3862` | `t3/s2-01-bug-slop-audit-moe-cl` | `e2b0819` | `?? .venv; ?? data` | **KEEP** | Unmerged branch; tag/review before any prune. |
| 28 | `/home/baku/.t3/worktrees/tmt3/t3-5a221466-150c2453cd2088a5` | `wip/swarm-s3-eval-v2plus` | `691659a` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 29 | `/home/baku/.t3/worktrees/tmt3/t3-5c09fa58-c7dacd0159cd5d46` | `t3/independent-t0-parity-and-invalidation` | `7e2deb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 30 | `/home/baku/.t3/worktrees/tmt3/t3-65be68c3-d940b8ce07efb4cd` | `wip/adr0006-gap-to-joint` | `9effc9b` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 31 | `/home/baku/.t3/worktrees/tmt3/t3-66a43a04-e806e17818925637` | `t3/66a43a04` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 32 | `/home/baku/.t3/worktrees/tmt3/t3-6a802cb2-0cad2aca77930eee` | `t3/independent-parity-review-pr-44` | `7e2deb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 33 | `/home/baku/.t3/worktrees/tmt3/t3-77c28e71-c59dd302bb14fade` | `wip/fix-22-23-27-28-upcycle` | `934abf1` | `?? .venv; ?? data` | **KEEP** | Unmerged branch; tag/review before any prune. |
| 34 | `/home/baku/.t3/worktrees/tmt3/t3-81baee8b-a2616bff04602283` | `wip/swarm-s1-forensics` | `9bdae75` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 35 | `/home/baku/.t3/worktrees/tmt3/t3-8a1d2cff-a5a4ce0ae23265f6` | `t3/8a1d2cff` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 36 | `/home/baku/.t3/worktrees/tmt3/t3-9976469d-899be66cd508ab37` | `wip/b2-proto-n-experts` | `90d1e1b` | `M tests/test_p5_o1_reserve_het.py;  M tools/run_phase35_upcycle.py; ?? .venv; ?? data` | **DO_NOT_TOUCH** | Dirty worktree: M tests/test_p5_o1_reserve_het.py;  M tools/run_phase35_upcycle.py |
| 37 | `/home/baku/.t3/worktrees/tmt3/t3-99868cc1-8057725758867be1` | `wip/p35-w2a-unconfounded-s1` | `55f475d` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 38 | `/home/baku/.t3/worktrees/tmt3/t3-9c620629-d99b8ffa59befc8d` | `t3/9c620629` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 39 | `/home/baku/.t3/worktrees/tmt3/t3-9dcb965e-897081ea9c89a063` | `t3/phase35-upcycling-dataset` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 40 | `/home/baku/.t3/worktrees/tmt3/t3-a03e0e8a-77dc1781ef8190d6` | `(detached HEAD)` | `1dee707` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached HEAD; verify no active thread before pruning. |
| 41 | `/home/baku/.t3/worktrees/tmt3/t3-a1706a6a-1acd68a5e4a4da9a` | `t3/s4-02a-idea-portfolio-draft-archlinux` | `90d1e1b` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 42 | `/home/baku/.t3/worktrees/tmt3/t3-aa99fda1-1115b625c88d3c2a` | `t3/independent-cpu-parity-review-pr-45` | `7e2deb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 43 | `/home/baku/.t3/worktrees/tmt3/t3-b4063a0e-ab9421c6ab077bef` | `wip/p5-o1-reserve-het` | `243cffe` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 44 | `/home/baku/.t3/worktrees/tmt3/t3-b46ecde7-c244f9ea71336e47` | `t3/b46ecde7` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 45 | `/home/baku/.t3/worktrees/tmt3/t3-b60a685d-5eabda9d2f588fdb` | `wip/swarm-s6-adr-drift` | `bd28b9c` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 46 | `/home/baku/.t3/worktrees/tmt3/t3-be633b88-a67fe9761ac65ace` | `t3/sub-orchestrator-pr31-33-rebase-cleanup` | `d2f95b1` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 47 | `/home/baku/.t3/worktrees/tmt3/t3-bfa5c7ee-510f68770457bc49` | `wip/swarm-s6-adr-drift-v2` | `c9e3e95` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 48 | `/home/baku/.t3/worktrees/tmt3/t3-d5312e1c-1653cf01259691b4` | `wip/phase5-sprint-dec27` | `9d86228` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 49 | `/home/baku/.t3/worktrees/tmt3/t3-d5eee638-5909b0ca2de00c50` | `t3/d5eee638` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 50 | `/home/baku/.t3/worktrees/tmt3/t3-d6c5b39c-7e80e56c66865c25` | `t3/research-hf-bootstrap-check` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 51 | `/home/baku/.t3/worktrees/tmt3/t3-d6e8bbb3-07c90b1dc80c3485` | `(detached HEAD)` | `6bc919b` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Detached HEAD; verify no active thread before pruning. |
| 52 | `/home/baku/.t3/worktrees/tmt3/t3-d78f4ac2-a9296f77c4a72e35` | `wip/swarm-s2-audit-core` | `30868f9` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 53 | `/home/baku/.t3/worktrees/tmt3/t3-da322b69-7514cdc763f2c4b9` | `t3/sub-orchestrator-p5-o1-gate-and-run` | `15d6751` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 54 | `/home/baku/.t3/worktrees/tmt3/t3-eab0bbae-d934dc195499aa2e` | `t3/fresh-independent-sign-off-pr-47-sdpa` | `7e2deb4` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 55 | `/home/baku/.t3/worktrees/tmt3/t3-efc18c3b-4ed49fc7d8d93e8c` | `t3/efc18c3b` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 56 | `/home/baku/.t3/worktrees/tmt3/t3-f1726472-f80a95eb334efbc0` | `wip/p5-prereq-fixes` | `15d6751` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 57 | `/home/baku/.t3/worktrees/tmt3/t3-f3f77cd9-1864e5ab4f0696b2` | `t3/f3f77cd9` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 58 | `/home/baku/.t3/worktrees/tmt3/t3-f4f7d2d2-a15c2c45faa8aa52` | `wip/phase5-prep-0cu` | `1359537` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 59 | `/home/baku/.t3/worktrees/tmt3/t3-f8d97a31-c02d3f63e8bd4430` | `t3/tmtv3-readonly-audit` | `d8a259f` | `clean` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 60 | `/home/baku/.t3/worktrees/tmt3/t3-fb7f4c73-8b38d8b826343fcd` | `t3/phase0-readonly-bootstrap-scout` | `d8a259f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 61 | `/home/baku/.t3/worktrees/tmt3/wip-opt-t0-eval-cache-34a7792ac2edfa79` | `wip/opt-t0-eval-cache` | `95ae39f` | `?? .venv; ?? data` | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** | Merged into `origin/main` (`90d1e1b`); clean (symlinks only or empty). |
| 62 | `/home/baku/.t3/worktrees/tmt3/wip-p35-overnight-wave1-ef6818afd3436a28` | `wip/p35-overnight-wave1` | `ca77808` | `?? .venv; ?? data` | **KEEP** | Unmerged active/historical branch; retain until archived/merged. |
| 63 | `/tmp/tmt3_swarm_wt/hub` | `wip/swarm-hub-dec29` | `ed1664a` | `M swarm/PROGRESS.md;  M swarm/board.json;  M swarm/board.ndjson;  M swarm/locks.json (+1 more)` | **KEEP** | Active 2026-12-29 swarm worktree. |
| 64 | `/tmp/tmt3_swarm_wt/s6-hygiene` | `wip/swarm-s6-hygiene` | `90d1e1b` | `clean` | **KEEP** | Active 2026-12-29 swarm worktree. |

## 3. `archlinux` — Unmerged Local Branches (33 branches)

| Branch | HEAD | Date | Ahead of `origin/main` | Upstream | Top Subject |
|---|---|---|---:|---|---|
| `wip/phase5-sprint-dec27` | `9d86228` | 2026-12-27 | `+9` | `origin/wip/phase5-sprint-dec27` | docs(phase5): record Batch 3 reverse-order and r64 ceiling results and final CU ledger |
| `t3/sub-orchestrator-p35-w2a-unconfounded-s1` | `9a2d902` | 2026-12-26 | `+8` | *(none)* | docs(phase35): record Wave 2b synthfix results and T3 slot1 skip telemetry |
| `wip/p35-w2a-unconfounded-s1` | `55f475d` | 2026-12-26 | `+8` | `origin/wip/p35-w2a-unconfounded-s1` | docs(phase35): record Wave 2a unconfounded seed-1 results (3/3 arms) |
| `wip/p35-wave2b-synthfix` | `9a2d902` | 2026-12-26 | `+8` | `origin/wip/p35-wave2-locked-slots` | docs(phase35): record Wave 2b synthfix results and T3 slot1 skip telemetry |
| `wip/swarm-s3-eval-v2plus` | `691659a` | 2026-12-28 | `+7` | `origin/wip/swarm-s3-eval-v2plus` | feat(eval): add eval_v2+ 0-CU spec, manifest builder and tests |
| `wip/swarm-s6-adr-drift-v2` | `c9e3e95` | 2026-12-28 | `+7` | `origin/wip/swarm-s6-adr-drift-v2` | docs: revise ADR drift audit 2026-12-28 |
| `t3/s1-01-p5-o1-4-anomaly-forensics` | `05357da` | 2026-12-28 | `+6` | *(none)* | chore(swarm): HB#2 telemetry row |
| `t3/s2-02-core-eval-train-audit-deepseek` | `05357da` | 2026-12-28 | `+6` | *(none)* | chore(swarm): HB#2 telemetry row |
| `t3/s3-03-v2-eval-spec-builder` | `05357da` | 2026-12-28 | `+6` | *(none)* | chore(swarm): HB#2 telemetry row |
| `t3/s6-01-revise-adr-drift-audit` | `05357da` | 2026-12-28 | `+6` | *(none)* | chore(swarm): HB#2 telemetry row |
| `t3/s6-02-cleanup-guide-deepseek` | `05357da` | 2026-12-28 | `+6` | *(none)* | chore(swarm): HB#2 telemetry row |
| `t3/sub-orchestrator-p35-wave2b-synthfix` | `397dc13` | 2026-12-26 | `+6` | *(none)* | docs(phase35): record Wave 2a locked-slot results and Stage 0 SYNTH audit |
| `wip/swarm-hub-dec28` | `05357da` | 2026-12-28 | `+6` | `origin/wip/swarm-hub-dec28` | chore(swarm): HB#2 telemetry row |
| `wip/phase5-prep-0cu` | `1359537` | 2026-12-27 | `+5` | `origin/wip/phase5-prep-0cu` | docs(phase5): finalize Batch 3 results and 10.46 CU remaining headroom in blueprint |
| `feat/path3-backbone-bakeoff` | `358efa6` | 2026-12-25 | `+3` | `origin/feat/path3-backbone-bakeoff` | test(pretrain): remove duplicate fused AdamW step-device test |
| `wip/p35-overnight-wave1` | `ca77808` | 2026-12-26 | `+3` | *(none)* | feat(phase35): add leak-free cl_train proto_mean source |
| `wip/p5-o1-reserve-het` | `243cffe` | 2026-12-27 | `+3` | `origin/wip/p5-o1-reserve-het` | docs(p5-o1): record Step 0 gate, 3-arm reserve-replay results, HF SHAs, and E49 note |
| `wip/fix-22-23-27-28-upcycle` | `934abf1` | 2026-12-27 | `+2` | `origin/wip/fix-22-23-27-28-upcycle` | fix(upcycle): address Tier-2 review blockers and should-fix items |
| `wip/phase4-cl` | `c207128` | 2026-12-21 | `+2` | `origin/wip/phase4-cl` | cleanup: drop removed TMT_MX150_KERNELS gate refs |
| `wip/swarm-s6-adr-drift` | `bd28b9c` | 2026-12-28 | `+2` | *(none)* | docs: ADR drift audit 2026-12-28 (ADR vs live code reconciliation) |
| `t3/s2-01-bug-slop-audit-moe-cl` | `e2b0819` | 2026-12-28 | `+1` | *(none)* | chore(swarm): initialize zero-CU Flint-only swarm hub state |
| `t3/s4-01-api-paper-scout` | `e2b0819` | 2026-12-28 | `+1` | *(none)* | chore(swarm): initialize zero-CU Flint-only swarm hub state |
| `t3/s6-01-adr-vs-code-drift-audit` | `e2b0819` | 2026-12-28 | `+1` | *(none)* | chore(swarm): initialize zero-CU Flint-only swarm hub state |
| `t3/s6-02-cleanup-archive-guide` | `e2b0819` | 2026-12-28 | `+1` | *(none)* | chore(swarm): initialize zero-CU Flint-only swarm hub state |
| `t3/sub-orchestrator-mission-d-phase5` | `4ecc13b` | 2026-12-27 | `+1` | *(none)* | docs(adr0006): add 0-CU router anatomy, SYNTH shift, T1, E49, and LoRA diagnostics |
| `wip/fix-24-29-data-sep` | `245cd24` | 2026-12-27 | `+1` | `origin/wip/fix-24-29-data-sep` | fix(#24,#29): disjoint separability windows and counts_for_steps bounds |
| `wip/phase4b-docs` | `69cd658` | 2026-12-23 | `+1` | *(none)* | docs: Phase 4b post-grant CU matrix, synth-fact breakdown and 0-CU data audit |
| `wip/phase5-prep-0cu-audit` | `1fe3971` | 2026-12-27 | `+1` | *(none)* | docs(audit): add 3-host repo, worktree, HF, and ADR drift inventory (0 deletions) |
| `wip/swarm-hub-dec29` | `ed1664a` | 2026-12-29 | `+1` | `origin/wip/swarm-hub-dec29` | chore(swarm): Turn-0 hub bootstrap (origin/main 90d1e1b9, rima offline, Mac M4 gpt-6-luna override) |
| `wip/swarm-s1-forensics` | `9bdae75` | 2026-12-28 | `+1` | *(none)* | docs(p5-o1): add zero-CU forensics report for 4 anomalies |
| `wip/swarm-s2-audit-core` | `30868f9` | 2026-12-28 | `+1` | `origin/wip/swarm-s2-audit-core` | docs: add S2-02 core/eval/train audit |
| `wip/swarm-s4-papers` | `e2b0819` | 2026-12-28 | `+1` | *(none)* | chore(swarm): initialize zero-CU Flint-only swarm hub state |
| `wip/swarm-s6-cleanup-plan` | `d9652df` | 2026-12-28 | `+1` | `origin/wip/swarm-s6-cleanup-plan` | docs(cleanup): add read-only repo/worktree inventory and safe cleanup plan (0 deletions) |

## 4. `archlinux` — Merged Local Branches (55 branches)

All 55 branches below are ancestors of `origin/main` (`90d1e1b`). Only `main` is `KEEP`.

| Branch | HEAD | Date | Upstream | Recommendation |
|---|---|---|---|---|
| `chore/p35-b2-frozen-slots-consolidate` | `176eb6f` | 2026-12-26 | `origin/chore/p35-b2-frozen-slots-consolidate` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `docs/p5-o1-arm4-results` | `cd88d90` | 2026-12-28 | `origin/docs/p5-o1-arm4-results` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `fix/phase4b-calib-cache-decode` | `06d5c79` | 2026-12-23 | `origin/fix/phase4b-calib-cache-decode` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `main` | `90d1e1b` | 2026-12-29 | `origin/main` | KEEP |
| `t3/24f93059` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/2ceb2829` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/50aa3e04` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/58f11c94` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/66a43a04` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/8a1d2cff` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/9c620629` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/archlinux-research-recon-phase4` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/b46ecde7` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/compare-mini-agi-implementation` | `e403969` | 2026-12-25 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/d5eee638` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/efc18c3b` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/f3f77cd9` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/fresh-independent-sign-off-pr-47-sdpa` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/independent-cpu-parity-review-pr-45` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/independent-parity-review-pr-44` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/independent-t0-parity-and-invalidation` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/lane-2-fix-24-and-29-data-sep` | `15d6751` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/lane-3-fix-22-23-27-28-upcycle` | `15d6751` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/master-orchestrator-charter` | `f205eab` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/phase0-readonly-bootstrap-scout` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/phase35-upcycling-dataset` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/phase5-4host-eval-opt` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/re-review-corrected-benchmarks-and` | `7e2deb4` | 2026-12-28 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/research-hf-bootstrap-check` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/review-phase4b-key-cache-decode` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/review-phase4b-key-cache-decode-1` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/s4-02a-idea-portfolio-draft-archlinux` | `90d1e1b` | 2026-12-29 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-adr0006-gap-to-joint` | `cf70d1d` | 2026-12-26 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-issue34-sync-and-audit` | `41dcefc` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-mission-a-adr0006-pr` | `173aaae` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-mission-b-bug-audit` | `9effc9b` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-p1p3-bugfix-parallel` | `15d6751` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-p35-consolidate-pr` | `e403969` | 2026-12-25 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-p5-o1-gate-and-run` | `15d6751` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-p5-o1-stage1-run` | `d2f95b1` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-p5-prereq-0cu` | `a3fdd20` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-phase5-sprint-gpu` | `9effc9b` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/sub-orchestrator-pr31-33-rebase-cleanup` | `d2f95b1` | 2026-12-27 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/tmtv3-readonly-audit` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/verify-phase4b-merge-worktree-cleanup` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `t3/verify-phase4b-v2-cpu-gates` | `d8a259f` | 2026-12-21 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/adr0006-gap-to-joint` | `9effc9b` | 2026-12-27 | `origin/main` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/b2-proto-n-experts` | `90d1e1b` | 2026-12-29 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/fix-34-swiglu-hook-guard` | `1c15b18` | 2026-12-27 | `origin/wip/fix-34-swiglu-hook-guard` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/opt-mixed-rank-dispatch` | `5dc622a` | 2026-12-28 | `origin/wip/opt-mixed-rank-dispatch` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/opt-t0-eval-cache` | `95ae39f` | 2026-12-28 | `origin/wip/opt-t0-eval-cache` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/p5-prereq-fixes` | `15d6751` | 2026-12-27 | `origin/wip/p5-prereq-fixes` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/phase4b-moe` | `cb0899a` | 2026-12-21 | `origin/wip/phase4b-moe` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/phase5-scale-prep` | `b2ee0f3` | 2026-12-28 | `origin/wip/phase5-scale-prep` | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |
| `wip/swarm-s6-hygiene` | `90d1e1b` | 2026-12-29 | *(none)* | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK |

## 5. Remote Branches (`refs/remotes/origin`, 41 excluding `origin/HEAD`)

| Branch | HEAD | Date | Status vs `origin/main` | Recommendation | Top Subject |
|---|---|---|---|---|---|
| `origin/docs/phase3-report` | `0fb8c30` | 2026-12-26 | unmerged (`+1`) | KEEP | docs: add Phase 3 gestation report |
| `origin/feat/path3-backbone-bakeoff` | `358efa6` | 2026-12-25 | unmerged (`+3`) | KEEP | test(pretrain): remove duplicate fused AdamW step-device test |
| `origin/feat/phase35-lora-upcycle` | `8f1dbb9` | 2026-12-25 | unmerged (`+2`) | KEEP | feat(phase35): add leak-free centered L6 proto router (proto_mean) and B2_PROTO Option-A CLI/calibration |
| `origin/wip/p35-overnight-main` | `bf05984` | 2026-12-26 | unmerged (`+4`) | KEEP | docs(phase35): record overnight autonomous run results (r3b + Wave 1) |
| `origin/wip/p35-w2a-unconfounded-s1` | `55f475d` | 2026-12-26 | unmerged (`+8`) | KEEP | docs(phase35): record Wave 2a unconfounded seed-1 results (3/3 arms) |
| `origin/wip/p35-wave2-locked-slots` | `397dc13` | 2026-12-26 | unmerged (`+6`) | KEEP | docs(phase35): record Wave 2a locked-slot results and Stage 0 SYNTH audit |
| `origin/wip/p35-wave2b-synthfix` | `9a2d902` | 2026-12-26 | unmerged (`+8`) | KEEP | docs(phase35): record Wave 2b synthfix results and T3 slot1 skip telemetry |
| `origin/wip/phase4-cl` | `c207128` | 2026-12-21 | unmerged (`+2`) | KEEP | cleanup: drop removed TMT_MX150_KERNELS gate refs |
| `origin/wip/phase4b-docs` | `69cd658` | 2026-12-23 | unmerged (`+1`) | KEEP | docs: Phase 4b post-grant CU matrix, synth-fact breakdown and 0-CU data audit |
| `origin/wip/phase5-prep-0cu` | `1359537` | 2026-12-27 | unmerged (`+5`) | KEEP | docs(phase5): finalize Batch 3 results and 10.46 CU remaining headroom in blueprint |
| `origin/wip/phase5-prep-0cu-audit` | `1fe3971` | 2026-12-27 | unmerged (`+1`) | KEEP | docs(audit): add 3-host repo, worktree, HF, and ADR drift inventory (0 deletions) |
| `origin/wip/phase5-sprint-dec27` | `9d86228` | 2026-12-27 | unmerged (`+9`) | KEEP | docs(phase5): record Batch 3 reverse-order and r64 ceiling results and final CU ledger |
| `origin/wip/swarm-hub-dec28` | `b8b31a6` | 2026-12-28 | unmerged (`+7`) | KEEP | chore(swarm): record Iceman preflight |
| `origin/wip/swarm-hub-dec29` | `ed1664a` | 2026-12-29 | unmerged (`+1`) | KEEP | chore(swarm): Turn-0 hub bootstrap (origin/main 90d1e1b9, rima offline, Mac M4 gpt-6-luna override) |
| `origin/wip/swarm-s1-forensics` | `9bdae75` | 2026-12-28 | unmerged (`+1`) | KEEP | docs(p5-o1): add zero-CU forensics report for 4 anomalies |
| `origin/wip/swarm-s2-audit-core` | `30868f9` | 2026-12-28 | unmerged (`+1`) | KEEP | docs: add S2-02 core/eval/train audit |
| `origin/wip/swarm-s2-audit-moe-cl` | `324fbe6` | 2026-12-28 | unmerged (`+1`) | KEEP | docs(audit): S2-01 bug & AI-slop audit of src/tmt3/moe/ and src/tmt3/cl/ |
| `origin/wip/swarm-s2-audit-tools` | `35c15ba` | 2026-12-28 | unmerged (`+1`) | KEEP | audit(docs): S2-03 tools/configs bug & AI-slop audit report |
| `origin/wip/swarm-s3-eval-v2plus` | `691659a` | 2026-12-28 | unmerged (`+7`) | KEEP | feat(eval): add eval_v2+ 0-CU spec, manifest builder and tests |
| `origin/wip/swarm-s4-papers` | `359088e` | 2026-12-28 | unmerged (`+1`) | KEEP | docs(research): add stdlib paper scout and 42 verified tmt-v3 papers |
| `origin/wip/swarm-s6-adr-drift-v2` | `c9e3e95` | 2026-12-28 | unmerged (`+7`) | KEEP | docs: revise ADR drift audit 2026-12-28 |
| `origin/wip/swarm-s6-cleanup-plan` | `d9652df` | 2026-12-28 | unmerged (`+1`) | KEEP | docs(cleanup): add read-only repo/worktree inventory and safe cleanup plan (0 deletions) |
| `origin/chore/p35-b2-frozen-slots-consolidate` | `176eb6f` | 2026-12-26 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | docs(phase35): address Tier-1 review (W2b s0+s1 skip total and BWT* file-majority caveat) |
| `origin/docs/append-path3-phase35-results` | `0cf4522` | 2026-12-25 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | docs(results): address Helium review on PR #15 (anchor OOD SE units, PR #14 SHA, clarifications) |
| `origin/docs/p5-o1-arm4-results` | `cd88d90` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Explain Arm 4 routing penalty and later-stage training cost |
| `origin/fix/fused-adamw-resume-step-device` | `3a6cf51` | 2026-12-25 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | fix(pretrain): restore fused AdamW step scalars on param.device |
| `origin/main` | `90d1e1b` | 2026-12-29 | merged | KEEP | Merge pull request #47 from bakali1/wip/opt-t0-eval-cache |
| `origin/wip/adr0006-gap-to-joint` | `173aaae` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | docs(adr0006): fix eval/param/stat notes, amend ADR-0027, append RESULTS.md |
| `origin/wip/fix-22-23-27-28-upcycle` | `bec7cbd` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | test(adr0006): pad task eval blobs in proto dual-eval test to satisfy #22 guard |
| `origin/wip/fix-24-29-data-sep` | `c546b76` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | fix(#24,#29): disjoint separability windows and counts_for_steps bounds |
| `origin/wip/fix-25-26-moe-serving` | `c0a6aaf` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | fix(moe): guard slot-mode/metadata on package apply (#25) and zero omitted proto_mean (#26) |
| `origin/wip/fix-34-swiglu-hook-guard` | `1c15b18` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | test(fix-34): read vocab size from model embedding instead of config |
| `origin/wip/opt-eval-pipeline-speed` | `9c3d0c0` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Correct eval parity and timing benchmarks |
| `origin/wip/opt-mixed-rank-dispatch` | `5dc622a` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Optimize mixed-rank Adapter-MoE dispatch with packed rank groups |
| `origin/wip/opt-stage-io-and-sync` | `34f4f6f` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Avoid duplicate Phase 3.5 bundle hashing |
| `origin/wip/opt-t0-eval-cache` | `95ae39f` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Invalidate T0 snapshots when SDPA backend selection changes on CPU or CUDA |
| `origin/wip/p5-o1-reserve-het` | `2bf9119` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Require a successful session query before treating the account as idle |
| `origin/wip/p5-prereq-fixes` | `15d6751` | 2026-12-27 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | docs(p5-prereq): add s1 trace, 0-CU blend sweep, E49 closure, and P5-O1 recommendation |
| `origin/wip/phase4b-moe` | `13ff804` | 2026-12-22 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | phase4b: record v2 seed-0 results for B2_proto, B3_fixed, B0_r64 |
| `origin/wip/phase4b-v2` | `6bad51f` | 2026-12-25 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | docs(phase4b): append verified paid T4 v2 seed-0 results (B2_PROTO_V2, B3_V2, B0_ASYM) |
| `origin/wip/phase5-scale-prep` | `b2ee0f3` | 2026-12-28 | merged | ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK | Apply full overlap checks to v3 unpinned windows and require explicit larger-ruler opt-in |

## 6. `Mac M4` (`iMac-de-ADMIN.local`) — Read-Only Inventory

Repo root: `/Users/ests21/project/tmt-v3` | `main` HEAD: `f205eab3` (27 commits behind `origin/main` `90d1e1b9`) | Disk: `results/` contains only `.gitkeep` (~6.9M checkout).

### 6.1 Worktrees (3)

| Path | Branch | HEAD | Status | Recommendation |
|---|---|---|---|---|
| `/Users/ests21/project/tmt-v3` | `main` | `f205eab` | clean (`[behind 27]`) | **KEEP** |
| `/Users/ests21/.t3/worktrees/tmt-v3/t3-455c0618-ed0e173127f5a1e5` | `t3/run-in-userspace` | `f205eab` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| `/Users/ests21/.t3/worktrees/tmt-v3/wip-opt-mixed-rank-disp-1f0fefd9ab27ead9` | `wip/opt-mixed-rank-dispatch` | `5dc622a` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |

### 6.2 Local Branches (3)

All 3 local branches (`main`, `t3/run-in-userspace`, `wip/opt-mixed-rank-dispatch`) are merged into `origin/main` (0 unmerged).

### 6.3 `/tmp/tmt3*` Notes

- `/tmp/tmt3_swarm_wt/` (active venv + swarm dir)
- Small log/text files: `/tmp/tmt3_caffeinate.log` (0 B), `/tmp/tmt3_oc_models_out.txt` (298 B), `/tmp/tmt3_oc_stderr.txt` (0 B), `/tmp/tmt3_oc_stdout.txt` (256 B).

## 7. `agroaudit` — Read-Only Inventory

Repo root: `/home/baku/project/new-llm/tmt-v3` | `main` HEAD: `90d1e1b` (clean, up to date) | Disk: `/dev/sda1` `38G` total, `29G` used, `7G` free (`81%`). No `results/` directory. No `.venv`/`pytest`/service edits performed; no HF calls performed.

### 7.1 Worktrees (16)

| # | Path | Branch | HEAD | Status | Recommendation |
|---:|---|---|---|---|---|
| 1 | `/home/baku/project/new-llm/tmt-v3` | `main` | `90d1e1b` | clean | **KEEP** |
| 2 | `/home/baku/.t3/worktrees/tmt-v3/t3-33c47cde-0c55cb85f89dcb9f` | `t3/s4-01-live-paper-scout-agroaudit` | `90d1e1b` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 3 | `/home/baku/.t3/worktrees/tmt-v3/t3-35ef5e61-6dae544119e41a1d` | `wip/swarm-s4-papers` | `359088e` | dirty: staged `D` + untracked `tools/scout_papers.py` | **DO_NOT_TOUCH** |
| 4 | `/home/baku/.t3/worktrees/tmt-v3/t3-45e17d91-be7e524f8f078451` | `wip/adr0006-gap-to-joint` | `03bc1c4` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 5 | `/home/baku/.t3/worktrees/tmt-v3/t3-566e7b94-1e231a76d1e08ddf` | `t3/s4-01a-paper-scout-hy4-flash-free` | `f205eab` | dirty: staged `A` paper scout files | **DO_NOT_TOUCH** |
| 6 | `/home/baku/.t3/worktrees/tmt-v3/t3-63dfd12f-88af0d23465a4b10` | `wip/swarm-hub-dec28` | `b8b31a6` | dirty: `M swarm/PROGRESS.md`, `M swarm/board.jsonl`, `?? .opencode/` | **DO_NOT_TOUCH** |
| 7 | `/home/baku/.t3/worktrees/tmt-v3/t3-8f733e24-fb92603057933321` | `wip/swarm-s2-audit-moe-cl` | `324fbe6` | clean | **KEEP** (unmerged `+1`) |
| 8 | `/home/baku/.t3/worktrees/tmt-v3/t3-90e9b031-1eb2d0a9f0313f1b` | `wip/fix-25-26-moe-serving` | `f99d705` | clean | **KEEP** (unmerged `+1`) |
| 9 | `/home/baku/.t3/worktrees/tmt-v3/t3-c70a6a57-db3e8a9d02fa1335` | *(detached)* | `e55c323` | clean | **DO_NOT_TOUCH** |
| 10 | `/home/baku/.t3/worktrees/tmt-v3/t3-d45ab515-bef4bfa5a5eb4ee0` | `t3/launch-stage-2-paid-t4-supervisor-on-1` | `cf70d1d` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 11 | `/home/baku/.t3/worktrees/tmt-v3/t3-d98f0523-4d45655978a30169` | `t3/s4-01-api-paper-scout-agro-r2` | `f205eab` | dirty: `?? tools/scout_papers.py` | **DO_NOT_TOUCH** |
| 12 | `/home/baku/.t3/worktrees/tmt-v3/t3-da314d40-5fb9822690e88da7` | `wip/swarm-s2-audit-tools` | `35c15ba` | clean | **KEEP** (unmerged `+1`) |
| 13 | `/home/baku/.t3/worktrees/tmt-v3/t3-e4be7282-cc0a05e671a03fd6` | `wip/swarm-s2-audit-core` | `f205eab` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 14 | `/home/baku/.t3/worktrees/tmt-v3/t3-e4dac47b-6b78a9a2c15908dc` | `t3/s4-01-api-paper-scout-hb-2` | `f205eab` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 15 | `/home/baku/.t3/worktrees/tmt-v3/wip-opt-stage-io-and-sy-e0e053f11` | `wip/opt-stage-io-and-sync` | `34f4f6f` | clean | **ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK** |
| 16 | `/tmp/opencode/wt-p35-wave2b-synthfix` | `wip/p35-wave2b-synthfix` | `4dc39a0` | clean | **KEEP** (unmerged `+7`) |

### 7.2 Unmerged Local Branches on `agroaudit` (7 of 24)

| Branch | HEAD | Ahead of `origin/main` | Summary |
|---|---|---:|---|
| `docs/phase3-report` | `0fb8c30` | `+1` | Phase 3 gestation report |
| `wip/fix-25-26-moe-serving` | `f99d705` | `+1` | Pre-squash commit for `#25`/`#26` (merged via PR `#32`/`#33` line) |
| `wip/p35-wave2b-synthfix` | `4dc39a0` | `+7` | Wave 2b synthfix branch |
| `wip/swarm-hub-dec28` | `b8b31a6` | `+7` | Dec-28 swarm hub |
| `wip/swarm-s2-audit-moe-cl` | `324fbe6` | `+1` | S2-01 audit doc |
| `wip/swarm-s2-audit-tools` | `35c15ba` | `+1` | S2-03 audit doc |
| `wip/swarm-s4-papers` | `359088e` | `+1` | S4-01 paper scout & 42 verified papers |

## 8. `rima` — Live `RIMA-05` Read-Only Inventory

Source: `origin/wip/swarm-s1-backlog:docs/rima_mx150_verification_2026-12-29.md` (`2cf9278300629e51fffb45572d111cc1e348dbc3`). `RIMA-05` (local branch/worktree hygiene inventory) was completed in Batch 2 with **`0` deletions**; status per report: **PASS — read-only inventory clean**.

### 8.1 Host / GPU / Runtime / Disk / Status (Verbatim)

- **Host:** `rima` (`b4d8eed4-9b42-497f-94d5-d5512eb65650`)
- **GPU:** `NVIDIA GeForce MX150`, compute capability **`6.1`**, `4027 MiB / 4096 MiB` free before and after, `29°C`
- **Runtime:** Python `3.12.16`, PyTorch `2.7.1+cu126`, CUDA `12.6`, Triton `3.3.1` (`/home/baku/Projects/new-llm/tmt3/.venv-gpu-torch/bin/python`)
- **Serialization:** strictly 1 CUDA worker at a time via `hub_lock.py` (`--host rima --heavy`) + `flock /tmp/rima_mx150.lock`
- **Compute Budget:** **`0.00 CU`** (zero Colab launches, zero PRs/Issues opened, root checkout `wip/phase4b-v2` untouched)
- **Root status (`RIMA-05`):** `## wip/phase4b-v2...origin/wip/phase4b-v2` (`6bad51f`), clean and unchanged.
- **Worktrees (`RIMA-05`):** root + pre-existing `/home/baku/.t3/worktrees/tmt-v3/...` worktrees; none of the temporary RIMA worktrees remain; `/tmp/tmt3_swarm_wt` absent.
- **Disk (`RIMA-05`):** `/` `457G` total / `261G` used / **`173G` avail (`61%`)**; `/tmp` `5.8G` total / `1.5G` used / **`4.4G` avail (`25%`)**.
- **Final GPU (`RIMA-05`):** `NVIDIA GeForce MX150, 4027 MiB, 4096 MiB, 29°C`.
- **Cleanup performed in `RIMA-05`:** Removed all 4 temporary worktrees (`rima-main`, `rima-pr64`, `rima-pr61`, `rima-pr66`) and `/tmp/tmt3_swarm_wt/rima_04_parity.py`, and pruned worktree metadata. GPU VRAM returned to **`4027 MiB / 4096 MiB`** free, zero stray GPU processes.

> [!NOTE]
> **Enumeration caveat:** `docs/rima_mx150_verification_2026-12-29.md` summarized the `RIMA-05` output (`git branch -vv` / worktrees) rather than enumerating exact branch counts or the full list of pre-existing `/home/baku/.t3/worktrees/tmt-v3/...` entries. **No rows are invented here**; run `git branch -vv && git worktree list && git status -sb` on `rima` before any per-entry cleanup decision.

### 8.2 `RIMA-01`..`RIMA-09` Verification Status (Final Queue `9/9 DONE`)

| ID | Branch / SHA | Result | Key Metrics | Wall Time | Peak VRAM |
|---|---|---|---|---:|---:|
| **RIMA-01** | `origin/main` `3ff68a86` | **PASS** | 130 collected, 100% no failures; CUDA optimizer smoke loss `0.8149505257606506`, grad norm `0.8824366927146912` | `389.240 s` | `16.27 MiB` (smoke) |
| **RIMA-02** | `origin/main` `3ff68a86` | **PASS** | `ce_ngram_cache` CPU **`4.1027×`**, `eval_token_reuse --device cuda` **`1.0590×`**, `mixed_rank_dispatch` CPU loss `5.55809736` | `45.215 s` total | not instrumented |
| **RIMA-03** | PR `#64` `adc680c0` | **PASS** | **`18 passed, 0 failed, 0 skipped`** on real MX150 `sm_61` + Triton `3.3.1` | `20.465 s` (`17.45 s` pytest) | not instrumented |
| **RIMA-04** | `origin/main` `3ff68a86` | **PASS (eager `fp16-amp`)** | `verify_t4.py --cpu-smoke` `ok: true`; CUDA `fp16-amp` packed-vs-grouped diff **`0.0`** (fwd & grad, all 7 targets). `torch.compile` N/A on `sm_61` (`GPUTooOldForTriton`). | `7.466 s` (parity) | `17.08 MiB` |
| **RIMA-05** | `rima` local repo | **PASS** | Read-only inventory clean (`0` deletions); root on `wip/phase4b-v2` @ `6bad51f` | — | — |
| **RIMA-06** | PR `#61` `6b88d192` | **PASS** | 21 collected, 100% no failures; CUDA AdamW exception-restore **`0.0`** max diff (`fused=False` and `fused=True`) | `20.133 s` | `0.352 / 0.396 MiB` |
| **RIMA-07** | PR `#62` `d8b8e8b0` | **PASS** | **`86 passed in 412.81s (0:06:52)`**; CUDA router fwd/bwd loss `0.088837`, grad norm `0.067803` (`16.3 MiB` PyTorch peak allocated) | `418.765 s` | `46 MiB` sampled |
| **RIMA-08** | PR `#65` `e69af8a1` | **PASS** | **`26 passed in 431.29s (0:07:11)`**; frozen-slot smoke `frozen_all_bit_equal: true`, `frozen_max_abs_diff: 0.0`, `data_ptr_unchanged: true`, `unlocked_changed: true` (42 zeroed grad rows) | `434.135 s` | `10 MiB` sampled |
| **RIMA-09** | PR `#66` `d263f91d` / delta `0f55efc9` | **PASS** | Batch 1: 82 collected, 100% no failures (`718.528 s`); delta: **`22 passed in 5.91s`** (`7.957 s` wall, `10 MiB` sampled) | `718.528 s` + `7.957 s` | not instrumented |

- **All `9/9` `PENDING_RIMA.md` entries PASS; zero CUDA bugs discovered.**
- `RIMA-04` hardware limitation (not a bug): Inductor raised `torch._inductor.exc.GPUTooOldForTriton: Found NVIDIA GeForce MX150 ... CUDA Capability 6.1`; `torch.compile` parity remains a T4/Colab (`sm_75`) verification item.

### 8.3 Safe Post-Swarm Cleanup Recommendation — `rima`

| Path / Item | State per `RIMA-05` | Recommendation | Notes |
|---|---|---|---|
| `/home/baku/Projects/new-llm/tmt-v3` | `wip/phase4b-v2` @ `6bad51f`, clean, unchanged | **KEEP / DO_NOT_TOUCH** | Root checkout; unchanged during `0.00 CU` verification. |
| Pre-existing `/home/baku/.t3/worktrees/tmt-v3/...` entries | Present; exact entries not enumerated in `docs/rima_mx150_verification_2026-12-29.md` | **HOLD — re-inventory before any action** | Summarized only; no per-worktree rows invented. Re-run `git worktree list` / `git branch -vv` on `rima`. |
| Temporary `RIMA` worktrees (`rima-main`, `rima-pr64`, `rima-pr61`, `rima-pr66`) | Already removed and pruned in `RIMA` run | **NONE REMAIN (no action)** | Cleaned up by `RIMA-05`/verification run. |
| `/tmp/tmt3_swarm_wt` on `rima` | Absent | **NONE (no action)** | Confirmed absent by `RIMA-05`. |
| `/tmp/tmt3_swarm_wt/rima_04_parity.py` | Already removed | **NONE (no action)** | Scratch script removed after `RIMA-04`. |

## 9. Hugging Face Repos & Top-Level Prefixes (Read-Only, `bakali1`)

Listed read-only from `archlinux` (`huggingface_hub.HfApi`) and storage sizes from `Mac M4` (`hf` CLI). **Zero writes, zero deletes, zero tokens printed.**

| Repo ID | Type | Visibility | Approx. Storage | File Count | Top-Level Prefixes |
|---|---|---|---:|---:|---|
| `bakali1/tmt-checkpoints` | model | private | 30.4 GB | 370 | `(root)`: 366, `lrladder`: 4 |
| `bakali1/tmt3-check-points` | model | private | 19.0 GB | 101 | `blobs`: 49, `manifests`: 49, `(root)`: 1, `phase3-smoke-bw`: 1, `refs`: 1 |
| `bakali1/p4b-verify-scratch` | model | private | 1.7 GB | 154 | `phase5_sprint_dec27`: 28, `adr0006_gap_to_joint`: 20, `phase5_o1_reserve_het`: 20, `p4b-v2-s0-runs`: 15, `p4b-s0-runs`: 12, `phase35_l6fix_results_r3b`: 11, `(root)`: 10, `phase35_overnight_dec26`: 9, `phase35_w2a_unconfounded_s1`: 9, `phase35_wave2_locked_slots`: 9, `phase35_wave2b_synthfix`: 8, `phase35_l6fix_stage`: 2, `phase35_l6fix_results_r3`: 1 |
| `bakali1/tmt3-phase3-staging` | dataset | private | 630.1 MB | 14 | `phase4a`: 8, `corpus`: 4, `(root)`: 2 |

> [!NOTE]
> `bakali1/p4b-verify-scratch` holds the historical Phase 3.5 / Phase 4b / Phase 5 (`phase5_sprint_dec27`, `phase5_o1_reserve_het`, `adr0006_gap_to_joint`) JSON evidence referenced by `RESULTS.md` and S1/S5 analyses. Treat all prefixes as **read-only archival evidence** until a human explicitly approves retention/pruning.

## 10. Suggested Human-Approved Cleanup Sequence (Not Executed)

1. **Pull `Mac M4` `main` forward** (`f205eab3` → `90d1e1b9`) when no active job uses that checkout.
2. **`rima` (`RIMA-05`) is complete** — read-only inventory finished cleanly (`0` deletions; all `9/9` `RIMA` entries PASS, zero CUDA bugs). Root `/home/baku/Projects/new-llm/tmt-v3` on `wip/phase4b-v2` @ `6bad51f` stays **KEEP / DO_NOT_TOUCH**; temporary RIMA worktrees are already cleaned/pruned and `/tmp/tmt3_swarm_wt` is absent on `rima`. Before any per-entry cleanup of pre-existing `/home/baku/.t3/worktrees/tmt-v3/...`, re-run `git branch -vv && git worktree list && git status -sb` on `rima` (exact list was summarized, not enumerated). Do not touch shared remote branches until archive tags are pushed and a human approves.
3. **Create archive tags** (`archive/2026-12-29/<branch>`) for any unmerged branch tip worth preserving, and push tags to `origin` before deleting any ref.
4. **Prune merged-only worktrees first** (clean, `ARCHIVE_TAG_THEN_PRUNE_AFTER_HUMAN_OK`), starting with `Mac M4` (2), `agroaudit` (6), then `archlinux` (never touch `DO_NOT_TOUCH` entries).
5. **Reconcile dirty `agroaudit` worktrees** (especially the 3 paper-scout worktrees and `wip/swarm-hub-dec28`) before any cleanup.
6. **Check `archlinux` untracked `results/`** (`results/path3_bakeoff/`, `results/phase35/`) and `docs/notes/mini-agi-slow-core-learning.md` — back up or leave untouched.
