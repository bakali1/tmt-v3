# Swarm `NEEDS_HUMAN.md`

Tasks parked after 20m stall, 3× identical loop, 3× deterministic gate failure, or hard safety boundary.
*(Note: `rima` offline items belong in `swarm/PENDING_RIMA.md`, NOT here.)*

| UTC | Task ID | Domain | Host | Reason | Exact Command / Repro | Error Tail |
|---|---|---|---|---|---|---|

## Graceful Shutdown — Human Decisions Pending (`2026-12-30T09:23Z`)

No tasks stalled, looped `3×`, or failed a deterministic gate `3×` during the swarm (`0` entries above). The items below are awaiting human review or next-week continuation after `STOP SWARM`:

1. **Draft PR `#80` final re-verification (`V1-PR80-R2`):** `origin/wip/fix-72-core-training-guards` @ `9eef5a42` (`Closes #72`) closed all `V1-PR80` findings (`S1-FIX-72-R2` passed `31 passed, 1 CUDA-skip`, Nemotron `PASS`), but quota ended before independent `astra` re-certification.
2. **Full 15-PR semantic merge audit (`V1-ALL-PR-MERGE`):** All `15` open PRs (`#61–#67, #74, #79, #80`, external `#75–#78`, pre-existing `#17`) merge `CLEAN` individually vs `origin/main` (`3ff68a86`). Three pairwise conflicts exist:
   - `#61 × #66` in `tools/run_phase4b_moe.py:1289-1305` (adjacent-line `try/finally` vs `source_counts` increment)
   - `#62 × #76` in `src/tmt3/moe/router.py`
   - `#62 × #77` in `src/tmt3/moe/experts.py`
3. **Optional final PDF refresh (`S5-04d`):** Current grounded preprint PDF (`origin/wip/swarm-s5-visuals-paper` @ `f5d9011`, `10 pp.`, `175/175 PASS`) predates `S3-07..11`, `S4-13/14`, `S6-05`, and `#63/#67/#79/#80`.
4. **`agroaudit` disk headroom:** `/dev/sda1` is at `6.2G` free (`83%` used, down from `7.0G`). Inspect `/home/baku/.t3` (`1.3G`), `/home/baku/.cache` (`513M`), `/tmp/flutter_web_test` (`157M`), `/tmp/opencode` (`67M`), and old `/tmp/phase5_*` / `/tmp/p5_*` (`~25M`) — zero deletions performed by swarm.
5. **`Mac M4` `caffeinate` process:** Swarm-launched PID `37870` (`caffeinate -dimsu`) is still running (alongside pre-existing PID `4980` `caffeinate -i -m -s`). To stop only the swarm-launched one on `Mac M4`, run: `kill 37870`.
6. **Preserved dirty/untracked worktrees (zero discarded, zero deleted):**
   - `archlinux` root (`/home/baku/programing/opensource/new-llm/tmt3`, `main @ 3ff68a8`): `?? docs/notes/mini-agi-slow-core-learning.md`, `?? docs/slow-core-expert-plan.md`, `?? results/path3_bakeoff/`, `?? results/phase35/`
   - `/tmp/tmt3_swarm_wt/s5-vl-qa` (detached `751ca78`): `?? docs/figures/vl_qa_report_2026-12-29.md` (`5,111 B`, superseded by committed `10,015 B` version on `f5d9011`)
   - `/tmp/tmt3_swarm_wt/hub` (`wip/swarm-hub-dec29`): untracked runtime lockfile `?? swarm/.locks.flock` (excluded from git commit)
   - `~/.t3/worktrees/tmt3/t3-5792b25f-1e053fd45d4d3d2c` (`wip/swarm-hub-dec28 @ 05357da`): `M swarm/PROGRESS.md`, `M swarm/board.json`
   - `~/.t3/worktrees/tmt3/t3-808dab2f-9993bfb66e419e5e` (`wip/t1-ngram-cache @ 2042cb2`): `M src/tmt3/cl/t0_cache.py`, `M src/tmt3/eval/ce_ruler.py`, `M tests/test_t1_ngram_cache.py`
   - `~/.t3/worktrees/tmt3/t3-1ec8556e-a66b41e016a26217` (`t3/s4-02c-cross-critique-top-5-pre-reg @ 90d1e1b`) & `t3-a1706a6a-1acd68a5e4a4da9a` (`t3/s4-02a-idea-portfolio-draft-archlinux @ 90d1e1b`): `?? docs/research/`
   - Other `~/.t3/worktrees/tmt3/*` directories only show shared symlinked `?? .venv` and `?? data`
   - `agroaudit`: `/tmp/tmt3_swarm_wt/s4-03c-push` (detached `b2b0754`, clean)
