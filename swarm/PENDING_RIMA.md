# Deferred `rima` MX150 (`sm_61`) Verification Queue

`rima` (`b4d8eed4-9b42-497f-94d5-d5512eb65650`) is **OFFLINE** as of Turn-0 (`2026-12-29T16:21Z`).
All tasks requiring MX150 CUDA/Triton verification or `rima` local-branch inspection are queued here so CPU work proceeds at full speed on `Mac M4`, `archlinux`, and `agroaudit` with `0.00 CU` spent.

When `rima` reconnects on a `45m` heartbeat: verify `nvidia-smi`/RAM/disk, then drain entries **sequentially (strictly 1 GPU job at a time via `flock /tmp/rima_mx150.lock`)**.

| ID | Domain | Status | Branch / SHA | Exact Command | Notes |
|---|---|---|---|---|---|
| RIMA-01 | S1 | pending | `origin/main` `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` | `flock /tmp/rima_mx150.lock .venv/bin/python -m pytest -q tests/test_mixed_rank_dispatch.py tests/test_t0_cache.py tests/test_ce_ruler.py` + MX150 CUDA smoke | Combined `#44–#47` CUDA/SDPA/mixed-rank parity & smoke on `sm_61` |
| RIMA-02 | S1 | pending | `origin/main` `90d1e1b94ebf6a07e5315f8ff8107ce0a02f00d2` | `flock /tmp/rima_mx150.lock .venv/bin/python tools/bench_eval_token_reuse.py` (CUDA path) + `tools/bench_mixed_rank_dispatch.py` | `#45` / `#46` MX150 re-check and timing sanity |
| RIMA-03 | S1 | pending | TBD (S1 `#36` Draft PR branch) | `flock /tmp/rima_mx150.lock .venv/bin/python -m pytest -q` (Triton FP32 `_forward_hooks` guard tests on `frontend.py`, `delta_block.py`, `pretrain.py` `RMSNorm`) | Issue `#36` GPU smoke once Draft PR opened with `[NEEDS rima MX150 SMOKE]` |
| RIMA-04 | S2 | pending | TBD | TBD (CUDA-only bug repros discovered by S2) | Append exact SHA and repro command when S2 finds CUDA-only issues |
| RIMA-05 | S6 | pending | `rima` local repo | `git branch -vv && git worktree list && git status -sb` (read-only) | Refresh `rima` section of `docs/cleanup_plan_2026-12-29.md` |
