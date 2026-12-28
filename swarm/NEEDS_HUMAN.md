# Needs Human / Parked Items

Items stalled >20m, failed 3x, blocked by missing capabilities, or hitting a hard safety boundary.

## Initial Notes (T0 = 2026-12-28T00:23:13Z)
- **Host `agroaudit` (`9c10c78c-037e-44b4-b754-9d4facdf97ee`) unreachable at T0.** Will re-check `t3_environment_links` on every 45m heartbeat. Meanwhile, lightweight API/audit/hygiene tasks run on `archlinux` and compute/test/plot tasks run on `rima`.
- **Model override (`opencode/flint-v1.1-free` only):** Per explicit user instruction (`so use only flint and that it nothing else`), Nemotron 3.5 Super VL and fallback models (`hy4-flash-free`, `muse-ember-1.1-free`) are NOT used. Independent fresh Flint 1.1 Free sessions perform critic/review passes; PNG/PDF QA in S5 will rely on programmatic geometry/overlap/clipping/text checks unless Flint supports vision input.


## Outages / Rate Limits
- **`2026-12-28T00:33:16Z` — OpenCode Free Usage Limit hit on `S6-02-cleanup-plan`:**
  - Exact error: `Free usage limit reached. Connect a provider or subscribe to OpenCode Go to keep going, or switch models.`
  - Action: Per strict user constraint (`use only flint and that it nothing else`), NOT switching models or spawning replacements during limit. Holding concurrency, letting in-flight workers conclude, and retrying `opencode/flint-v1.1-free` on the next `45m` heartbeat (`01:08:59Z`).
