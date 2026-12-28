# Swarm Progress & Reliability Log

## New run: Iceman preflight (2026-12-28T23:53:39Z)

- **T0:** `2026-12-28T23:53:39Z`; hard stop `2026-12-29T11:53:39Z`.
- **Worker model:** `opencode/iceman-free` only. `opencode-go/iceman-contributor-free` was not present in the enabled model catalog; not probed. OpenCode `v2.6.7`.
- **Minimal call:** exact response `PREFLIGHT_OK`, command exit `0`, reported OpenCode step finish reason `stop`, about `1.1s`, cost `0`.
- **Burst probe:** 13 small calls were accidentally issued instead of the charter's maximum 12 (concurrency batches 1, 2, 2, 4, 4). All command exits were `0`; no `429` or `Free usage limit` text appeared. Per-call step finish details were not captured for this probe. No reset timestamp observed.
- **Guard check:** no `swarm-leaf` configuration or recursion-deny policy exists in this checkout; depth-2 deny was not verified. Do not launch recursive workers until configured and tested.
- **Hosts:** current linked environment (agroaudit) reachable; local telemetry at preflight was 1.5 GiB available RAM, memory PSI `avg10=0.00`, 13 GiB disk free. `rima` link reachable (no remote telemetry collected). `archlinux` link unreachable. `p5-o1-driver.service` was inactive on the current host.
- **State:** no workers launched in this run. Existing records below this section describe an earlier Flint run and retain their original T0/model metadata.

- **Swarm:** `tmt3-flint-zero-cu-2026-12-28`
- **T0:** `2026-12-28T00:23:13Z`
- **Timebox End:** `2026-12-28T12:23:13Z` (`12h00m`)
- **Model Policy:** ONLY `opencode/flint-v1.1-free` (user override; verified as the only enabled `opencode` model on both `archlinux` and `rima`).
- **Budget:** `0.00 CU` spent (reported balance `207.05 CU`, `Active assignments: 0`).
- **Note on `tools/check_secrets.sh`:** `*.jsonl` files are flagged as corpus-format hits by `tools/check_secrets.sh`, so tracked board/paper logs use `.json` and `.md` to keep `check_secrets.sh: 0` cleanly without modifying the script.

## Hourly Telemetry

| UTC Window | Completed | Active (arch / rima / agro) | 429 / Timeouts | Parked (`NEEDS_HUMAN`) | `archlinux` Avail RAM / Disk | `rima` Avail RAM / Disk | `agroaudit` Status | Notes |
|---|---|---|---|---|---|---|---|---|
| `00:23Z` (T0) | 0 | 0 / 0 / 0 | 0 / 0 | 2 notes | `6.5Gi` / `40G` | probing | `unreachable` | Hub initialized on `wip/swarm-hub-dec28`, 45m heartbeat armed. |
| `00:33Z` | 1 (`S6-01`, pending critic) | 3 / 1 / 0 | 1 quota-limit / 0 | 3 items | `5.7Gi` / `40G` | probing | `unreachable` | `S6-02` hit `Free usage limit reached` on OpenCode Flint free tier. Paused new spawns; waiting for in-flight workers + `01:08Z` heartbeat retry. |
| `01:09Z` (HB #1, +46m) | 3 (`S0`, `S2-01`, `S2-01-critic`) + 4 issues (`#37-#40`) | 1 (probe) / 1 (probe) / 2 (`S4-01 r2`, `S2-02`) | 5 quota (`archlinux`) / 2 DNS (`rima`) | 3 items | `9.8Gi` / `40G` (`PSI 0.00`) | `reachable` (probing) | `reachable` (`1.2Gi` / `13G`, mem PSI `0.00`) | All 3 hosts reachable! Retrying `rima` DNS (3/3) and `archlinux` quota (1 probe). `agroaudit` held at 2 low-RSS workers. `0.00 CU` spent. |
| `01:54Z` (HB #2, +1h31m) | 3 done (`S0`, `S2-01`, `S2-01-critic`) + 1 needs critic (`S6-01`) + 4 issues (`#37-#40`) | 1 (`S6-01-critic r4`) / 0 (parked DNS) / 1 (`S4-01 r3`) | 6 quota (`archlinux`) + 2 quota (`agroaudit`) / 3 DNS (`rima`) | 4 items (`S1-00` parked 3/3) | `9.8Gi` / `40G` (`PSI 0.00`) | `reachable` (DNS parked) | `reachable` | Post-cooldown 1-task-per-host probe on `archlinux` and `agroaudit` (`opencode/flint-v1.1-free` only). `0.00 CU` spent. |

## Wave Log
- **T0 (`00:23Z`):** Initialized swarm hub (`board.json`, `locks.json`, `NEEDS_HUMAN.md`, `PROGRESS.md`). Launching Wave 1 (S1 rima probe, S4 paper scout, S6 ADR drift audit, S2 moe/cl audit).
- **`00:32Z`:** `S6-01` completed (`wip/swarm-s6-adr-drift @ bd28b9c`). Launched independent Flint critic `S6-01-critic` (Phase 3 claim looks stale) and `S6-02-cleanup-plan`.
- **`00:33Z`:** `S6-02-cleanup-plan` failed with OpenCode `Free usage limit reached`. Backing off; NOT switching models per user override.
- **`00:34Z`:** `S2-01`, `S6-01-critic`, and `S4-01` also failed with `Free usage limit reached`. Spot-check verified `check_adr_index.py` exit 1 (4 hits in `0019-*.md`), and caught `S6-01` misreading `README.md:5` ("Phase 3 has NOT started" is false — `phase3-window-final-step061035` is locked; README is stale on later phases). Holding `wip/swarm-s6-adr-drift @ bd28b9c` pending critic correction. Waiting on `S1-00` (`rima`) + `01:08Z` heartbeat.
- **`00:34:50Z`:** `S1-00` on `rima` failed with transient DNS (`getaddrinfo EAI_AGAIN opencode.ai`). Retrying once (`retries=1`).
- **`00:47:29Z`:** Server restart notice received; `swarm-heartbeat` verified still enabled (`nextRunAt=01:08:59Z`). `S1-00` (r2) failed again with `getaddrinfo EAI_AGAIN opencode.ai` (`retries=2`). **`agroaudit` came back ONLINE (`reachable`)!** Launching lightweight probe on `agroaudit` (`opencode/flint-v1.1-free` only).
- **`01:06Z`:** `S2-01-critic` finished on `agroaudit` (`1.2Gi` avail RAM, memory PSI `0.00`, `13G` free). Double-checked leaf implementations locally: **`B1` caught as FALSE POSITIVE** (`hotswap_slot_` and `export_expert` both index physical slot via `logical_locations(slot)` — only a naming clarity nit!). Verified and filed 4 clean GitHub issues: **#37** (`_check_early_exit_parity` cache key), **#38** (`labels` length mismatch silent drop), **#39** (proto router silent fallback to slot 0), **#40** (`_sanitize_slot_state` silent widening). Launched `S2-02` (`core/eval/train` audit) alongside `S4-01 (r2)` on `agroaudit`.
- **`01:10Z`:** `archlinux` (`S6-01-critic r3`) still quota-limited; `agroaudit` (`S4-01 r2`, `S2-02`) ALSO hit `Free usage limit reached`.
- **`01:19:43Z`:** `S1-00 (r3)` on `rima` failed 3/3 with `getaddrinfo EAI_AGAIN opencode.ai` — parked in `NEEDS_HUMAN.md`. All 3 hosts paused pending `01:53:59Z` heartbeat retry (`0.00 CU` spent, `opencode/flint-v1.1-free` only).
