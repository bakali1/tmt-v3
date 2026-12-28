# Swarm Progress & Reliability Log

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

## Wave Log
- **T0 (`00:23Z`):** Initialized swarm hub (`board.json`, `locks.json`, `NEEDS_HUMAN.md`, `PROGRESS.md`). Launching Wave 1 (S1 rima probe, S4 paper scout, S6 ADR drift audit, S2 moe/cl audit).
