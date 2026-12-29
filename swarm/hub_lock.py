#!/usr/bin/env python3
"""Cross-platform swarm lock, budget, and board helper using fcntl.flock."""
from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import sys
import tempfile
from pathlib import Path

SWARM_DIR = Path(__file__).resolve().parent
FLOCK_PATH = SWARM_DIR / ".locks.flock"
LOCKS_PATH = SWARM_DIR / "locks.json"
BOARD_JSON_PATH = SWARM_DIR / "board.json"
BOARD_NDJSON_PATH = SWARM_DIR / "board.ndjson"


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2, sort_keys=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_json(path: Path, default: dict) -> dict:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _with_lock(fn):
    SWARM_DIR.mkdir(parents=True, exist_ok=True)
    with FLOCK_PATH.open("a+", encoding="utf-8") as lock_fh:
        fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
        try:
            return fn()
        finally:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)


def _default_locks() -> dict:
    return {
        "schema_version": 2,
        "updated_utc": _utc_now(),
        "global_limits": {
            "max_depth2_total": 15,
            "max_helium_low": 6,
            "max_luna_mac_m4": 3,
            "max_luna_global": 5,
            "max_astra_archlinux": 3,
            "max_draft_prs": 10,
            "max_new_issues": 20,
        },
        "hosts": {
            "mac_m4": {"offline": False, "max_total": 8, "max_heavy": 3, "max_python_rss_gb": 16},
            "archlinux": {"offline": False, "max_total": 4, "max_heavy": 1},
            "agroaudit": {"offline": False, "max_total": 3, "max_heavy": 0, "throttle_avail_gi": 1.0, "throttle_psi": 0.5, "throttled_max_total": 2},
            "rima": {"offline": True, "max_total": 4, "max_heavy": 2, "max_cuda": 1},
        },
        "cuda_locks": {"rima_mx150": "/tmp/rima_mx150.lock"},
        "active_workers": {},
        "file_locks": {},
        "budgets": {
            "draft_prs_reserved": [],
            "issues_reserved": [],
        },
    }


def _norm_files(raw: str | None) -> list[str]:
    if not raw:
        return []
    out = []
    for item in raw.split(","):
        cleaned = item.strip().lstrip("./")
        if cleaned:
            out.append(cleaned)
    return sorted(set(out))


def cmd_acquire(args: argparse.Namespace) -> int:
    def _op() -> int:
        locks = _load_json(LOCKS_PATH, _default_locks())
        host_cfg = locks["hosts"].get(args.host)
        if host_cfg is None:
            print(f"ERROR: unknown host {args.host}", file=sys.stderr)
            return 2
        if host_cfg.get("offline"):
            print(f"DENIED: host {args.host} is offline", file=sys.stderr)
            return 3

        workers = locks["active_workers"]
        if args.worker in workers:
            print(f"ERROR: worker {args.worker} already holds a slot", file=sys.stderr)
            return 4

        model_low = args.model.lower()
        is_luna = "gpt-6-luna" in model_low
        is_astra = "gpt-6.3-astra" in model_low
        banned_substrings = (
            "claude-opus",
            "unorouter/",
            "iceman-free",
            "gpt-6.2-sol",
            "gpt-6.1-terra",
        )
        if any(b in model_low for b in banned_substrings) or model_low in {"codex", "claudeagent", "cursor", "fx", "kiro", "muse", "pi", "subq"}:
            print(f"DENIED: banned model {args.model}", file=sys.stderr)
            return 5

        gl = locks["global_limits"]
        if is_astra:
            if args.host != "archlinux":
                print("DENIED: gpt-6.3-astra is allowed on archlinux only", file=sys.stderr)
                return 5
            cur_astra = sum(1 for w in workers.values() if w.get("astra") or "gpt-6.3-astra" in w.get("model", "").lower())
            astra_cap = gl.get("max_astra_archlinux", 3)
            if cur_astra >= astra_cap:
                print(f"DENIED: archlinux astra cap reached ({cur_astra}/{astra_cap})", file=sys.stderr)
                return 3

        if is_luna:
            if args.host == "mac_m4":
                cur_luna_mac = sum(1 for w in workers.values() if w["host"] == "mac_m4" and (w.get("luna") or "gpt-6-luna" in w.get("model", "").lower()))
                luna_mac_cap = gl.get("max_luna_mac_m4", 3)
                if cur_luna_mac >= luna_mac_cap:
                    print(f"DENIED: mac_m4 luna cap reached ({cur_luna_mac}/{luna_mac_cap})", file=sys.stderr)
                    return 3
            cur_luna_global = sum(1 for w in workers.values() if w.get("luna") or "gpt-6-luna" in w.get("model", "").lower())
            luna_global_cap = gl.get("max_luna_global", 5)
            if cur_luna_global >= luna_global_cap:
                print(f"DENIED: global luna cap reached ({cur_luna_global}/{luna_global_cap})", file=sys.stderr)
                return 3

        if len(workers) >= gl["max_depth2_total"]:
            print(f"DENIED: global Depth-2 limit reached ({len(workers)}/{gl['max_depth2_total']})", file=sys.stderr)
            return 3

        host_workers = [w for w in workers.values() if w["host"] == args.host]
        max_host = host_cfg["max_total"]
        if args.host == "agroaudit":
            if (args.avail_gi is not None and args.avail_gi < host_cfg.get("throttle_avail_gi", 1.0)) or (
                args.psi is not None and args.psi > host_cfg.get("throttle_psi", 0.5)
            ):
                max_host = host_cfg.get("throttled_max_total", 2)
        if len(host_workers) >= max_host:
            print(f"DENIED: host {args.host} limit reached ({len(host_workers)}/{max_host})", file=sys.stderr)
            return 3

        if args.heavy:
            host_heavy = sum(1 for w in host_workers if w.get("heavy"))
            if host_heavy >= host_cfg["max_heavy"]:
                print(f"DENIED: host {args.host} heavy limit reached ({host_heavy}/{host_cfg['max_heavy']})", file=sys.stderr)
                return 3

        if args.helium_low:
            if args.host == "mac_m4":
                print("DENIED: antigravity/helium is disabled on mac_m4", file=sys.stderr)
                return 5
            cur_hl = sum(1 for w in workers.values() if w.get("helium_low"))
            if cur_hl >= gl["max_helium_low"]:
                print(f"DENIED: global helium_low cap reached ({cur_hl}/{gl['max_helium_low']})", file=sys.stderr)
                return 3

        files = _norm_files(args.files)
        conflicts = [f for f in files if f in locks["file_locks"]]
        if conflicts:
            owners = {f: locks["file_locks"][f] for f in conflicts}
            print(f"DENIED: file lock conflict: {owners}", file=sys.stderr)
            return 3

        workers[args.worker] = {
            "host": args.host,
            "domain": args.domain,
            "model": args.model,
            "heavy": bool(args.heavy),
            "helium_low": bool(args.helium_low),
            "luna": is_luna,
            "astra": is_astra,
            "files": files,
            "acquired_utc": _utc_now(),
        }
        for f in files:
            locks["file_locks"][f] = args.worker
        locks["updated_utc"] = _utc_now()
        _atomic_write_json(LOCKS_PATH, locks)
        print(f"ACQUIRED {args.worker} on {args.host} ({args.domain}, {args.model})")
        return 0

    return _with_lock(_op)


def cmd_release(args: argparse.Namespace) -> int:
    def _op() -> int:
        locks = _load_json(LOCKS_PATH, _default_locks())
        entry = locks["active_workers"].pop(args.worker, None)
        removed_files = [f for f, owner in locks["file_locks"].items() if owner == args.worker]
        for f in removed_files:
            locks["file_locks"].pop(f, None)
        locks["updated_utc"] = _utc_now()
        _atomic_write_json(LOCKS_PATH, locks)
        if entry is None and not removed_files:
            print(f"NOOP: worker {args.worker} not found")
        else:
            print(f"RELEASED {args.worker} (files={removed_files})")
        return 0

    return _with_lock(_op)


def _append_ndjson(record: dict) -> None:
    BOARD_NDJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    with BOARD_NDJSON_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=False) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def cmd_board_append(args: argparse.Namespace) -> int:
    record = json.loads(args.json)
    if "ts" not in record:
        record["ts"] = _utc_now()

    def _op() -> int:
        board = _load_json(BOARD_JSON_PATH, {"schema_version": 2, "updated_utc": _utc_now(), "tasks": []})
        tid = record.get("id")
        if tid:
            for i, t in enumerate(board["tasks"]):
                if t.get("id") == tid:
                    merged = dict(t)
                    merged.update(record)
                    board["tasks"][i] = merged
                    break
            else:
                board["tasks"].append(record)
        board["updated_utc"] = _utc_now()
        _atomic_write_json(BOARD_JSON_PATH, board)
        _append_ndjson(record)
        print(f"BOARD_UPDATED id={tid}")
        return 0

    return _with_lock(_op)


def cmd_board_update(args: argparse.Namespace) -> int:
    rec = {"id": args.id, "status": args.status, "ts": _utc_now()}
    if args.owner is not None:
        rec["owner"] = args.owner
    if args.note is not None:
        rec["note"] = args.note
    if args.pr is not None:
        rec["pr"] = args.pr
    if args.issue is not None:
        rec["issue"] = args.issue

    def _op() -> int:
        board = _load_json(BOARD_JSON_PATH, {"schema_version": 2, "updated_utc": _utc_now(), "tasks": []})
        found = False
        for i, t in enumerate(board["tasks"]):
            if t.get("id") == args.id:
                merged = dict(t)
                merged.update(rec)
                board["tasks"][i] = merged
                found = True
                break
        if not found:
            board["tasks"].append(rec)
        board["updated_utc"] = _utc_now()
        _atomic_write_json(BOARD_JSON_PATH, board)
        _append_ndjson(rec)
        print(f"BOARD_UPDATED id={args.id} status={args.status}")
        return 0

    return _with_lock(_op)


def cmd_reserve(kind: str, args: argparse.Namespace) -> int:
    def _op() -> int:
        locks = _load_json(LOCKS_PATH, _default_locks())
        key = "draft_prs_reserved" if kind == "pr" else "issues_reserved"
        cap_key = "max_draft_prs" if kind == "pr" else "max_new_issues"
        items = locks.setdefault("budgets", {}).setdefault(key, [])
        cap = locks["global_limits"][cap_key]
        if len(items) >= cap:
            print(f"DENIED: {kind} budget reached ({len(items)}/{cap})", file=sys.stderr)
            return 3
        items.append({"worker": args.worker, "title": args.title, "ts": _utc_now()})
        locks["updated_utc"] = _utc_now()
        _atomic_write_json(LOCKS_PATH, locks)
        print(f"RESERVED_{kind.upper()} {len(items)}/{cap}: {args.title}")
        return 0

    return _with_lock(_op)


def cmd_set_host(args: argparse.Namespace) -> int:
    def _op() -> int:
        locks = _load_json(LOCKS_PATH, _default_locks())
        if args.host not in locks["hosts"]:
            print(f"ERROR: unknown host {args.host}", file=sys.stderr)
            return 2
        locks["hosts"][args.host]["offline"] = args.offline.lower() == "true"
        locks["updated_utc"] = _utc_now()
        _atomic_write_json(LOCKS_PATH, locks)
        print(f"HOST {args.host} offline={locks['hosts'][args.host]['offline']}")
        return 0

    return _with_lock(_op)


def cmd_status(_args: argparse.Namespace) -> int:
    def _op() -> int:
        locks = _load_json(LOCKS_PATH, _default_locks())
        workers = locks["active_workers"]
        by_host = {h: 0 for h in locks["hosts"]}
        heavy_by_host = {h: 0 for h in locks["hosts"]}
        hl = 0
        luna_mac = 0
        luna_global = 0
        astra = 0
        for w in workers.values():
            by_host[w["host"]] = by_host.get(w["host"], 0) + 1
            if w.get("heavy"):
                heavy_by_host[w["host"]] = heavy_by_host.get(w["host"], 0) + 1
            if w.get("helium_low"):
                hl += 1
            if w.get("luna") or "gpt-6-luna" in w.get("model", "").lower():
                luna_global += 1
                if w["host"] == "mac_m4":
                    luna_mac += 1
            if w.get("astra") or "gpt-6.3-astra" in w.get("model", "").lower():
                astra += 1
        summary = {
            "updated_utc": locks["updated_utc"],
            "total_active": len(workers),
            "total_cap": locks["global_limits"]["max_depth2_total"],
            "helium_low": f"{hl}/{locks['global_limits']['max_helium_low']}",
            "luna_mac_m4": f"{luna_mac}/{locks['global_limits'].get('max_luna_mac_m4', 3)}",
            "luna_global": f"{luna_global}/{locks['global_limits'].get('max_luna_global', 5)}",
            "astra_archlinux": f"{astra}/{locks['global_limits'].get('max_astra_archlinux', 3)}",
            "draft_prs_reserved": f"{len(locks.get('budgets', {}).get('draft_prs_reserved', []))}/{locks['global_limits']['max_draft_prs']}",
            "issues_reserved": f"{len(locks.get('budgets', {}).get('issues_reserved', []))}/{locks['global_limits']['max_new_issues']}",
            "hosts": {
                h: {
                    "offline": cfg.get("offline", False),
                    "active": by_host.get(h, 0),
                    "max_total": cfg["max_total"],
                    "heavy": heavy_by_host.get(h, 0),
                    "max_heavy": cfg["max_heavy"],
                }
                for h, cfg in locks["hosts"].items()
            },
            "file_locks": locks["file_locks"],
            "active_workers": workers,
        }
        print(json.dumps(summary, indent=2))
        return 0

    return _with_lock(_op)


def main() -> int:
    p = argparse.ArgumentParser(description="tmt-v3 swarm lock/board helper")
    sub = p.add_subparsers(dest="cmd", required=True)

    acq = sub.add_parser("acquire")
    acq.add_argument("--host", required=True)
    acq.add_argument("--worker", required=True)
    acq.add_argument("--domain", required=True)
    acq.add_argument("--model", required=True)
    acq.add_argument("--heavy", action="store_true")
    acq.add_argument("--helium-low", action="store_true")
    acq.add_argument("--files", default="")
    acq.add_argument("--avail-gi", type=float, default=None)
    acq.add_argument("--psi", type=float, default=None)
    acq.set_defaults(func=cmd_acquire)

    rel = sub.add_parser("release")
    rel.add_argument("--worker", required=True)
    rel.set_defaults(func=cmd_release)

    ba = sub.add_parser("board-append")
    ba.add_argument("--json", required=True)
    ba.set_defaults(func=cmd_board_append)

    bu = sub.add_parser("board-update")
    bu.add_argument("--id", required=True)
    bu.add_argument("--status", required=True)
    bu.add_argument("--owner", default=None)
    bu.add_argument("--note", default=None)
    bu.add_argument("--pr", default=None)
    bu.add_argument("--issue", default=None)
    bu.set_defaults(func=cmd_board_update)

    rp = sub.add_parser("reserve-pr")
    rp.add_argument("--worker", required=True)
    rp.add_argument("--title", required=True)
    rp.set_defaults(func=lambda a: cmd_reserve("pr", a))

    ri = sub.add_parser("reserve-issue")
    ri.add_argument("--worker", required=True)
    ri.add_argument("--title", required=True)
    ri.set_defaults(func=lambda a: cmd_reserve("issue", a))

    sh = sub.add_parser("set-host")
    sh.add_argument("--host", required=True)
    sh.add_argument("--offline", required=True, choices=["true", "false"])
    sh.set_defaults(func=cmd_set_host)

    st = sub.add_parser("status")
    st.set_defaults(func=cmd_status)

    args = p.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
