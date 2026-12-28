#!/usr/bin/env python3
"""Detached Paid T4 supervisor for mission p5-o1-stage1-run on agroaudit.

Runs Step 0 (tools/verify_t4.py) followed by up to 4 sequential arms on ONE
Paid Colab T4 VM, with:
  - Dual-check mutex (re-verifies agroaudit Active assignments: 0 & cutoff)
  - Live 90s watchdog thread (balance <= 201.00, spend >= 4.00, time >= 21:35Z)
  - Per-arm safety gate (remaining cap < 1.10, cutoff >= 20:39:23Z, <45m left)
  - Unconditional colab stop + verification + 45s billing settlement check
  - Thin-host hygiene: only small JSONs/logs stored under /tmp/p5_o1_driver/
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

BASE_DIR = Path("/tmp/p5_o1_driver")
OUT_DIR = BASE_DIR / "out"
SCRIPTS_DIR = BASE_DIR / "scripts"
STATUS_PATH = BASE_DIR / "status.json"
DRIVER_LOG = BASE_DIR / "driver.log"

COLAB_BIN = "/home/baku/.local/bin/colab"
HF_TOKEN_PATH = Path("/home/baku/.cache/huggingface/token")
SESSION_NAME = "p5-o1-t4"
REPO_URL = "https://github.com/bakali1/tmt-v3.git"
BRANCH = "wip/p5-o1-reserve-het"
EXACT_SHA = "f2eb1d7cb52b4479d1afaa4e11aa841b4d3f1883"
HF_REPO = "bakali1/p4b-verify-scratch"
HF_PREFIX_ROOT = "phase5_o1_reserve_het"
ANCHOR_SHA256 = "3003b015c73cc62e341d6933c1570c504f31b6ffa05cf34b19a9f2675e09dd7f"

START_BALANCE_REF = 210.46
MISSION_CAP_CU = 4.20
WATCHDOG_CU = 4.00
ABORT_BALANCE_CU = 201.00
MIN_ARM_HEADROOM_CU = 1.10

NEW_GPU_CUTOFF = dt.datetime(2026, 12, 27, 20, 39, 23, tzinfo=dt.timezone.utc)
HARD_GPU_STOP = dt.datetime(2026, 12, 27, 21, 39, 23, tzinfo=dt.timezone.utc)
WATCHDOG_STOP = dt.datetime(2026, 12, 27, 21, 35, 0, tzinfo=dt.timezone.utc)

ARMS = [
    {"name": "CL_rsv_s2", "seed": 2, "task_order": "T1,T2,T3", "expert_ranks": None},
    {"name": "CL_rsv_rev_s0", "seed": 0, "task_order": "T3,T2,T1", "expert_ranks": None},
    {"name": "CL_rsv_s0", "seed": 0, "task_order": "T1,T2,T3", "expert_ranks": None},
    {"name": "CL_rsv_het_r32_s0", "seed": 0, "task_order": "T1,T2,T3", "expert_ranks": "32,16,16,16"},
]

STATE_LOCK = threading.Lock()
ABORT_EVENT = threading.Event()
ABORT_REASON: list[str] = []
ACTIVE_PROC: list[subprocess.Popen[str] | None] = [None]

ENV = dict(os.environ)
ENV["PATH"] = "/home/baku/.local/bin:/home/baku/.opencode/bin:/usr/local/bin:/usr/bin:/bin"
ENV["PYTHONUNBUFFERED"] = "1"


def utcnow() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def utciso() -> str:
    return utcnow().strftime("%Y-%m-%dT%H:%M:%SZ")


def log(msg: str) -> None:
    line = f"[{utciso()}] {msg}"
    print(line, flush=True)
    with DRIVER_LOG.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def write_status(status: dict[str, Any]) -> None:
    with STATE_LOCK:
        status["updated_utc"] = utciso()
        tmp = STATUS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp.replace(STATUS_PATH)


def run_cmd(cmd: list[str], *, timeout: float | None = None, log_path: Path | None = None) -> tuple[int, str]:
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=ENV,
        start_new_session=True,
        close_fds=True,
    )
    with STATE_LOCK:
        ACTIVE_PROC[0] = proc
    chunks: list[str] = []
    lf = log_path.open("a", encoding="utf-8") if log_path else None
    # A silent process can block readline before wait() ever runs.
    def expire() -> None:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    timer = threading.Timer(timeout, expire) if timeout is not None else None
    if timer:
        timer.start()
    try:
        assert proc.stdout is not None
        with proc.stdout:
            for line in proc.stdout:
                chunks.append(line)
                if lf:
                    lf.write(line)
                    lf.flush()
        rc = proc.wait()
    finally:
        if timer:
            timer.cancel()
            timer.join()
        if lf:
            lf.close()
        with STATE_LOCK:
            if ACTIVE_PROC[0] is proc:
                ACTIVE_PROC[0] = None
    return rc, "".join(chunks)


def get_colab_usage() -> tuple[float | None, int | None, str]:
    rc, out = run_cmd([COLAB_BIN, "usage"], timeout=45)
    if rc != 0:
        return None, None, out.strip()
    bal = None
    act = None
    m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out)
    if m_bal:
        bal = float(m_bal.group(1))
    m_act = re.search(r"Active assignments:\s*([0-9]+)", out)
    if m_act:
        act = int(m_act.group(1))
    return bal, act, out.strip()


def get_colab_sessions() -> tuple[bool, str]:
    rc, out = run_cmd([COLAB_BIN, "sessions"], timeout=45)
    no_active = rc == 0 and "No active sessions" in out
    return no_active, out.strip()


def trigger_abort(reason: str) -> None:
    with STATE_LOCK:
        if not ABORT_REASON:
            ABORT_REASON.append(reason)
    ABORT_EVENT.set()
    log(f"ABORT TRIGGERED: {reason}")
    with STATE_LOCK:
        proc = ACTIVE_PROC[0]
    if proc is not None and proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        time.sleep(3)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def watchdog_loop(start_balance: float, stop_flag: threading.Event) -> None:
    while not stop_flag.wait(90.0):
        now = utcnow()
        if now >= WATCHDOG_STOP:
            trigger_abort(f"watchdog_hard_stop_time ({now.isoformat()} >= {WATCHDOG_STOP.isoformat()})")
            return
        try:
            res = subprocess.run(
                [COLAB_BIN, "usage"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
                env=ENV,
                close_fds=True,
                check=False,
            )
            out = res.stdout or ""
        except Exception as exc:  # noqa: BLE001
            log(f"watchdog usage check warning: {exc}")
            continue
        m_bal = re.search(r"Current balance:\s*([0-9]+(?:\.[0-9]+)?)", out)
        if m_bal:
            bal = float(m_bal.group(1))
            spend = start_balance - bal
            log(f"watchdog: balance={bal:.2f} CU spend={spend:.2f} CU")
            if bal <= ABORT_BALANCE_CU:
                trigger_abort(f"balance {bal:.2f} <= abort floor {ABORT_BALANCE_CU:.2f}")
                return
            if spend >= WATCHDOG_CU:
                trigger_abort(f"spend {spend:.2f} >= watchdog cap {WATCHDOG_CU:.2f}")
                return


def make_remote_setup_script() -> Path:
    code = f'''import json, os, shutil, stat, subprocess, sys, tarfile
from pathlib import Path

def sh(cmd, cwd=None):
    print(f"[setup] $ {{cmd}}", flush=True)
    r = subprocess.run(cmd, shell=True, cwd=cwd, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"cmd failed rc={{r.returncode}}: {{cmd}}")

sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader")

# Stage HF token permissions without ever reading or printing its contents
tok_stage = Path("/tmp/.hf_token_stage")
tok_root = Path("/root/.cache/huggingface/token")
tok_home = Path(os.path.expanduser("~/.cache/huggingface/token"))
tok_root.parent.mkdir(parents=True, exist_ok=True)
tok_home.parent.mkdir(parents=True, exist_ok=True)
if tok_stage.exists():
    shutil.copy2(tok_stage, tok_root)
    os.chmod(tok_root, 0o600)
    if tok_home != tok_root:
        shutil.copy2(tok_stage, tok_home)
        os.chmod(tok_home, 0o600)
    tok_stage.unlink(missing_ok=True)
tok_check = tok_home if tok_home.exists() else tok_root
st = tok_check.stat()
print(f"[setup] hf token staged: path={{tok_check}} size={{st.st_size}} mode={{oct(stat.S_IMODE(st.st_mode))}}", flush=True)
assert st.st_size > 100 and stat.S_IMODE(st.st_mode) == 0o600, "token stat check failed"

# Ensure huggingface_hub available
try:
    import huggingface_hub
    print(f"[setup] huggingface_hub={{huggingface_hub.__version__}}", flush=True)
except ImportError:
    sh("pip install -q huggingface_hub")

# Clone exact branch & SHA
repo_dir = Path("/content/tmt3")
if not repo_dir.exists():
    sh("git clone --branch {BRANCH} --single-branch {REPO_URL} /content/tmt3")
sh("git checkout {EXACT_SHA}", cwd="/content/tmt3")
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/content/tmt3", text=True).strip()
print(f"[setup] repo HEAD={{sha}}", flush=True)
assert sha == "{EXACT_SHA}", f"HEAD mismatch: {{sha}}"

# Download & extract 3 cached tarballs
from huggingface_hub import hf_hub_download
inp_root = Path("/content/inputs_dl")
inp_root.mkdir(parents=True, exist_ok=True)
tar_map = {{
    "phase35_data.tar.gz": Path("/content/data/p35"),
    "phase4a.tar.gz": Path("/content/data/phase4a"),
    "probes_128k.tar.gz": Path("/content/data/probes"),
}}
for fname, dest in tar_map.items():
    lp = hf_hub_download(
        repo_id="{HF_REPO}",
        filename=f"phase35_wave2b_synthfix/inputs/{{fname}}",
        repo_type="model",
        local_dir=str(inp_root),
    )
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(lp, "r:gz") as tf:
        tf.extractall(dest)
    print(f"[setup] extracted {{fname}} -> {{dest}}", flush=True)

def find_dir_with(root: Path, marker: str) -> str:
    hits = sorted(p.parent for p in root.rglob(marker) if p.is_file())
    if not hits:
        listing = [str(p.relative_to(root)) for p in list(root.rglob("*"))[:30]]
        raise FileNotFoundError(f"marker {{marker}} not found under {{root}}; sample={{listing}}")
    return str(hits[0])

def find_probes_dirs(root: Path) -> tuple[str, str]:
    ev = sorted(p for p in root.rglob("eval") if p.is_dir())
    shd = sorted(p for p in root.rglob("eval_shift") if p.is_dir())
    if not ev or not shd:
        listing = [str(p.relative_to(root)) for p in list(root.rglob("*"))[:30]]
        raise FileNotFoundError(f"eval/eval_shift not found under {{root}}; sample={{listing}}")
    return str(ev[0]), str(shd[0])

p35_dir = find_dir_with(Path("/content/data/p35"), "coding.txt")
p4a_dir = find_dir_with(Path("/content/data/phase4a"), "t1.txt")
eval_dir, eval_shift_dir = find_probes_dirs(Path("/content/data/probes"))

# Download immutable anchor read-only
sys.path.insert(0, "/content/tmt3/src")
from tmt3 import checkpoint_hub as hub
from tmt3.cl import upload as cl_upload
os.environ["TMT_HUB_REMOTE"] = "hf"
remote = hub.open_remote("hf", repo_id="bakali1/tmt3-check-points")
base_info = cl_upload.resolve_base_checkpoint(
    remote=remote,
    dest_dir="/content/base",
    expected_sha256="{ANCHOR_SHA256}",
)
print(f"[setup] base anchor resolved: {{base_info}}", flush=True)
assert base_info["sha256"] == "{ANCHOR_SHA256}"

Path("/content/out").mkdir(parents=True, exist_ok=True)
paths = {{
    "repo_sha": sha,
    "p35_dir": p35_dir,
    "cl_data_dir": p4a_dir,
    "eval_dir": eval_dir,
    "eval_shift_dir": eval_shift_dir,
    "base_checkpoint": base_info["path"],
    "base_sha256": base_info["sha256"],
    "base_size_bytes": base_info["size_bytes"],
}}
Path("/content/out/paths.json").write_text(json.dumps(paths, indent=2, sort_keys=True) + "\\n")
print("[setup] SETUP_OK " + json.dumps(paths, sort_keys=True), flush=True)
'''
    p = SCRIPTS_DIR / "remote_setup.py"
    p.write_text(code, encoding="utf-8")
    return p


def make_remote_verify_script() -> Path:
    code = '''import json, os, subprocess, sys
from pathlib import Path

env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content/tmt3/src:/content/tmt3/tools"
out_json = Path("/content/out/verify_t4.json")
out_log = Path("/content/out/verify_t4.log")
cmd = [sys.executable, "/content/tmt3/tools/verify_t4.py", "--out", str(out_json)]
print("[verify_t4] running: " + " ".join(cmd), flush=True)
with out_log.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line)
    rc = proc.wait()
print(f"[verify_t4] exit_rc={rc}", flush=True)
if rc != 0 or not out_json.is_file():
    print("[verify_t4] VERIFY_T4_FAILED", flush=True)
else:
    d = json.loads(out_json.read_text())
    print(f"[verify_t4] VERIFY_T4_DONE gate_passed={d.get('gate_passed')}", flush=True)
'''
    p = SCRIPTS_DIR / "remote_verify_t4.py"
    p.write_text(code, encoding="utf-8")
    return p


def make_remote_arm_script(arm: dict[str, Any]) -> Path:
    name = arm["name"]
    seed = int(arm["seed"])
    task_order = str(arm["task_order"])
    expert_ranks = arm["expert_ranks"]
    extra_ranks = f', "--expert-ranks", "{expert_ranks}"' if expert_ranks else ""
    code = f'''import hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

paths = json.loads(Path("/content/out/paths.json").read_text())
arm_name = "{name}"
hf_repo = "{HF_REPO}"
hf_prefix = "{HF_PREFIX_ROOT}/{name}"
out_json = Path(f"/content/out/{{arm_name}}.json")
out_log = Path(f"/content/out/{{arm_name}}.log")
adapter_dir = Path(f"/content/out/adapters/{{arm_name}}")
verify_json = Path(f"/content/out/{{arm_name}}_hf_verify.json")

cmd = [
    sys.executable, "/content/tmt3/tools/run_phase35_upcycle.py",
    "--mode", "cl_eval", "--cl-arm", "B2_PROTO",
    "--base-checkpoint", paths["base_checkpoint"],
    "--data-dir", paths["p35_dir"],
    "--cl-data-dir", paths["cl_data_dir"],
    "--eval-dir", paths["eval_dir"],
    "--eval-shift-dir", paths["eval_shift_dir"],
    "--out-dir", "/content/out",
    "--out", str(out_json),
    "--split-layer", "6",
    "--sim-threshold", "0.20",
    "--centered-l6-proto", "--proto-mean-source", "cl_train",
    "--freeze-locked-slots", "--reserve-replay-slot", "--exclude-replay-slots-from-freeze",
    "--batch-size", "8", "--grad-accum", "1",
    "--steps-per-task", "600",
    "--max-eval-bytes", "128000",
    "--device", "cuda", "--precision", "fp16-amp", "--compile",
    "--seed", "{seed}",
    "--task-order", "{task_order}",
    "--save-adapter", "--save-adapter-dir", str(adapter_dir),
    "--hf-upload-repo", hf_repo,
    "--hf-upload-prefix", hf_prefix + "/",
    "--log-every", "150"{extra_ranks},
]

env = dict(os.environ)
env["PYTHONUNBUFFERED"] = "1"
env["PYTHONPATH"] = "/content/tmt3/src:/content/tmt3/tools"

t0 = time.time()
print(f"[arm:{{arm_name}}] START " + " ".join(cmd), flush=True)
with out_log.open("w", encoding="utf-8") as lf:
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lf.write(line)
        lf.flush()
    rc = proc.wait()
elapsed = time.time() - t0
print(f"[arm:{{arm_name}}] exit_rc={{rc}} elapsed_s={{elapsed:.1f}}", flush=True)
if rc != 0 or not out_json.is_file():
    verify_json.write_text(json.dumps({{"arm": arm_name, "ok": False, "reason": f"run_rc={{rc}}"}}, indent=2))
    print(f"[arm:{{arm_name}}] ARM_FAILED rc={{rc}}", flush=True)
    raise SystemExit(rc or 1)

# Also upload <arm>.json and <arm>.log to HF prefix
from huggingface_hub import HfApi, hf_hub_download
api = HfApi()
for lp in (out_json, out_log):
    api.upload_file(
        path_or_fileobj=str(lp),
        path_in_repo=f"{{hf_prefix}}/{{lp.name}}",
        repo_id=hf_repo,
        repo_type="model",
    )
    print(f"[arm:{{arm_name}}] uploaded {{lp.name}} -> {{hf_repo}}/{{hf_prefix}}/{{lp.name}}", flush=True)

# Re-download and SHA-256 verify all 4 core files
tmp_cache = Path("/content/hf_verify_tmp")
if tmp_cache.exists():
    shutil.rmtree(tmp_cache)
tmp_cache.mkdir(parents=True, exist_ok=True)
checks = {{}}
all_ok = True
for fname, local_p in [
    ("adapter.npz", adapter_dir / "adapter.npz"),
    ("config.json", adapter_dir / "config.json"),
    ("manifest.json", adapter_dir / "manifest.json"),
    (out_json.name, out_json),
]:
    dl_p = Path(hf_hub_download(
        repo_id=hf_repo,
        filename=f"{{hf_prefix}}/{{fname}}",
        repo_type="model",
        force_download=True,
        cache_dir=str(tmp_cache),
    ))
    l_sha = sha256_file(local_p)
    r_sha = sha256_file(dl_p)
    l_sz = local_p.stat().st_size
    r_sz = dl_p.stat().st_size
    ok = (l_sha == r_sha) and (l_sz == r_sz)
    if not ok:
        all_ok = False
    checks[fname] = {{"local_sha256": l_sha, "remote_sha256": r_sha, "bytes": l_sz, "remote_bytes": r_sz, "ok": ok}}
shutil.rmtree(tmp_cache, ignore_errors=True)

art = json.loads(out_json.read_text())
summary = {{
    "arm": arm_name,
    "ok": all_ok and art.get("status") == "COMPLETED",
    "status": art.get("status"),
    "elapsed_s": elapsed,
    "hf_repo": hf_repo,
    "hf_prefix": hf_prefix,
    "files": checks,
    "derived_BWT": (art.get("derived") or {{}}).get("BWT"),
    "graph_breaks": ((art.get("training") or {{}}).get("graph_breaks")),
    "recompiles": ((art.get("training") or {{}}).get("recompiles")),
    "overflow_skips": (((art.get("training") or {{}}).get("scaler") or {{}}).get("overflow_skips")),
    "skipped_steps": ((art.get("training") or {{}}).get("skipped_steps")),
}}
verify_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\\n")
print(f"[arm:{{arm_name}}] ARM_DONE ok={{summary['ok']}} BWT={{summary['derived_BWT']}}", flush=True)
'''
    p = SCRIPTS_DIR / f"remote_arm_{name}.py"
    p.write_text(code, encoding="utf-8")
    return p


def stop_and_verify_vm(status: dict[str, Any]) -> None:
    log("stopping Paid Colab VM unconditionally...")
    for attempt in range(1, 4):
        rc, out = run_cmd([COLAB_BIN, "stop", "-s", SESSION_NAME], timeout=90)
        log(f"colab stop attempt {attempt} rc={rc}: {out.strip()[:300]}")
        bal, act, u_out = get_colab_usage()
        no_sess, s_out = get_colab_sessions()
        if act == 0 and no_sess:
            status["vm_stop_ok"] = True
            status["vm_stop_verified"] = True
            status["post_stop_balance_immediate"] = bal
            break
        time.sleep(10)
    else:
        status["vm_stop_ok"] = False
        status["vm_stop_verified"] = False
        log("WARNING: VM stop not yet verified after 3 attempts!")
    log("sleeping 45s for delayed billing settlement...")
    time.sleep(45)
    bal2, act2, u_out2 = get_colab_usage()
    no_sess2, s_out2 = get_colab_sessions()
    status["settled_balance"] = bal2
    status["settled_active_assignments"] = act2
    status["settled_no_sessions"] = no_sess2
    status["settled_usage_raw"] = u_out2
    status["settled_sessions_raw"] = s_out2
    if status.get("start_balance") is not None and bal2 is not None:
        status["spent_cu"] = round(float(status["start_balance"]) - float(bal2), 4)
    write_status(status)
    log(f"post-settlement: balance={bal2} CU active={act2} no_sessions={no_sess2} spent={status.get('spent_cu')}")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
    status: dict[str, Any] = {
        "mission": "p5-o1-stage1-run",
        "session": SESSION_NAME,
        "branch": BRANCH,
        "exact_sha": EXACT_SHA,
        "start_utc": utciso(),
        "phase": "init",
        "arms": {},
        "exit_reason": None,
        "vm_stop_ok": None,
        "vm_stop_verified": None,
    }
    write_status(status)

    # Pre-launch safety & mutex check on agroaudit
    now = utcnow()
    if now >= NEW_GPU_CUTOFF:
        status["exit_reason"] = f"past_new_gpu_cutoff_{now.isoformat()}"
        write_status(status)
        log(status["exit_reason"])
        return 1

    bal, act, u_out = get_colab_usage()
    no_sess, s_out = get_colab_sessions()
    log(f"pre-launch: balance={bal} active={act} no_sess={no_sess}")
    if bal is None or act != 0 or not no_sess:
        status["exit_reason"] = f"mutex_check_failed: bal={bal} act={act} no_sess={no_sess}"
        status["pre_launch_usage"] = u_out
        status["pre_launch_sessions"] = s_out
        write_status(status)
        return 1
    if bal <= ABORT_BALANCE_CU:
        status["exit_reason"] = f"balance_below_abort_{bal}"
        write_status(status)
        return 1
    if not HF_TOKEN_PATH.is_file() or HF_TOKEN_PATH.stat().st_size < 100:
        status["exit_reason"] = "hf_token_missing_or_tiny"
        write_status(status)
        return 1

    start_balance = float(bal)
    status["start_balance"] = start_balance
    write_status(status)

    stop_flag = threading.Event()
    wd = threading.Thread(target=watchdog_loop, args=(start_balance, stop_flag), daemon=True)
    start_attempted = False
    try:
        status["phase"] = "starting_vm"
        write_status(status)
        # A timed-out start may already have allocated the named VM.
        start_attempted = True
        rc, out = run_cmd([COLAB_BIN, "start", "-s", SESSION_NAME, "--gpu", "T4"], timeout=180)
        log(f"colab start rc={rc}: {out.strip()[:400]}")
        if rc != 0:
            status["exit_reason"] = f"colab_start_failed_rc_{rc}"
            status["start_out"] = out[-1000:]
            return 1
        wd.start()

        # Upload HF token safely (never read or print its contents!)
        rc, out = run_cmd([COLAB_BIN, "upload", "-s", SESSION_NAME, str(HF_TOKEN_PATH), "/tmp/.hf_token_stage"], timeout=60)
        log(f"hf token upload rc={rc}")
        if rc != 0:
            status["exit_reason"] = f"hf_token_upload_failed_rc_{rc}"
            return 1

        # Setup inside VM
        status["phase"] = "remote_setup"
        write_status(status)
        setup_script = make_remote_setup_script()
        rc, out = run_cmd([COLAB_BIN, "exec", "-s", SESSION_NAME, "-f", str(setup_script), "--timeout", "0"], log_path=OUT_DIR / "setup.log")
        log(f"remote_setup rc={rc}")
        if ABORT_EVENT.is_set():
            status["exit_reason"] = f"aborted_during_setup:{ABORT_REASON[0]}"
            return 1
        if rc != 0 or "SETUP_OK" not in out:
            status["exit_reason"] = "remote_setup_failed"
            return 1
        run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, "/content/out/paths.json", str(OUT_DIR / "paths.json")], timeout=60)

        # Step 0 verify_t4.py
        status["phase"] = "step0_verify_t4"
        write_status(status)
        v_script = make_remote_verify_script()
        rc, out = run_cmd([COLAB_BIN, "exec", "-s", SESSION_NAME, "-f", str(v_script), "--timeout", "0"], log_path=OUT_DIR / "verify_t4_exec.log")
        run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, "/content/out/verify_t4.json", str(OUT_DIR / "verify_t4.json")], timeout=60)
        run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, "/content/out/verify_t4.log", str(OUT_DIR / "verify_t4.log")], timeout=60)
        v_path = OUT_DIR / "verify_t4.json"
        if ABORT_EVENT.is_set():
            status["exit_reason"] = f"aborted_during_verify_t4:{ABORT_REASON[0]}"
            return 1
        if not v_path.is_file():
            status["exit_reason"] = "step0_verify_t4_missing_json"
            return 1
        v_data = json.loads(v_path.read_text(encoding="utf-8"))
        status["verify_t4_gate_passed"] = bool(v_data.get("gate_passed"))
        write_status(status)
        if not v_data.get("gate_passed"):
            status["exit_reason"] = "step0_verify_t4_failed"
            log("HARD ABORT: Step 0 verify_t4.py gate_passed=False!")
            return 1
        log("Step 0 verify_t4.py PASSED! Proceeding to 4 sequential arms.")

        # 4 sequential arms
        for idx, arm in enumerate(ARMS, start=1):
            name = arm["name"]
            if ABORT_EVENT.is_set():
                status["arms"][name] = {"skipped": True, "reason": ABORT_REASON[0]}
                continue
            now = utcnow()
            live_bal, _, _ = get_colab_usage()
            spend = (start_balance - live_bal) if live_bal is not None else None
            mins_to_hard = (HARD_GPU_STOP - now).total_seconds() / 60.0
            log(f"pre-arm {idx} ({name}): live_bal={live_bal} spend={spend} mins_to_hard={mins_to_hard:.1f}")
            if idx >= 2:
                if live_bal is None:
                    status["arms"][name] = {"skipped": True, "reason": "usage_unavailable"}
                    continue
                if live_bal <= ABORT_BALANCE_CU or spend >= WATCHDOG_CU or spend >= MISSION_CAP_CU:
                    status["arms"][name] = {"skipped": True, "reason": f"budget_stop_bal={live_bal}_spend={spend:.2f}"}
                    status["exit_reason"] = f"budget_stop_before_{name}"
                    break
                if (MISSION_CAP_CU - spend) < MIN_ARM_HEADROOM_CU:
                    status["arms"][name] = {"skipped": True, "reason": f"low_cap_headroom={MISSION_CAP_CU - spend:.2f}"}
                    continue
                if now >= NEW_GPU_CUTOFF:
                    status["arms"][name] = {"skipped": True, "reason": "past_new_gpu_cutoff"}
                    continue
                if mins_to_hard < 45.0:
                    status["arms"][name] = {"skipped": True, "reason": f"under_45m_to_hard_stop={mins_to_hard:.1f}"}
                    continue

            status["phase"] = f"arm_{idx}_{name}"
            status["arms"][name] = {"started_utc": utciso(), "status": "running", "pre_balance": live_bal}
            write_status(status)

            a_script = make_remote_arm_script(arm)
            rc, out = run_cmd([COLAB_BIN, "exec", "-s", SESSION_NAME, "-f", str(a_script), "--timeout", "0"], log_path=OUT_DIR / f"{name}_exec.log")
            run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, f"/content/out/{name}.json", str(OUT_DIR / f"{name}.json")], timeout=120)
            run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, f"/content/out/{name}_hf_verify.json", str(OUT_DIR / f"{name}_hf_verify.json")], timeout=60)
            run_cmd([COLAB_BIN, "download", "-s", SESSION_NAME, f"/content/out/{name}.log", str(OUT_DIR / f"{name}.log")], timeout=60)

            hv_path = OUT_DIR / f"{name}_hf_verify.json"
            hv = json.loads(hv_path.read_text(encoding="utf-8")) if hv_path.is_file() else {}
            post_bal, _, _ = get_colab_usage()
            status["arms"][name] = {
                "started_utc": status["arms"][name]["started_utc"],
                "finished_utc": utciso(),
                "exec_rc": rc,
                "pre_balance": live_bal,
                "post_balance": post_bal,
                "ok": bool(hv.get("ok")),
                "status": hv.get("status", "UNKNOWN"),
                "derived_BWT": hv.get("derived_BWT"),
                "elapsed_s": hv.get("elapsed_s"),
                "graph_breaks": hv.get("graph_breaks"),
                "recompiles": hv.get("recompiles"),
                "overflow_skips": hv.get("overflow_skips"),
                "skipped_steps": hv.get("skipped_steps"),
            }
            write_status(status)
            log(f"arm {idx} ({name}) finished: ok={hv.get('ok')} rc={rc} BWT={hv.get('derived_BWT')} post_bal={post_bal}")
            if ABORT_EVENT.is_set():
                status["exit_reason"] = f"aborted_during_{name}:{ABORT_REASON[0]}"
                break

        if status["exit_reason"] is None:
            status["exit_reason"] = "completed_all_processed_arms"
        return 0
    except Exception as exc:  # noqa: BLE001
        status["exit_reason"] = f"exception:{type(exc).__name__}:{exc}"
        log(f"UNHANDLED EXCEPTION: {type(exc).__name__}: {exc}")
        return 1
    finally:
        stop_flag.set()
        status["phase"] = "stopping"
        status["end_utc"] = utciso()
        write_status(status)
        if start_attempted:
            stop_and_verify_vm(status)
        status["phase"] = "done"
        write_status(status)


if __name__ == "__main__":
    raise SystemExit(main())
