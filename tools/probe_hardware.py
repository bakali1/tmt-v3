#!/usr/bin/env python
"""Hardware probe: confirm the GPU variant on-machine and pin the MX150 profile.

Plan: TMT-UNIFIED-PLAN.md §5 (hardware & precision matrix) and §8 Phase 0
deliverables 1 and 4; swarm plan §4 W7.

What it does
  * local machine: ``nvidia-smi`` if present (here: no GPU -> recorded as such);
  * MX150 machine over ssh (``ssh mx150`` by default, $TMT_MX150_SSH overrides):
    name / total memory / driver / compute capability, then exactly one MX150
    profile is pinned - ``mx150-4gb`` (>= 3 GiB reported) or the ``mx150-2gb``
    fallback;
  * T4: recorded PENDING with the exact confirmation command when no sm75 GPU is
    reachable (it is not in this environment);
  * writes results/hardware_profile.json including the precision-profile
    selection (T4: FP16 AMP + FP32 master set; MX150: FP32; CPU: FP32).

If the ssh probe is unreachable the MX150 entry is recorded as PENDING with the
exact command instead of failing the tool.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "results" / "hardware_profile.json"

#: Host alias for the MX150 machine (key auth); override with $TMT_MX150_SSH.
MX150_SSH_HOST = os.environ.get("TMT_MX150_SSH", "mx150")

#: One nvidia-smi query, same on every machine, so variants compare directly.
NVIDIA_SMI_QUERY = (
    "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap "
    "--format=csv,noheader"
)

#: Exact MX150 probe command (also recorded in the JSON).
MX150_PROBE_COMMAND = (
    f"ssh -o BatchMode=yes -o ConnectTimeout=10 {MX150_SSH_HOST} '{NVIDIA_SMI_QUERY}'"
)

#: Exact T4 probe command; run it on the T4 box before any sm75 work.
T4_PROBE_COMMAND = (
    "ssh <t4-host> 'nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap "
    "--format=csv,noheader'"
)

#: MX150 profile names from the §5 precision matrix / configs/example.yaml.
MX150_4GB = "mx150-4gb"
MX150_2GB = "mx150-2gb"

#: Below this reported VRAM the 2 GB fallback profile is pinned (§5).
MX150_4GB_MIN_MIB = 3000


def run(cmd, timeout=20):
    """Run a command list, returning (ok, stdout, stderr)."""
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, "", f"{type(exc).__name__}: {exc}"
    if proc.returncode != 0:
        return False, proc.stdout.strip(), proc.stderr.strip()
    return True, proc.stdout.strip(), proc.stderr.strip()


def parse_nvidia_smi(line):
    """Parse one 'name, memory, driver, compute_cap' CSV line."""
    parts = [part.strip() for part in line.split(",")]
    if len(parts) != 4:
        raise ValueError(f"unexpected nvidia-smi output: {line!r}")
    name, memory, driver, cap = parts
    memory_mib = int(memory.split()[0])
    return {
        "name": name,
        "memory_total_mib": memory_mib,
        "driver_version": driver,
        "compute_capability": cap,
    }


def probe_local():
    """nvidia-smi on this machine; record 'no local GPU' honestly when absent."""
    if shutil.which("nvidia-smi") is None:
        return {
            "status": "NO_GPU",
            "reason": "nvidia-smi not found on PATH (no local GPU)",
            "command": NVIDIA_SMI_QUERY,
        }
    ok, out, err = run([*NVIDIA_SMI_QUERY.split()])
    if not ok:
        return {
            "status": "NO_GPU",
            "reason": f"nvidia-smi failed: {err or out}",
            "command": NVIDIA_SMI_QUERY,
        }
    return {"status": "MEASURED", **parse_nvidia_smi(out.splitlines()[0])}


def pin_mx150_profile(memory_total_mib):
    """Exactly one MX150 profile: 4 GB profile, 2 GB fallback (§5)."""
    profile = MX150_4GB if memory_total_mib >= MX150_4GB_MIN_MIB else MX150_2GB
    return profile


def probe_mx150():
    """Over ssh: confirm the MX150 variant and pin exactly one profile."""
    cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10",
           MX150_SSH_HOST, NVIDIA_SMI_QUERY]
    ok, out, err = run(cmd, timeout=30)
    if not ok:
        return {
            "status": "PENDING",
            "reason": f"ssh probe failed: {err or out}",
            "command": MX150_PROBE_COMMAND,
        }
    gpu = parse_nvidia_smi(out.splitlines()[0])
    profile = pin_mx150_profile(gpu["memory_total_mib"])
    return {
        "status": "MEASURED",
        "ssh_host": MX150_SSH_HOST,
        "command": MX150_PROBE_COMMAND,
        **gpu,
        "pinned_profile": profile,
        "pin_rule": (
            f"memory.total >= {MX150_4GB_MIN_MIB} MiB -> {MX150_4GB}; "
            f"otherwise the {MX150_2GB} fallback"
        ),
    }


def probe_t4(local):
    """T4 entry: measured only if this machine really is an sm75 GPU."""
    if local.get("status") == "MEASURED" and local.get("compute_capability") == "7.5":
        return {"status": "MEASURED", **local}
    return {
        "status": "PENDING",
        "reason": "no T4 / sm75 GPU reachable in this environment",
        "command": T4_PROBE_COMMAND,
    }


def precision_profiles(mx150, t4=None):
    """§5 precision matrix, resolved against the probed devices."""
    t4 = t4 or {}
    t4_measured = t4.get("status") == "MEASURED"
    profiles = {
        "cpu": {
            "device": "cpu",
            "precision": "fp32",
            "status": "MEASURED",
            "note": "rulers, gates, synthetic tests, store index, data prep, BM25",
        },
        "t4": {
            "device": "cuda",
            "precision": "fp16-amp",
            "fp32_master_weights": True,
            "fp32_params": [
                "master_weights",
                "norms",
                "rope",
                "softmax",
                "loss",
                "delta_state",
                "delta_keys",
                "delta_inversions",
                "gates",
            ],
            "vram_gb": (
                round(t4["memory_total_mib"] / 1024)
                if t4_measured and t4.get("memory_total_mib")
                else 16
            ),
            "status": "MEASURED" if t4_measured else "PENDING(T4)",
            "note": "FP16 AMP + GradScaler; no BF16/TF32 on Turing; SDPA mem-efficient",
        },
    }
    pinned = mx150.get("pinned_profile")
    if pinned:
        profiles[pinned] = {
            "device": "cuda",
            "precision": "fp32",
            "vram_gb": 4 if pinned == MX150_4GB else 2,
            "status": "PINNED",
            "note": "Pascal GP108: no tensor cores, FP16 crippled -> FP32 inference",
        }
    return profiles


def build_profile(with_ssh=True):
    local = probe_local()
    mx150 = probe_mx150() if with_ssh else {
        "status": "PENDING",
        "reason": "ssh probe skipped (--no-ssh)",
        "command": MX150_PROBE_COMMAND,
    }
    t4 = probe_t4(local)
    profiles = precision_profiles(mx150, t4)
    return {
        "tool": "probe_hardware",
        "plan": (
            "TMT-UNIFIED-PLAN.md §5 (hardware & precision matrix) + §8 Phase 0 "
            "deliverables 1 and 4"
        ),
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "host": {
            "machine": platform.machine(),
            "cpu": platform.processor() or platform.machine(),
            "python": platform.python_version(),
        },
        "devices": {"cpu": {"status": "MEASURED", "name": platform.processor() or platform.machine()},
                    "mx150": mx150,
                    "t4": t4},
        "precision_profiles": profiles,
        "pinned_mx150_profile": mx150.get("pinned_profile"),
        "mx150_profile_rule": (
            f"exactly one MX150 profile is pinned: {MX150_4GB} when nvidia-smi reports "
            f">= {MX150_4GB_MIN_MIB} MiB, else the {MX150_2GB} fallback"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--no-ssh", action="store_true", help="skip the remote MX150 probe")
    parser.add_argument("--json", action="store_true", help="print the full JSON")
    args = parser.parse_args(argv)

    profile = build_profile(with_ssh=not args.no_ssh)
    text = json.dumps(profile, indent=2)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text + "\n", encoding="utf-8")
    print(f"wrote {args.out}")
    if args.json:
        print(text)
    for name, device in profile["devices"].items():
        status = device.get("status")
        if name == "mx150":
            print(f"{name:6s} {status:9s} pinned={device.get('pinned_profile')} "
                  f"({device.get('name', device.get('reason'))})")
        else:
            print(f"{name:6s} {status:9s} {device.get('name', device.get('reason'))}")
    for name, spec in profile["precision_profiles"].items():
        print(f"profile {name:10s} precision={spec['precision']:8s} status={spec['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
