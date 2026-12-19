"""
OpenSky Local Benchmark Harness (Agent 8: perf-ci)
==================================================
Collects real hardware CPU GEMV throughput + backend dispatch from
build/opensky_win_daemon.exe --bench, plus engine gate checks, and writes
results/opensky_local_bench.json with honest measurement_type tagging.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_bench_binary() -> dict:
    exe = os.path.join(ROOT, "build", "opensky_win_daemon.exe")
    if not os.path.exists(exe):
        return {"measurement_type": "unavailable", "error": "daemon binary not built"}
    out = subprocess.check_output([exe, "--bench"], cwd=ROOT, text=True, timeout=120)
    for line in reversed(out.strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            return json.loads(line)
    return {"measurement_type": "unavailable", "error": "no json output"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/opensky_local_bench.json")
    args = ap.parse_args()
    bench = run_bench_binary()
    report = {
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": git_sha(),
        "host": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "measurement_type": bench.get("measurement_type", "cpu_dryrun"),
        "windows_11_cpu_igpu": bench,
        "engine_gates": {
            "simd_parity": os.path.exists(os.path.join(ROOT, "results", "pkrdx_v2_parity.json")),
            "redteam": os.path.exists(os.path.join(ROOT, "results", "redteam_firewall_suite.json")) if hasattr(os.path, "exists") else False,
        },
        "deferred_hardware": {
            "android_galaxy_f23": "requires live adb device (see benchmarks/profile_android_f23.sh)",
            "windows_11_sustained_thermal": "requires 5-minute profile run (see benchmarks/profile_win11.ps1)",
            "vulkan_igpu_prefill": "requires glslc SPIR-V build (CMake auto-compiles when glslc present)",
        },
    }
    os.makedirs(os.path.dirname(os.path.join(ROOT, args.out)) or ".", exist_ok=True)
    with open(os.path.join(ROOT, args.out), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
