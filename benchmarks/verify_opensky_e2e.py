"""
OpenSky End-to-End Verification Runner (Agent 7 + Agent 8)
==========================================================
Runs every local gate available on the current host and emits an honest JSON
report (tagged cpu_dryrun / real_hardware). Does not fabricate missing hardware.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(cmd, timeout=120):
    t0 = time.perf_counter()
    try:
        p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=timeout)
        return {"cmd": cmd, "exit_code": p.returncode, "elapsed_s": round(time.perf_counter() - t0, 3),
                "stdout": p.stdout[-4000:], "stderr": p.stderr[-2000:], "passed": p.returncode == 0}
    except Exception as exc:
        return {"cmd": cmd, "exit_code": -1, "passed": False, "error": str(exc)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-json", default="results/opensky_e2e_verification.json")
    args = ap.parse_args()
    checks = []
    checks.append(run([os.path.join("build", "test_simd_parity.exe")]))
    checks.append(run([os.path.join("build", "test_pkrdx_v2.exe")]))
    checks.append(run([os.path.join("build", "test_pkrdx_v2_runtime.exe"),
                       "--model", "prep/fixtures/mini_hybrid_v2.pkrdx",
                       "--dump", "build/v2_runtime_logits.json"]))
    checks.append(run([sys.executable, "prep/verify_v2_runtime_parity.py",
                       "--fixture", "prep/fixtures/mini_hybrid_v2.pkrdx",
                       "--logits", "build/v2_runtime_logits.json",
                       "--out-json", "results/v2_runtime_parity.json"]))
    checks.append(run([os.path.join("build", "opensky_win_daemon.exe"), "--self-test"]))
    checks.append(run([os.path.join("build", "win_overlay.exe"), "--self-test"]))
    checks.append(run([sys.executable, "prep/verify_pkrdx_v2_parity.py",
                       "--fixture", "prep/fixtures/mini_hybrid_v2.pkrdx",
                       "--out-json", "results/pkrdx_v2_parity.json"]))
    checks.append(run([sys.executable, "benchmarks/redteam_firewall_suite.py",
                       "--out-json", "results/redteam_firewall_suite.json"]))
    report = {
        "measurement_type": "real_hardware",
        "note": "C++ gate binaries execute on host CPU/OS (real hardware); Python suites are deterministic cpu_dryrun.",
        "checks": checks,
        "passed": all(c["passed"] for c in checks),
    }
    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    for c in checks:
        print(f"[{'PASS' if c['passed'] else 'FAIL'}] {' '.join(c['cmd'])}")
        if not c["passed"]:
            print(c.get("stdout", "")[-1500:])
            print(c.get("stderr", "")[-800:])
    print("E2E:", "PASS" if report["passed"] else "FAIL")
    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
