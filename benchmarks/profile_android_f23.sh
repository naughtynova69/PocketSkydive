#!/usr/bin/env bash
# OpenSky Android Galaxy F23 5G (Snapdragon 750G) profiling script (Agent 8)
# Requires: adb + USB/Wireless debugging connected to the device.
set -euo pipefail

OUT_DIR="${OUT_DIR:-results/android_f23_profile}"
DURATION_S="${DURATION_S:-300}"
mkdir -p "$OUT_DIR"

if ! command -v adb >/dev/null 2>&1; then
  echo "[ERROR] adb not found in PATH. Install Android platform-tools first."
  exit 1
fi

echo "[1/5] Device info"
adb shell getprop ro.product.model > "$OUT_DIR/device_model.txt" || true
adb shell getprop ro.board.platform > "$OUT_DIR/board_platform.txt" || true
adb shell getprop ro.build.version.release > "$OUT_DIR/android_version.txt" || true

echo "[2/5] Build & run native arm64 benchmarks on-device via Termux/NDK"
adb shell "cd /data/local/tmp && ./build_android/test_pocketradix && ./build_android/test_pocketradix_engine && ./build_android/test_async_expert_prefetch" \
  > "$OUT_DIR/native_tests.log" 2>&1 || true

echo "[3/5] Thread-scaling sweep (2,4,6,8 threads) via native bench"
for T in 2 4 6 8; do
  adb shell "OPENKY_THREADS=$T ./build_android/pocketradix_cli --all" > "$OUT_DIR/threads_${T}.log" 2>&1 || true
done

echo "[4/5] Sustained RSS + thermal curve (${DURATION_S}s)"
: > "$OUT_DIR/meminfo.log"
: > "$OUT_DIR/thermal.log"
END=$((SECONDS + DURATION_S))
while [ $SECONDS -lt $END ]; do
  TS=$(date +%s)
  echo "=== $TS ===" >> "$OUT_DIR/meminfo.log"
  adb shell dumpsys meminfo com.pocketskydive.app >> "$OUT_DIR/meminfo.log" 2>/dev/null || true
  echo "=== $TS ===" >> "$OUT_DIR/thermal.log"
  adb shell "for z in /sys/class/thermal/thermal_zone*/temp; do echo -n \"$z \"; cat $z; done" >> "$OUT_DIR/thermal.log" 2>/dev/null || true
  sleep 5
done

echo "[5/5] Accessibility event-to-click latency (if service enabled)"
adb shell dumpsys accessibility > "$OUT_DIR/accessibility.txt" 2>/dev/null || true
adb logcat -d -s PocketSkydive:* > "$OUT_DIR/logcat.txt" 2>/dev/null || true

echo "[DONE] Android F23 profile artifacts -> $OUT_DIR"
