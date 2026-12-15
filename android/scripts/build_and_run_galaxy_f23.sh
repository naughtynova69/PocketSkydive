#!/usr/bin/env bash
# 1-Click On-Device Build & Benchmark Script for Samsung Galaxy F23 5G (Snapdragon 750G)
# Run directly inside Termux (Android) OR cross-compile via Android NDK on Linux/WSL!
set -euo pipefail

echo "=== PocketSkydive / PocketRadix On-Device Build (ARMv8.2-A NEON + DotProd) ==="
CXX="${CXX:-clang++}"
ARCH_FLAGS=""
if [ "$(uname -m)" = "aarch64" ]; then
    ARCH_FLAGS="-march=armv8.2-a+dotprod"
fi

mkdir -p build_android
echo "[1/4] Compiling C++17 Module A (test_pocketradix)..."
$CXX -O3 -std=c++17 $ARCH_FLAGS -Wall -Wextra engine/pocketradix/test_pocketradix.cpp -o build_android/test_pocketradix

echo "[2/4] Compiling C++17 v2 Engine with Lossless 12x PerChannelKeyFwhtValueCache..."
$CXX -O3 -std=c++17 $ARCH_FLAGS -Wall -Wextra engine/pocketradix/test_pocketradix_engine.cpp -o build_android/test_pocketradix_engine

echo "[3/4] Compiling C++17 3-Bank Ring Async Expert Prefetcher..."
$CXX -O3 -std=c++17 $ARCH_FLAGS -pthread -Wall -Wextra engine/pocketradix/test_async_expert_prefetch.cpp -o build_android/test_async_expert_prefetch

echo "[4/4] Compiling PocketRadix CLI..."
$CXX -O3 -std=c++17 $ARCH_FLAGS -Wall -Wextra engine/pocketradix/pocketradix_cli.cpp -o build_android/pocketradix_cli

echo "=== Running All On-Device Native Verification & Benchmarks ==="
(cd build_android && ./test_pocketradix && ./test_pocketradix_engine && ./test_async_expert_prefetch && ./pocketradix_cli --all)
echo "=== DONE: Samsung Galaxy F23 5G Native Benchmark Complete ==="
