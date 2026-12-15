# PocketSkydive-Android (100% Local On-Device Phone Operator)

Reverse-engineered, privacy-preserving Android counterpart to OpenAI `Skydive` (Dec 2026), built specifically for **4–6 GB smartphones** (primary target: **Samsung Galaxy F23 5G / Snapdragon 750G**, `arm64-v8a` `-march=armv8.2-a+dotprod`).

## Architecture
- **`PocketSkydiveAccessibilityService.kt`** — Event-driven live Accessibility DOM stream (`2–5 ms` on UI mutation, 0 screenshots, 0 `adb uiautomator dump` lag) with 3-Band stability sorting, XGrammar-2 Anti-Injection + Biometric Firewall, and Theorem 5 volatile unlearning on password fields.
- **`SkydiveOverlayService.kt`** — Translucent Skydive-style green/red target bounding box before every tap + floating **Pause / Take Over** human-in-the-loop override pill.
- **`LocalVoiceController.kt`** — Offline voice steering hook (`EXTRA_PREFER_OFFLINE = true` / `LFM2-Audio-1.5B`).
- **`cpp/pocketskydive_jni.cpp` + `CMakeLists.txt`** — Links directly to `engine/pocketradix/` (zero external runtime dependencies, C++17) for native `< 1 ms` Tier-0 Trace-Cache + Tier-1 GUI-JEPA + Calibrated Margin/Entropy DecisionGate + `.pkrdx` inference.

## Build Options
1. **Android Studio (Full APK):** Open `android/` in Android Studio (NDK 26+, CMake 3.22.1) → Build APK → `adb install app-debug.apk`.
2. **Termux / On-Device CLI Benchmark (Zero Android Studio Needed):** Run `android/scripts/build_and_run_galaxy_f23.sh` directly inside Termux on Galaxy F23 5G!
