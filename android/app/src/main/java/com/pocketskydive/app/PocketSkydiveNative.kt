package com.pocketskydive.app

/**
 * JNI bridge to zero-dependency C++17 PocketRadix/OpenSky engine (libpocketskydive.so).
 * Compiled for arm64-v8a (-march=armv8.2-a+dotprod+fp16) targeting Snapdragon 750G.
 */
object PocketSkydiveNative {
    init {
        System.loadLibrary("pocketskydive")
    }

    external fun nativeLoadModel(modelPath: String): Boolean
    external fun nativeDecideAction(
        goal: String,
        pkg: String,
        prefixHash: String,
        candidatesPipe: String
    ): String

    external fun nativeUnlearnSecrets(): Int
    external fun nativeGetTelemetry(): String
    external fun nativeTrimMemory(level: Int)
    external fun nativeSetThreadBudget(threads: Int)
}
