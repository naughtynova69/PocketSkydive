package com.pocketskydive.app

/**
 * JNI bridge to zero-dependency C++17 PocketRadix engine (libpocketskydive.so).
 * Compiled for arm64-v8a (-march=armv8.2-a+dotprod) targeting Snapdragon 750G (Galaxy F23 5G).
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
}
