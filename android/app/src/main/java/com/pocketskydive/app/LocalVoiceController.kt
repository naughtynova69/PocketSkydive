package com.pocketskydive.app

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer

/**
 * 100% Offline Voice-Steering Hook for PocketSkydive (Skydive-style mid-task voice redirect).
 * Uses Android on-device offline recognizer (EXTRA_PREFER_OFFLINE = true) by default and can
 * be swapped directly to local LFM2-Audio-1.5B / whisper.cpp PCM16 streaming.
 */
class LocalVoiceController(
    private val context: Context,
    private val onGoalUpdated: (String) -> Unit
) {
    private var recognizer: SpeechRecognizer? = null

    fun startOfflineListening() {
        if (!SpeechRecognizer.isRecognitionAvailable(context)) return
        recognizer?.destroy()
        recognizer = SpeechRecognizer.createSpeechRecognizer(context).apply {
            setRecognitionListener(object : RecognitionListener {
                override fun onResults(results: Bundle?) {
                    val spoken = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                    if (!spoken.isNullOrBlank()) {
                        if (spoken.lowercase().contains("stop") || spoken.lowercase().contains("pause")) {
                            PocketSkydiveAccessibilityService.pausedByHuman = true
                        } else {
                            PocketSkydiveAccessibilityService.pausedByHuman = false
                            PocketSkydiveAccessibilityService.activeGoal = spoken
                        }
                        onGoalUpdated(spoken)
                    }
                }
                override fun onReadyForSpeech(params: Bundle?) {}
                override fun onBeginningOfSpeech() {}
                override fun onRmsChanged(rmsdB: Float) {}
                override fun onBufferReceived(buffer: ByteArray?) {}
                override fun onEndOfSpeech() {}
                override fun onError(error: Int) {}
                override fun onPartialResults(partialResults: Bundle?) {}
                override fun onEvent(eventType: Int, params: Bundle?) {}
            })
        }
        val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
        }
        recognizer?.startListening(intent)
    }

    fun destroy() {
        recognizer?.destroy()
        recognizer = null
    }
}
