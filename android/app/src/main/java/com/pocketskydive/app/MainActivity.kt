package com.pocketskydive.app

import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity

class MainActivity : AppCompatActivity() {

    private lateinit var voiceController: LocalVoiceController

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        val statusTxt = TextView(this).apply {
            text = "PocketSkydive Local Operator (Snapdragon 750G / arm64-v8a)\n0 Cloud Bytes | 12x Lossless KIVI+Bellows KV"
            textSize = 15f
            setPadding(24, 32, 24, 24)
        }
        val goalEdit = EditText(this).apply {
            hint = "Enter phone goal (e.g. Open Settings and enable Wi-Fi)"
        }
        val btnStart = Button(this).apply {
            text = "▶ Launch Local Agent + Overlay"
            setOnClickListener {
                PocketSkydiveAccessibilityService.pausedByHuman = false
                PocketSkydiveAccessibilityService.activeGoal = goalEdit.text.toString().ifBlank { "Open Settings" }
                if (Settings.canDrawOverlays(this@MainActivity)) {
                    startService(Intent(this@MainActivity, SkydiveOverlayService::class.java))
                }
                statusTxt.text = "Active Goal: ${PocketSkydiveAccessibilityService.activeGoal}\n${PocketSkydiveAccessibilityService.lastTelemetry}"
            }
        }
        val btnVoice = Button(this).apply {
            text = "🎙 Offline Voice Command"
            setOnClickListener { voiceController.startOfflineListening() }
        }
        val btnAccess = Button(this).apply {
            text = "1. Enable Accessibility Service"
            setOnClickListener { startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS)) }
        }
        val btnOverlay = Button(this).apply {
            text = "2. Grant Overlay Permission"
            setOnClickListener {
                startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
            }
        }

        voiceController = LocalVoiceController(this) { spoken ->
            goalEdit.setText(spoken)
            statusTxt.text = "Voice Goal: $spoken"
        }

        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(32, 48, 32, 32)
            addView(statusTxt)
            addView(goalEdit)
            addView(btnStart)
            addView(btnVoice)
            addView(btnAccess)
            addView(btnOverlay)
        }
        setContentView(layout)
    }

    override fun onDestroy() {
        voiceController.destroy()
        super.onDestroy()
    }
}
