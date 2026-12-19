package com.pocketskydive.app

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.TextView
import androidx.appcompat.app.AppCompatActivity
import androidx.biometric.BiometricPrompt
import androidx.core.content.ContextCompat
import java.io.File
import java.security.MessageDigest

class MainActivity : AppCompatActivity() {

    companion object {
        private const val REQ_OPEN_MODEL = 7001
    }

    private lateinit var voiceController: LocalVoiceController
    private lateinit var statusTxt: TextView
    private lateinit var goalEdit: EditText

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        statusTxt = TextView(this).apply {
            text = "OpenSky Mobile (Snapdragon 750G / arm64-v8a)\n0 Cloud Bytes | 12x Lossless KIVI+Bellows KV | Offline"
            textSize = 15f
            setPadding(24, 32, 24, 24)
        }
        goalEdit = EditText(this).apply {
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
        val btnModel = Button(this).apply {
            text = "3. Load Local .pkrdx Model (offline)"
            setOnClickListener {
                val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "*/*"
                }
                startActivityForResult(intent, REQ_OPEN_MODEL)
            }
        }
        val btnTelemetry = Button(this).apply {
            text = "Refresh Native Telemetry"
            setOnClickListener {
                statusTxt.text = "Telemetry: " + PocketSkydiveNative.nativeGetTelemetry()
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
            addView(btnModel)
            addView(btnTelemetry)
        }
        setContentView(layout)
        handleIntent(intent)
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        setIntent(intent)
        handleIntent(intent)
    }

    private fun handleIntent(intent: Intent?) {
        if (intent?.action == PocketSkydiveAccessibilityService.ACTION_BIOMETRIC_APPROVAL) {
            showBiometricPrompt(intent.getStringExtra("label") ?: "high-risk action")
        }
    }

    private fun showBiometricPrompt(label: String) {
        val executor = ContextCompat.getMainExecutor(this)
        val prompt = BiometricPrompt(this, executor, object : BiometricPrompt.AuthenticationCallback() {
            override fun onAuthenticationSucceeded(result: BiometricPrompt.AuthenticationResult) {
                super.onAuthenticationSucceeded(result)
                PocketSkydiveAccessibilityService.completeBiometricApproval(true)
            }
            override fun onAuthenticationError(errorCode: Int, errString: CharSequence) {
                super.onAuthenticationError(errorCode, errString)
                PocketSkydiveAccessibilityService.completeBiometricApproval(false)
            }
            override fun onAuthenticationFailed() {
                super.onAuthenticationFailed()
                // allow retry; final error callback handles denial
            }
        })
        val info = BiometricPrompt.PromptInfo.Builder()
            .setTitle("OpenSky Biometric Approval")
            .setSubtitle("Approve: $label")
            .setNegativeButtonText("Cancel")
            .build()
        prompt.authenticate(info)
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQ_OPEN_MODEL && resultCode == Activity.RESULT_OK && data?.data != null) {
            val uri: Uri = data.data!!
            try {
                val dst = File(filesDir, "opensky_model.pkrdx")
                contentResolver.openInputStream(uri)?.use { input ->
                    dst.outputStream().use { output -> input.copyTo(output) }
                }
                val bytes = dst.readBytes()
                val magic = if (bytes.size >= 4) String(bytes, 0, 4, Charsets.US_ASCII) else ""
                if (magic != "PKR2" && magic != "PKRD") {
                    statusTxt.text = "Model rejected: invalid .pkrdx magic ($magic)"
                    return
                }
                val sha = MessageDigest.getInstance("SHA-256").digest(bytes)
                    .take(8).joinToString("") { "%02x".format(it) }
                val ok = PocketSkydiveNative.nativeLoadModel(dst.absolutePath)
                statusTxt.text = if (ok) {
                    "Model loaded offline (${bytes.size / 1024} KB, sha256=$sha, magic=$magic)"
                } else {
                    "Model load failed (magic=$magic)"
                }
            } catch (e: Exception) {
                statusTxt.text = "Model load error: ${e.message}"
            }
        }
    }

    override fun onDestroy() {
        voiceController.destroy()
        super.onDestroy()
    }
}
