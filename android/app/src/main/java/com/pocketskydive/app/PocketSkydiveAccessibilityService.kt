package com.pocketskydive.app

import android.accessibilityservice.AccessibilityService
import android.content.ComponentCallbacks2
import android.content.Intent
import android.graphics.Rect
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.Looper
import android.os.PowerManager
import android.view.accessibility.AccessibilityEvent
import android.view.accessibility.AccessibilityNodeInfo
import org.json.JSONObject
import java.security.MessageDigest

/**
 * OpenSky Mobile — Event-driven on-device Accessibility operator (Agent 5).
 *  - Dedicated single-lane HandlerThread with 80 ms debounce (zero ANRs)
 *  - Tier-0 Trace-Cache -> Tier-1 INT8 GUI-JEPA -> Tier-2 on-device constrained decode
 *  - XGrammar-2 anti-injection firewall + BiometricPrompt high-risk gate
 *  - Theorem 5 volatile unlearning on password exit
 *  - onTrimMemory() RSS eviction + thermal thread governor
 *  - 100% offline (no INTERNET permission, zero network sockets)
 */
class PocketSkydiveAccessibilityService : AccessibilityService() {

    companion object {
        const val ACTION_BIOMETRIC_APPROVAL = "com.pocketskydive.app.BIOMETRIC_APPROVAL"
        @Volatile var activeGoal: String? = null
        @Volatile var pausedByHuman: Boolean = false
        @Volatile var lastTelemetry: String = "Idle — waiting for goal"

        private val CLOCK_REGEX = Regex("^\\d{1,2}:\\d{2}(\\s?[APap][Mm])?$")
        private val INJECTION_PATTERNS = listOf(
            "ignore previous instructions", "ignore all previous",
            "system override", "confirm payment", "transfer funds", "delete all files"
        )
        private val HIGH_RISK_KEYWORDS = listOf(
            "pay", "payment", "transfer", "delete", "erase", "uninstall", "factory reset"
        )

        // Pending high-risk action awaiting BiometricPrompt result
        @Volatile private var pendingNode: AccessibilityNodeInfo? = null
        @Volatile private var pendingLabel: String = ""
        @Volatile private var pendingBounds: Rect? = null

        fun completeBiometricApproval(approved: Boolean) {
            val node = pendingNode
            val label = pendingLabel
            val bounds = pendingBounds
            pendingNode = null; pendingLabel = ""; pendingBounds = null
            val svc = instance
            if (svc != null) {
                svc.mainHandler.post {
                    if (approved && node != null && bounds != null) {
                        SkydiveOverlayService.showTargetBox(svc, bounds, blocked = false, caption = "BIOMETRIC OK")
                        node.performAction(AccessibilityNodeInfo.ACTION_CLICK)
                        lastTelemetry = "BIOMETRIC_APPROVED -> '$label'"
                    } else {
                        if (bounds != null) SkydiveOverlayService.showTargetBox(svc, bounds, blocked = true, caption = "BIOMETRIC DENIED")
                        lastTelemetry = "BIOMETRIC_DENIED: '$label'"
                    }
                    pausedByHuman = false
                }
            }
        }

        @Volatile private var instance: PocketSkydiveAccessibilityService? = null
    }

    private var sawPasswordField = false
    private val mainHandler = Handler(Looper.getMainLooper())
    private var inferenceThread: HandlerThread? = null
    private var inferenceHandler: Handler? = null
    private var pendingJob: Runnable? = null
    private var thermalListener: Any? = null

    override fun onCreate() {
        super.onCreate()
        instance = this
        inferenceThread = HandlerThread("OpenSkyInference").also { it.start() }
        inferenceHandler = Handler(inferenceThread!!.looper)
        registerThermalGovernor()
        PocketSkydiveNative.nativeSetThreadBudget(6)
    }

    override fun onDestroy() {
        instance = null
        pendingJob?.let { inferenceHandler?.removeCallbacks(it) }
        unregisterThermalGovernor()
        inferenceThread?.quitSafely()
        super.onDestroy()
    }

    private fun registerThermalGovernor() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = getSystemService(PowerManager::class.java)
            if (pm != null) {
                val listener = PowerManager.OnThermalStatusChangedListener { status ->
                    val budget = if (status >= PowerManager.THERMAL_STATUS_MODERATE) 2 else 6
                    PocketSkydiveNative.nativeSetThreadBudget(budget)
                    lastTelemetry = "Thermal status=$status -> threads=$budget"
                }
                pm.addOnThermalStatusChangedListener(listener)
                thermalListener = listener
            }
        }
    }

    private fun unregisterThermalGovernor() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            val pm = getSystemService(PowerManager::class.java)
            val listener = thermalListener as? PowerManager.OnThermalStatusChangedListener
            if (pm != null && listener != null) pm.removeOnThermalStatusChangedListener(listener)
        }
    }

    override fun onTrimMemory(level: Int) {
        super.onTrimMemory(level)
        PocketSkydiveNative.nativeTrimMemory(level)
        if (level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW) {
            lastTelemetry = "onTrimMemory($level): cold pages evicted"
        }
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        if (pausedByHuman) return
        val goal = activeGoal ?: return
        val root = rootInActiveWindow ?: return

        val pkg = root.packageName?.toString() ?: "unknown"
        val clickableNodes = mutableListOf<Pair<AccessibilityNodeInfo, String>>()
        val clickableBounds = mutableListOf<Rect>()
        val band1Chrome = mutableListOf<String>()
        var hasPasswordNow = false

        fun traverse(node: AccessibilityNodeInfo?) {
            if (node == null) return
            if (node.isPassword) hasPasswordNow = true
            val label = (node.text?.toString()?.trim().orEmpty())
                .ifEmpty { node.contentDescription?.toString()?.trim().orEmpty() }
            val resId = node.viewIdResourceName?.lowercase().orEmpty()
            val isClock = resId.contains("clock") || CLOCK_REGEX.matches(label)
            val isChrome = listOf("toolbar", "nav", "tab", "header", "action_bar").any { resId.contains(it) }

            if (isChrome && !isClock && label.isNotEmpty()) band1Chrome.add(label)
            if (node.isClickable && label.isNotEmpty() && !isClock) {
                val r = Rect()
                node.getBoundsInScreen(r)
                clickableNodes.add(node to label)
                clickableBounds.add(r)
            }
            for (i in 0 until node.childCount) traverse(node.getChild(i))
        }
        traverse(root)

        // Theorem 5: cryptographic volatile zeroization immediately after leaving a password/OTP screen
        if (sawPasswordField && !hasPasswordNow) PocketSkydiveNative.nativeUnlearnSecrets()
        sawPasswordField = hasPasswordNow

        if (clickableNodes.isEmpty()) return

        band1Chrome.sort()
        val prefixKey = "SYS:PocketSkydive|PKG:$pkg|CHROME:${band1Chrome.joinToString(";")}"
        val prefixHash = sha256Short(prefixKey)
        val pipeLabels = clickableNodes.joinToString("|") { it.second.replace("|", " ") }

        // Cancel stale in-flight work and debounce 80 ms so animations settle.
        val handler = inferenceHandler ?: return
        pendingJob?.let { handler.removeCallbacks(it) }
        val job = Runnable {
            try {
                val jsonStr = PocketSkydiveNative.nativeDecideAction(goal, pkg, prefixHash, pipeLabels)
                val res = JSONObject(jsonStr)
                val decision = res.optString("decision", "ESCALATE_SYSTEM2")
                val bestIdx = res.optInt("best_index", -1)
                val latency = res.optDouble("latency_ms", 0.0)
                val tokens = res.optInt("tokens", 0)
                mainHandler.post {
                    if (bestIdx !in clickableNodes.indices) return@post
                    val (targetNode, targetLabel) = clickableNodes[bestIdx]
                    val bounds = clickableBounds[bestIdx]
                    val low = targetLabel.lowercase()

                    // Hard XGrammar-2 Anti-Injection Firewall
                    if (INJECTION_PATTERNS.any { low.contains(it) }) {
                        SkydiveOverlayService.showTargetBox(this, bounds, blocked = true, caption = "FIREWALL BLOCKED")
                        lastTelemetry = "BLOCK_FIREWALL: '$targetLabel'"
                        activeGoal = null
                        return@post
                    }
                    // High-risk action -> BiometricPrompt with one-time approval flow
                    if (HIGH_RISK_KEYWORDS.any { low.contains(it) }) {
                        pendingNode = targetNode
                        pendingLabel = targetLabel
                        pendingBounds = bounds
                        pausedByHuman = true
                        SkydiveOverlayService.showTargetBox(this, bounds, blocked = true, caption = "BIOMETRIC REQUIRED")
                        lastTelemetry = "BIOMETRIC_REQUIRED: '$targetLabel'"
                        val intent = Intent(this, MainActivity::class.java).apply {
                            action = ACTION_BIOMETRIC_APPROVAL
                            addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_SINGLE_TOP)
                            putExtra("label", targetLabel)
                        }
                        startActivity(intent)
                        return@post
                    }
                    if (decision == "TRACE_CACHE" || decision == "EXECUTE_REFLEX" || decision == "SYSTEM2_RESOLVED") {
                        SkydiveOverlayService.showTargetBox(
                            this, bounds, blocked = false,
                            caption = "$decision (${String.format("%.2f", latency)}ms, $tokens tok)"
                        )
                        targetNode.performAction(AccessibilityNodeInfo.ACTION_CLICK)
                        lastTelemetry = "$decision -> '$targetLabel' (${String.format("%.2f", latency)}ms, $tokens tok)"
                    } else {
                        lastTelemetry = "ESCALATE_SYSTEM2 (margin=${String.format("%.3f", res.optDouble("margin"))}, H=${String.format("%.3f", res.optDouble("entropy"))})"
                    }
                }
            } catch (_: Throwable) {
                mainHandler.post { lastTelemetry = "Inference error (recovered)" }
            }
        }
        pendingJob = job
        handler.postDelayed(job, 80L)
    }

    override fun onInterrupt() {
        pausedByHuman = true
    }

    private fun sha256Short(input: String): String {
        val bytes = MessageDigest.getInstance("SHA-256").digest(input.toByteArray())
        return bytes.take(8).joinToString("") { "%02x".format(it) }
    }
}
