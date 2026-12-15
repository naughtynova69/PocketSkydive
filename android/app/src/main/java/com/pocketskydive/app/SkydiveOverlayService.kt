package com.pocketskydive.app

import android.app.Service
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Rect
import android.graphics.drawable.GradientDrawable
import android.os.Build
import android.os.Handler
import android.os.IBinder
import android.os.Looper
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.TextView

/**
 * Skydive-style live translucent target bounding-box overlay + floating Human-in-the-Loop
 * Pause / Take Over pill. Any tap on the pill immediately pauses the agent.
 */
class SkydiveOverlayService : Service() {

    companion object {
        private const val ACTION_SHOW_BOX = "com.pocketskydive.SHOW_BOX"
        private const val EXTRA_RECT = "rect"
        private const val EXTRA_BLOCKED = "blocked"
        private const val EXTRA_CAPTION = "caption"

        fun showTargetBox(ctx: Context, rect: Rect, blocked: Boolean, caption: String) {
            val intent = Intent(ctx, SkydiveOverlayService::class.java).apply {
                action = ACTION_SHOW_BOX
                putExtra(EXTRA_RECT, rect)
                putExtra(EXTRA_BLOCKED, blocked)
                putExtra(EXTRA_CAPTION, caption)
            }
            ctx.startService(intent)
        }
    }

    private lateinit var wm: WindowManager
    private var pillView: Button? = null
    private var boxView: TextView? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    override fun onCreate() {
        super.onCreate()
        wm = getSystemService(WINDOW_SERVICE) as WindowManager
        attachFloatingOverridePill()
    }

    private fun overlayType(): Int =
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O)
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
        else
            @Suppress("DEPRECATION") WindowManager.LayoutParams.TYPE_PHONE

    private fun attachFloatingOverridePill() {
        val btn = Button(this).apply {
            text = "⏸ PocketSkydive: LIVE"
            setTextColor(Color.WHITE)
            setBackgroundColor(Color.parseColor("#CC0F172A"))
            setOnClickListener {
                PocketSkydiveAccessibilityService.pausedByHuman = !PocketSkydiveAccessibilityService.pausedByHuman
                text = if (PocketSkydiveAccessibilityService.pausedByHuman) "▶ PAUSED (Human Control)" else "⏸ PocketSkydive: LIVE"
            }
        }
        val lp = WindowManager.LayoutParams(
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.WRAP_CONTENT,
            overlayType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = 24
            y = 110
        }
        pillView = btn
        wm.addView(btn, lp)
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_SHOW_BOX) {
            @Suppress("DEPRECATION")
            val rect = intent.getParcelableExtra<Rect>(EXTRA_RECT) ?: return START_STICKY
            val blocked = intent.getBooleanExtra(EXTRA_BLOCKED, false)
            val caption = intent.getStringExtra(EXTRA_CAPTION).orEmpty()
            renderBox(rect, blocked, caption)
        }
        return START_STICKY
    }

    private fun renderBox(rect: Rect, blocked: Boolean, caption: String) {
        boxView?.let { runCatching { wm.removeView(it) } }
        val strokeColor = if (blocked) Color.parseColor("#EF4444") else Color.parseColor("#10B981")
        val bg = GradientDrawable().apply {
            setColor(Color.argb(40, Color.red(strokeColor), Color.green(strokeColor), Color.blue(strokeColor)))
            setStroke(6, strokeColor)
            cornerRadius = 18f
        }
        val tv = TextView(this).apply {
            background = bg
            text = caption
            setTextColor(Color.WHITE)
            textSize = 11f
            setPadding(12, 6, 12, 6)
        }
        val lp = WindowManager.LayoutParams(
            rect.width().coerceAtLeast(80),
            rect.height().coerceAtLeast(48),
            overlayType(),
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.START
            x = rect.left
            y = rect.top
        }
        boxView = tv
        wm.addView(tv, lp)
        mainHandler.postDelayed({
            boxView?.let { v -> if (v == tv) runCatching { wm.removeView(v) } }
        }, 900)
    }

    override fun onDestroy() {
        pillView?.let { runCatching { wm.removeView(it) } }
        boxView?.let { runCatching { wm.removeView(it) } }
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null
}
