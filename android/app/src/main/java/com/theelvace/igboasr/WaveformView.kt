package com.theelvace.igboasr

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RectF
import android.util.AttributeSet
import android.view.View

/**
 * A live audio waveform: a scrolling row of symmetric rounded bars whose heights track
 * recent microphone amplitude. Newest sample is on the right; idle state is a subtle flat
 * line. Fed from the recording thread via [push]; cleared with [reset].
 */
class WaveformView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val barCount = 44
    private val levels = FloatArray(barCount)
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = 0xFF16A34A.toInt() }

    fun push(level: Float) {
        System.arraycopy(levels, 1, levels, 0, barCount - 1)
        levels[barCount - 1] = level.coerceIn(0f, 1f)
        postInvalidateOnAnimation()
    }

    fun reset() {
        for (i in levels.indices) levels[i] = 0f
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        val h = height.toFloat()
        val cy = h / 2f
        val slot = width.toFloat() / barCount
        val barW = slot * 0.42f
        val minH = h * 0.08f
        val r = barW / 2f
        for (i in 0 until barCount) {
            val lvl = levels[i]
            val barH = minH + lvl * (h - minH)
            val cx = i * slot + slot / 2f
            paint.alpha = (70f + lvl * 185f).toInt().coerceIn(50, 255)
            canvas.drawRoundRect(cx - barW / 2f, cy - barH / 2f, cx + barW / 2f, cy + barH / 2f, r, r, paint)
        }
    }
}
