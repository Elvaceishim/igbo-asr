package com.theelvace.igboasr

import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.RadialGradient
import android.graphics.Shader
import android.util.AttributeSet
import android.view.View
import kotlin.math.abs
import kotlin.math.min

/**
 * A soft radial "breathing" glow rendered behind the record button. Intensity (0..1) is driven
 * by live mic amplitude so the halo blooms with the speaker's voice, then eases back to rest.
 * Purely decorative: it gives the button depth and life without any literal 3-D skeuomorphism.
 */
class GlowView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null,
) : View(context, attrs) {

    private val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    private var target = 0f
    private var shown = 0f
    private val glowColor = 0xFF16A34A.toInt()

    fun setIntensity(value: Float) {
        target = value.coerceIn(0f, 1f)
        postInvalidateOnAnimation()
    }

    override fun onDraw(canvas: Canvas) {
        // Ease toward the target so the glow breathes instead of flickering frame to frame.
        shown += (target - shown) * 0.22f
        val cx = width / 2f
        val cy = height / 2f
        val maxR = min(cx, cy)
        val radius = maxR * (0.55f + 0.45f * shown)
        val alpha = (28 + 165 * shown).toInt().coerceIn(0, 255)
        val core = (glowColor and 0x00FFFFFF) or (alpha shl 24)
        paint.shader = RadialGradient(
            cx, cy, radius,
            intArrayOf(core, glowColor and 0x00FFFFFF),
            floatArrayOf(0f, 1f),
            Shader.TileMode.CLAMP,
        )
        canvas.drawCircle(cx, cy, radius, paint)
        if (abs(target - shown) > 0.01f) postInvalidateOnAnimation()
    }
}
