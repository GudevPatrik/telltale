package ai.telltale.companion.capture

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.concurrent.thread

/** Where frames and audio come from. Every source timestamps with its own clock. */
interface GlassesSource {
    val key: String
    /** True while the outward-facing privacy LED is on (or the device has none). */
    val recordingIndicatorOn: Boolean
    fun start(onVideo: (tDevice: Double, bgr: ByteArray, w: Int, h: Int) -> Unit, onAudio: (tDevice: Double, pcm: ByteArray) -> Unit)
    fun stop()
}

/**
 * Phone camera + mic. Used for baseline sessions and as the reference path.
 * Vendor glasses (Ray-Ban Meta, Android XR, Vuzix) plug in by implementing
 * GlassesSource with their own SDK and the same callbacks.
 */
class PhoneCameraSource(
    private val context: android.content.Context,
    private val owner: LifecycleOwner,
    private val fps: Int = 15,
    private val sampleRate: Int = 16_000,
) : GlassesSource {
    override val key = "phone_bridge"
    override val recordingIndicatorOn = true
    @Volatile private var running = false
    private var audio: AudioRecord? = null
    private var lastFrameNs = 0L

    @SuppressLint("MissingPermission")
    override fun start(
        onVideo: (Double, ByteArray, Int, Int) -> Unit,
        onAudio: (Double, ByteArray) -> Unit,
    ) {
        running = true
        val providerFuture = ProcessCameraProvider.getInstance(context)
        providerFuture.addListener({
            val analysis = ImageAnalysis.Builder()
                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
                .build()
            analysis.setAnalyzer(ContextCompat.getMainExecutor(context)) { img ->
                val now = System.nanoTime()
                if (now - lastFrameNs >= 1_000_000_000L / fps) {
                    lastFrameNs = now
                    onVideo(now / 1e9, rgbaToBgr(img), img.width, img.height)
                }
                img.close()
            }
            providerFuture.get().bindToLifecycle(owner, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
        }, ContextCompat.getMainExecutor(context))

        val chunk = sampleRate / 10
        val rec = AudioRecord(
            MediaRecorder.AudioSource.VOICE_RECOGNITION, sampleRate,
            AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT,
            maxOf(AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_FLOAT), chunk * 4 * 2),
        )
        audio = rec
        rec.startRecording()
        thread(name = "telltale-audio") {
            val buf = FloatArray(chunk)
            while (running) {
                val n = rec.read(buf, 0, chunk, AudioRecord.READ_BLOCKING)
                if (n <= 0) continue
                val t = System.nanoTime() / 1e9 - n.toDouble() / sampleRate
                val bb = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN)
                for (i in 0 until n) bb.putFloat(buf[i])
                onAudio(t, bb.array())
            }
        }
    }

    override fun stop() {
        running = false
        audio?.stop(); audio?.release(); audio = null
        ProcessCameraProvider.getInstance(context).get().unbindAll()
    }

    private fun rgbaToBgr(img: ImageProxy): ByteArray {
        val plane = img.planes[0]
        val src = plane.buffer
        val out = ByteArray(img.width * img.height * 3)
        var o = 0
        for (y in 0 until img.height) {
            var p = y * plane.rowStride
            for (x in 0 until img.width) {
                val r = src.get(p); val g = src.get(p + 1); val b = src.get(p + 2)
                out[o++] = b; out[o++] = g; out[o++] = r
                p += plane.pixelStride
            }
        }
        return out
    }
}
