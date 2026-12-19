package ai.telltale.companion

import ai.telltale.companion.capture.GlassesSource
import ai.telltale.companion.net.TelltaleSocket
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch

/**
 * Glasses -> phone -> server bridge. Pings the server every 10 s for clock
 * sync and stops everything the moment the recording indicator goes off.
 * Run it from a foreground service in production so it survives screen-off.
 */
class Bridge(private val scope: CoroutineScope) {
    private var socket: TelltaleSocket? = null
    private var source: GlassesSource? = null
    private var pinger: Job? = null

    fun start(socket: TelltaleSocket, source: GlassesSource) {
        this.socket = socket
        this.source = source
        socket.connect()
        source.start(
            onVideo = { t, bgr, w, h -> socket.sendVideo(t, bgr, w, h) },
            onAudio = { t, pcm -> socket.sendAudio(t, pcm) },
        )
        pinger = scope.launch(Dispatchers.IO) {
            while (isActive) {
                socket.ping()
                if (!source.recordingIndicatorOn) {
                    stop(withdraw = true)
                    break
                }
                delay(10_000)
            }
        }
    }

    fun stop(withdraw: Boolean = false) {
        pinger?.cancel()
        source?.stop()
        val s = socket ?: return
        scope.launch(Dispatchers.IO) { if (withdraw) s.withdrawConsent() else s.close() }
    }
}
