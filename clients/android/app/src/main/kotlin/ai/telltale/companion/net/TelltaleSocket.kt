package ai.telltale.companion.net

import ai.telltale.companion.model.CueReport
import ai.telltale.companion.model.SessionRequest
import ai.telltale.companion.model.SessionResponse
import ai.telltale.companion.sync.ClockSync
import android.util.Base64
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.double
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.put
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import java.io.IOException
import java.util.concurrent.TimeUnit

class ConsentRefused(msg: String) : IOException(msg)

/**
 * One analysis session with the TELLTALE server.
 * Upstream: video frames and audio chunks, timestamped with the glasses clock.
 * Downstream: CueReports, plus pong replies used for clock sync.
 */
class TelltaleSocket(private val baseUrl: String) {
    private val json = Json { ignoreUnknownKeys = true }
    private val http = OkHttpClient.Builder().readTimeout(0, TimeUnit.MILLISECONDS).build()
    private var ws: WebSocket? = null
    var sessionId: String? = null; private set
    val clock = ClockSync()

    private val _reports = MutableSharedFlow<CueReport>(extraBufferCapacity = 64, onBufferOverflow = BufferOverflow.DROP_OLDEST)
    val reports: SharedFlow<CueReport> = _reports

    /** Blocking: call from Dispatchers.IO. Throws ConsentRefused for blocked contexts. */
    fun openSession(req: SessionRequest): String {
        val body = json.encodeToString(SessionRequest.serializer(), req).toRequestBody(JSON)
        http.newCall(Request.Builder().url("$baseUrl/v1/sessions").post(body).build()).execute().use { r ->
            if (r.code == 403) throw ConsentRefused(r.body?.string() ?: "refused")
            if (!r.isSuccessful) throw IOException("createSession HTTP ${r.code}")
            val id = json.decodeFromString(SessionResponse.serializer(), r.body!!.string()).sessionId
            sessionId = id
            return id
        }
    }

    fun connect() {
        val id = requireNotNull(sessionId) { "openSession first" }
        val url = baseUrl.replaceFirst("http", "ws") + "/v1/sessions/$id/stream"
        ws = http.newWebSocket(Request.Builder().url(url).build(), object : WebSocketListener() {
            override fun onMessage(webSocket: WebSocket, text: String) = handle(text)
            override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) { ws = null }
        })
    }

    private fun handle(text: String) {
        val obj = json.parseToJsonElement(text).jsonObject
        if (obj["kind"]?.jsonPrimitive?.content == "pong") {
            val t0 = obj["t0"]?.jsonPrimitive?.double ?: return
            val t1 = obj["t1"]!!.jsonPrimitive.double
            val t2 = obj["t2"]!!.jsonPrimitive.double
            clock.addExchange(t0, t1, t2, nowSeconds())
            return
        }
        _reports.tryEmit(json.decodeFromJsonElement(CueReport.serializer(), obj))
    }

    fun ping() {
        ws?.send(buildJsonObject { put("kind", "ping"); put("t", nowSeconds()); put("t0", nowSeconds()) }.toString())
    }

    fun sendVideo(tDevice: Double, bgr: ByteArray, w: Int, h: Int) = send("video", tDevice, bgr, w, h)

    fun sendAudio(tDevice: Double, pcmFloat32: ByteArray) = send("audio", tDevice, pcmFloat32, null, null)

    private fun send(kind: String, t: Double, bytes: ByteArray, w: Int?, h: Int?) {
        val msg = buildJsonObject {
            put("kind", kind); put("t", t)
            put("data", Base64.encodeToString(bytes, Base64.NO_WRAP))
            if (w != null) put("w", w)
            if (h != null) put("h", h)
        }
        ws?.send(msg.toString())
    }

    fun baselineDone() = post("/v1/sessions/$sessionId/baseline/done")

    /** Stops analysis immediately; the server discards buffered media. */
    fun withdrawConsent() {
        post("/v1/sessions/$sessionId/consent/withdraw")
        close()
    }

    fun close() { ws?.close(1000, "bye"); ws = null }

    private fun post(path: String) {
        http.newCall(Request.Builder().url(baseUrl + path).post(ByteArray(0).toRequestBody(null)).build()).execute().close()
    }

    companion object {
        private val JSON = "application/json".toMediaType()
        fun nowSeconds(): Double = System.nanoTime() / 1e9
    }
}
