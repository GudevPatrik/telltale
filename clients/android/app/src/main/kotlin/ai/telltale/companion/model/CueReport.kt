package ai.telltale.companion.model

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

// Mirrors src/telltale/schemas.py on the server.

@Serializable
enum class Confidence { @SerialName("insufficient") INSUFFICIENT, @SerialName("low") LOW, @SerialName("moderate") MODERATE }

@Serializable
data class ModalityScore(val modality: String, val score: Double, val weight: Double)

@Serializable
data class CueReport(
    @SerialName("t_start") val tStart: Double,
    @SerialName("t_end") val tEnd: Double,
    @SerialName("cue_score") val cueScore: Double,
    @SerialName("ci_low") val ciLow: Double,
    @SerialName("ci_high") val ciHigh: Double,
    val confidence: Confidence,
    val modalities: List<ModalityScore>,
    val evidence: List<String> = emptyList(),
    val transcript: String = "",
    val disclaimer: String = "",
) {
    /** Reports the HUD is allowed to draw. "insufficient" is never shown. */
    val displayable: Boolean get() = confidence != Confidence.INSUFFICIENT

    fun modality(name: String): Double = modalities.firstOrNull { it.modality == name }?.score ?: 0.0
}

@Serializable
data class SessionRequest(
    val device: String,
    @SerialName("subject_alias") val subjectAlias: String,
    @SerialName("consent_method") val consentMethod: String = "in_app",
    val context: String = "research",
)

@Serializable
data class SessionResponse(@SerialName("session_id") val sessionId: String)
