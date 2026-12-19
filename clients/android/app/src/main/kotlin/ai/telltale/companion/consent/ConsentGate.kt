package ai.telltale.companion.consent

/**
 * Client-side mirror of src/telltale/safety. The server enforces the same
 * rules; checking here too means we never even open the camera for a
 * session that would be refused.
 */
object ConsentGate {
    val BLOCKED_CONTEXTS = setOf("employment", "education", "law_enforcement", "border_control")

    sealed class Decision {
        data object Allowed : Decision()
        data class Refused(val reason: String) : Decision()
    }

    fun check(subjectAlias: String, context: String, personConfirmed: Boolean, indicatorOn: Boolean): Decision = when {
        subjectAlias.isBlank() -> Decision.Refused("Enter an alias for the person being analysed.")
        context in BLOCKED_CONTEXTS -> Decision.Refused("TELLTALE cannot be used for $context decisions.")
        !personConfirmed -> Decision.Refused("The other person has to confirm consent on this screen.")
        !indicatorOn -> Decision.Refused("The recording light on the glasses must stay on.")
        else -> Decision.Allowed
    }
}
