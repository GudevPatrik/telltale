package ai.telltale.companion

import ai.telltale.companion.consent.ConsentGate
import ai.telltale.companion.sync.ClockSync
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class ClockSyncTest {
    @Test
    fun recoversOffsetDespiteJitter() {
        val cs = ClockSync()
        val trueOff = 3.25
        for (k in 0 until 16) {
            val t0 = 100.0 + k
            val delay = 0.01 + 0.02 * (k % 3)
            val t1 = t0 - trueOff + delay
            val t2 = t1 + 0.001
            val t3 = t2 + trueOff + delay
            cs.addExchange(t0, t1, t2, t3)
        }
        assertEquals(trueOff, cs.offset, 0.005)
    }

    @Test
    fun blockedContextsAreRefused() {
        val d = ConsentGate.check("p1", "employment", personConfirmed = true, indicatorOn = true)
        assertTrue(d is ConsentGate.Decision.Refused)
        assertTrue(ConsentGate.check("p1", "research", true, true) is ConsentGate.Decision.Allowed)
    }
}
