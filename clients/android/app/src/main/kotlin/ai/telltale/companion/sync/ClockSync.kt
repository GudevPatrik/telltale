package ai.telltale.companion.sync

/**
 * NTP-style offset + drift estimate between this phone and the TELLTALE host.
 * Same algorithm as edge/src/clock.rs and src/telltale/capture/sync.py:
 * keep the last N exchanges, trust only the lowest-RTT quartile.
 */
class ClockSync(private val capacity: Int = 16) {
    private data class Sample(val rtt: Double, val offset: Double, val at: Double)

    private val samples = ArrayDeque<Sample>()
    var offset = 0.0; private set
    var drift = 0.0; private set
    private var tRef = 0.0

    @Synchronized
    fun addExchange(t0: Double, t1: Double, t2: Double, t3: Double) {
        val rtt = (t3 - t0) - (t2 - t1)
        val off = ((t0 - t1) + (t3 - t2)) / 2.0
        if (samples.size == capacity) samples.removeFirst()
        samples.addLast(Sample(rtt, off, t3))

        val best = samples.sortedBy { it.rtt }.take(maxOf(1, samples.size / 4))
        val offs = best.map { it.offset }.sorted()
        offset = if (offs.size % 2 == 1) offs[offs.size / 2] else (offs[offs.size / 2 - 1] + offs[offs.size / 2]) / 2
        val ts = best.map { it.at }
        tRef = ts.average()
        if (best.size >= 3 && (ts.max() - ts.min()) > 5.0) drift = slope(ts, best.map { it.offset })
    }

    fun toHost(tDevice: Double): Double {
        val approx = tDevice + offset
        return approx + drift * (approx - tRef)
    }

    private fun slope(x: List<Double>, y: List<Double>): Double {
        val mx = x.average(); val my = y.average()
        val num = x.indices.sumOf { (x[it] - mx) * (y[it] - my) }
        val den = x.sumOf { (it - mx) * (it - mx) }
        return if (den == 0.0) 0.0 else num / den
    }
}
