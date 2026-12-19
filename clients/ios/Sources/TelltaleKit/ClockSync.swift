import Foundation

/// NTP-style offset + drift estimate between this device and the TELLTALE host.
/// Same algorithm as edge/src/clock.rs: keep the last N exchanges and trust
/// only the lowest-RTT quartile.
public struct ClockSync: Sendable {
    private struct Sample: Sendable { let rtt: Double; let offset: Double; let at: Double }

    private let capacity: Int
    private var samples: [Sample] = []
    public private(set) var offset: Double = 0
    public private(set) var drift: Double = 0
    private var tRef: Double = 0

    public init(capacity: Int = 16) { self.capacity = max(4, capacity) }

    public mutating func addExchange(t0: Double, t1: Double, t2: Double, t3: Double) {
        let rtt = (t3 - t0) - (t2 - t1)
        let off = ((t0 - t1) + (t3 - t2)) / 2
        if samples.count == capacity { samples.removeFirst() }
        samples.append(Sample(rtt: rtt, offset: off, at: t3))

        let best = Array(samples.sorted { $0.rtt < $1.rtt }.prefix(max(1, samples.count / 4)))
        let offs = best.map(\.offset).sorted()
        offset = offs.count % 2 == 1 ? offs[offs.count / 2] : (offs[offs.count / 2 - 1] + offs[offs.count / 2]) / 2
        let ts = best.map(\.at)
        tRef = ts.reduce(0, +) / Double(ts.count)
        if best.count >= 3, let lo = ts.min(), let hi = ts.max(), hi - lo > 5 {
            drift = Self.slope(ts, best.map(\.offset))
        }
    }

    public func toHost(_ tDevice: Double) -> Double {
        let approx = tDevice + offset
        return approx + drift * (approx - tRef)
    }

    private static func slope(_ x: [Double], _ y: [Double]) -> Double {
        let mx = x.reduce(0, +) / Double(x.count), my = y.reduce(0, +) / Double(y.count)
        let num = zip(x, y).reduce(0) { $0 + ($1.0 - mx) * ($1.1 - my) }
        let den = x.reduce(0) { $0 + ($1 - mx) * ($1 - mx) }
        return den == 0 ? 0 : num / den
    }
}
