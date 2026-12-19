//! NTP-style clock offset and drift estimation between a wearable and the host.
//!
//! Each exchange gives four timestamps: host send (t0), device receive (t1),
//! device reply (t2), host receive (t3). Exchanges with the lowest round-trip
//! time carry the least queueing noise, so the estimate uses only the best
//! quartile of the last N samples.

#[derive(Debug, Clone, Copy)]
struct Sample {
    rtt: f64,
    offset: f64,
    at: f64,
}

#[derive(Debug, Clone)]
pub struct ClockSync {
    capacity: usize,
    samples: Vec<Sample>,
    /// host = device + offset
    pub offset: f64,
    /// seconds of drift per second of host time
    pub drift: f64,
    t_ref: f64,
}

impl Default for ClockSync {
    fn default() -> Self {
        Self::new(16)
    }
}

impl ClockSync {
    pub fn new(capacity: usize) -> Self {
        Self { capacity: capacity.max(4), samples: Vec::new(), offset: 0.0, drift: 0.0, t_ref: 0.0 }
    }

    pub fn add_exchange(&mut self, t0: f64, t1: f64, t2: f64, t3: f64) {
        let rtt = (t3 - t0) - (t2 - t1);
        let offset = ((t0 - t1) + (t3 - t2)) / 2.0;
        if self.samples.len() == self.capacity {
            self.samples.remove(0);
        }
        self.samples.push(Sample { rtt, offset, at: t3 });

        let mut best = self.samples.clone();
        best.sort_by(|a, b| a.rtt.partial_cmp(&b.rtt).unwrap());
        best.truncate((best.len() / 4).max(1));

        let mut offs: Vec<f64> = best.iter().map(|s| s.offset).collect();
        offs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        self.offset = median_sorted(&offs);
        let ts: Vec<f64> = best.iter().map(|s| s.at).collect();
        self.t_ref = ts.iter().sum::<f64>() / ts.len() as f64;

        let span = ts.iter().cloned().fold(f64::MIN, f64::max) - ts.iter().cloned().fold(f64::MAX, f64::min);
        if best.len() >= 3 && span > 5.0 {
            self.drift = slope(&ts, &best.iter().map(|s| s.offset).collect::<Vec<_>>());
        }
    }

    pub fn to_host(&self, t_device: f64) -> f64 {
        let approx = t_device + self.offset;
        approx + self.drift * (approx - self.t_ref)
    }
}

fn median_sorted(v: &[f64]) -> f64 {
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

fn slope(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let num: f64 = x.iter().zip(y).map(|(a, b)| (a - mx) * (b - my)).sum();
    let den: f64 = x.iter().map(|a| (a - mx).powi(2)).sum();
    if den == 0.0 { 0.0 } else { num / den }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recovers_constant_offset_despite_jitter() {
        let mut cs = ClockSync::default();
        let true_off = 3.25;
        for k in 0..16 {
            let t0 = 100.0 + k as f64;
            let delay = 0.01 + 0.02 * (k % 3) as f64;
            let t1 = t0 - true_off + delay;
            let t2 = t1 + 0.001;
            let t3 = t2 + true_off + delay;
            cs.add_exchange(t0, t1, t2, t3);
        }
        assert!((cs.offset - true_off).abs() < 0.005, "offset {}", cs.offset);
    }

    #[test]
    fn tracks_linear_drift() {
        let mut cs = ClockSync::new(32);
        for k in 0..32 {
            let t0 = 1000.0 + 10.0 * k as f64;
            let off = 2.0 + 50e-6 * (t0 - 1000.0); // 50 ppm drift
            let t1 = t0 - off + 0.005;
            let t2 = t1 + 0.001;
            let t3 = t2 + off + 0.005;
            cs.add_exchange(t0, t1, t2, t3);
        }
        assert!((cs.drift - 50e-6).abs() < 10e-6, "drift {}", cs.drift);
    }
}
