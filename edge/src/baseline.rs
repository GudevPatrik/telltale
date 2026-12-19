//! Per-person robust baseline (median / MAD z-score), matching
//! `telltale.perception.baseline.SubjectBaseline`.

#[derive(Debug, Clone, Default)]
pub struct RobustBaseline {
    min_windows: usize,
    buf: Vec<Vec<f32>>,
    median: Option<Vec<f32>>,
    mad: Option<Vec<f32>>,
}

impl RobustBaseline {
    pub fn new(min_windows: usize) -> Self {
        Self { min_windows, ..Default::default() }
    }

    pub fn ready(&self) -> bool {
        self.median.is_some()
    }

    pub fn add(&mut self, x: &[f32]) {
        self.buf.push(x.to_vec());
        if self.buf.len() < self.min_windows {
            return;
        }
        let d = x.len();
        let mut med = vec![0.0; d];
        let mut mad = vec![0.0; d];
        for j in 0..d {
            let mut col: Vec<f32> = self.buf.iter().map(|r| r[j]).collect();
            med[j] = median(&mut col);
            let mut dev: Vec<f32> = self.buf.iter().map(|r| (r[j] - med[j]).abs()).collect();
            mad[j] = median(&mut dev) * 1.4826 + 1e-6;
        }
        self.median = Some(med);
        self.mad = Some(mad);
    }

    pub fn transform(&self, x: &[f32]) -> Vec<f32> {
        match (&self.median, &self.mad) {
            (Some(m), Some(s)) => x.iter().zip(m).zip(s).map(|((v, m), s)| ((v - m) / s).clamp(-6.0, 6.0)).collect(),
            _ => vec![0.0; x.len()],
        }
    }
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_at_baseline_and_signed_deviation() {
        let mut b = RobustBaseline::new(5);
        for k in 0..6 {
            b.add(&[1.0 + 0.01 * k as f32, 10.0]);
        }
        assert!(b.ready());
        let z = b.transform(&[1.025, 10.0]);
        assert!(z[0].abs() < 1.0 && z[1].abs() < 1e-3);
        assert!(b.transform(&[2.0, 10.0])[0] > 5.0);
    }
}
