//! Cheap prosody features that run on a phone CPU in well under a millisecond
//! per 4 s window: energy, pause structure and an autocorrelation pitch track.
//! The full pYIN feature set stays in Python; this subset is what the edge
//! device needs to decide whether a window is worth sending upstream.

#[derive(Debug, Clone, PartialEq)]
pub struct ProsodyFeatures {
    pub rms_mean: f32,
    pub rms_std: f32,
    pub pause_ratio: f32,
    pub mean_pause_s: f32,
    pub f0_mean_hz: f32,
    pub f0_std_hz: f32,
    pub voiced_ratio: f32,
}

const FRAME: usize = 512;
const HOP: usize = 256;

pub fn prosody_features(audio: &[f32], sr: u32) -> ProsodyFeatures {
    let frames: Vec<&[f32]> = (0..audio.len().saturating_sub(FRAME)).step_by(HOP).map(|i| &audio[i..i + FRAME]).collect();
    if frames.is_empty() {
        return ProsodyFeatures { rms_mean: 0.0, rms_std: 0.0, pause_ratio: 1.0, mean_pause_s: 0.0, f0_mean_hz: 0.0, f0_std_hz: 0.0, voiced_ratio: 0.0 };
    }

    let rms: Vec<f32> = frames.iter().map(|f| (f.iter().map(|x| x * x).sum::<f32>() / FRAME as f32).sqrt()).collect();
    let peak = rms.iter().cloned().fold(0.0f32, f32::max);
    let silent: Vec<bool> = rms.iter().map(|r| *r < 0.1 * peak + 1e-9).collect();

    let hop_s = HOP as f32 / sr as f32;
    let mut pauses = Vec::new();
    let mut run = 0usize;
    for s in &silent {
        if *s {
            run += 1;
        } else if run > 0 {
            pauses.push(run as f32 * hop_s);
            run = 0;
        }
    }
    if run > 0 {
        pauses.push(run as f32 * hop_s);
    }
    let long_pauses: Vec<f32> = pauses.into_iter().filter(|p| *p >= 0.2).collect();

    let f0: Vec<f32> = frames.iter().zip(&silent).filter(|(_, s)| !**s).filter_map(|(f, _)| pitch_autocorr(f, sr, 65.0, 400.0)).collect();

    ProsodyFeatures {
        rms_mean: mean(&rms),
        rms_std: std(&rms),
        pause_ratio: silent.iter().filter(|s| **s).count() as f32 / silent.len() as f32,
        mean_pause_s: if long_pauses.is_empty() { 0.0 } else { mean(&long_pauses) },
        f0_mean_hz: mean(&f0),
        f0_std_hz: std(&f0),
        voiced_ratio: f0.len() as f32 / frames.len() as f32,
    }
}

fn pitch_autocorr(frame: &[f32], sr: u32, fmin: f32, fmax: f32) -> Option<f32> {
    let lag_min = (sr as f32 / fmax) as usize;
    let lag_max = ((sr as f32 / fmin) as usize).min(frame.len() - 1);
    let energy: f32 = frame.iter().map(|x| x * x).sum();
    if energy <= 1e-8 {
        return None;
    }
    let (mut best_lag, mut best) = (0usize, 0.0f32);
    for lag in lag_min..=lag_max {
        let r: f32 = frame[..frame.len() - lag].iter().zip(&frame[lag..]).map(|(a, b)| a * b).sum();
        if r > best {
            best = r;
            best_lag = lag;
        }
    }
    if best_lag == 0 || best / energy < 0.3 {
        None
    } else {
        Some(sr as f32 / best_lag as f32)
    }
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() { 0.0 } else { v.iter().sum::<f32>() / v.len() as f32 }
}

fn std(v: &[f32]) -> f32 {
    if v.len() < 2 {
        return 0.0;
    }
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f32, secs: f32, sr: u32) -> Vec<f32> {
        (0..(secs * sr as f32) as usize).map(|i| (2.0 * std::f32::consts::PI * hz * i as f32 / sr as f32).sin() * 0.5).collect()
    }

    #[test]
    fn finds_pitch_of_a_tone() {
        let f = prosody_features(&tone(150.0, 1.0, 16_000), 16_000);
        assert!((f.f0_mean_hz - 150.0).abs() < 5.0, "f0 {}", f.f0_mean_hz);
        assert!(f.voiced_ratio > 0.9);
    }

    #[test]
    fn measures_a_pause() {
        let sr = 16_000;
        let mut a = tone(200.0, 1.0, sr);
        a.extend(vec![0.0; sr as usize / 2]);
        a.extend(tone(200.0, 1.0, sr));
        let f = prosody_features(&a, sr);
        assert!((f.mean_pause_s - 0.5).abs() < 0.08, "pause {}", f.mean_pause_s);
        assert!(f.pause_ratio > 0.15 && f.pause_ratio < 0.25);
    }
}
