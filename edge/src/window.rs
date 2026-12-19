//! Jitter buffer that releases time-aligned audio/video windows.
//!
//! A window [t, t + win) is released when both streams have covered it, or
//! when it is older than `max_wait` seconds. A late stream is reported as
//! incomplete, never interpolated: the fusion model is trained to handle
//! missing modalities, it is not trained to handle invented ones.

use std::collections::VecDeque;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PacketKind {
    Video,
    Audio,
}

#[derive(Debug, Clone)]
pub struct Packet {
    pub kind: PacketKind,
    /// host-clock timestamp (already passed through ClockSync)
    pub t: f64,
    /// video: opaque frame id; audio: mono f32 samples
    pub frame_id: u64,
    pub samples: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct Window {
    pub t_start: f64,
    pub t_end: f64,
    pub frame_ids: Vec<u64>,
    pub audio: Vec<f32>,
    pub video_complete: bool,
    pub audio_complete: bool,
}

pub struct WindowAligner {
    win: f64,
    hop: f64,
    sr: u32,
    max_wait: f64,
    video: VecDeque<(f64, u64)>,
    audio: VecDeque<(f64, Vec<f32>)>,
    next_start: Option<f64>,
}

impl WindowAligner {
    pub fn new(win: f64, hop: f64, sr: u32, max_wait: f64) -> Self {
        Self { win, hop, sr, max_wait, video: VecDeque::new(), audio: VecDeque::new(), next_start: None }
    }

    pub fn push(&mut self, p: Packet) {
        match p.kind {
            PacketKind::Video => {
                let pos = self.video.partition_point(|(t, _)| *t <= p.t);
                self.video.insert(pos, (p.t, p.frame_id));
            }
            PacketKind::Audio => {
                let pos = self.audio.partition_point(|(t, _)| *t <= p.t);
                self.audio.insert(pos, (p.t, p.samples));
            }
        }
        if self.next_start.is_none() {
            self.next_start = Some(p.t);
        }
    }

    fn audio_end(&self) -> f64 {
        self.audio.back().map(|(t, s)| t + s.len() as f64 / self.sr as f64).unwrap_or(f64::NEG_INFINITY)
    }

    pub fn pop_ready(&mut self, now: f64) -> Vec<Window> {
        let mut out = Vec::new();
        while let Some(a) = self.next_start {
            let b = a + self.win;
            let v_ok = self.video.back().map(|(t, _)| *t >= b).unwrap_or(false);
            let a_ok = self.audio_end() >= b;
            let timed_out = now - b > self.max_wait;
            if !((v_ok && a_ok) || timed_out) {
                break;
            }
            let frame_ids = self.video.iter().filter(|(t, _)| *t >= a && *t < b).map(|(_, id)| *id).collect();
            out.push(Window {
                t_start: a,
                t_end: b,
                frame_ids,
                audio: self.slice_audio(a, b),
                video_complete: v_ok,
                audio_complete: a_ok,
            });
            self.next_start = Some(a + self.hop);
            self.gc(a + self.hop);
        }
        out
    }

    fn slice_audio(&self, a: f64, b: f64) -> Vec<f32> {
        let n = ((b - a) * self.sr as f64).round() as usize;
        let mut buf = vec![0.0f32; n];
        for (t, chunk) in &self.audio {
            let start = ((t - a) * self.sr as f64).round() as i64;
            for (i, s) in chunk.iter().enumerate() {
                let j = start + i as i64;
                if j >= 0 && (j as usize) < n {
                    buf[j as usize] = *s;
                }
            }
        }
        buf
    }

    fn gc(&mut self, t: f64) {
        while self.video.front().map(|(ts, _)| *ts < t - 1.0).unwrap_or(false) {
            self.video.pop_front();
        }
        let sr = self.sr as f64;
        while self.audio.front().map(|(ts, s)| ts + s.len() as f64 / sr < t - 1.0).unwrap_or(false) {
            self.audio.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed(al: &mut WindowAligner, seconds: f64, fps: f64, sr: u32) {
        let frames = (seconds * fps) as u64;
        for i in 0..frames {
            al.push(Packet { kind: PacketKind::Video, t: i as f64 / fps, frame_id: i, samples: vec![] });
        }
        let chunks = (seconds * 10.0) as usize;
        for k in 0..chunks {
            al.push(Packet { kind: PacketKind::Audio, t: k as f64 * 0.1, frame_id: 0, samples: vec![1.0; (sr / 10) as usize] });
        }
    }

    #[test]
    fn emits_aligned_windows() {
        let sr = 16_000;
        let mut al = WindowAligner::new(2.0, 1.0, sr, 0.6);
        feed(&mut al, 4.0, 10.0, sr);
        let w = al.pop_ready(0.0);
        assert!(w.len() >= 2);
        for win in &w {
            assert_eq!(win.audio.len(), 2 * sr as usize);
            assert!((18..=21).contains(&win.frame_ids.len()), "frames {}", win.frame_ids.len());
            assert!(win.video_complete && win.audio_complete);
        }
    }

    #[test]
    fn late_audio_is_marked_incomplete_not_invented() {
        let sr = 16_000;
        let mut al = WindowAligner::new(2.0, 1.0, sr, 0.5);
        for i in 0..40u64 {
            al.push(Packet { kind: PacketKind::Video, t: i as f64 / 10.0, frame_id: i, samples: vec![] });
        }
        let w = al.pop_ready(10.0); // long after, audio never arrived
        assert!(!w.is_empty());
        assert!(!w[0].audio_complete);
        assert!(w[0].audio.iter().all(|s| *s == 0.0));
    }
}
