"""Paralinguistic (prosodic) features: what the voice does, not what it says."""

from __future__ import annotations

import numpy as np

VOICE_FEATURES = [
    "f0_mean_semitones",
    "f0_std_semitones",
    "f0_range_semitones",
    "jitter_local",
    "shimmer_local",
    "rms_energy_mean",
    "rms_energy_std",
    "pause_ratio",
    "mean_pause_s",
    "speech_rate_onsets_per_s",
    "response_latency_s",
    "spectral_tilt",
]


class VoiceFeatureExtractor:
    def __init__(self, sr: int = 16_000, fmin: float = 65.0, fmax: float = 400.0):
        self.sr = sr
        self.fmin, self.fmax = fmin, fmax

    def window_features(
        self, audio: np.ndarray, question_end_offset_s: float | None = None
    ) -> tuple[np.ndarray, float]:
        import librosa

        n = len(FEATURES := VOICE_FEATURES)
        if audio.size < self.sr * 0.5:
            return np.zeros(n, np.float32), 0.0

        audio = audio.astype(np.float32)
        f0, voiced, _ = librosa.pyin(audio, fmin=self.fmin, fmax=self.fmax, sr=self.sr)
        voiced = np.nan_to_num(voiced).astype(bool)
        validity = float(voiced.mean())
        f0v = f0[voiced]
        if f0v.size < 5:
            return np.zeros(n, np.float32), validity

        st = 12 * np.log2(f0v / 100.0)
        periods = 1.0 / f0v
        jitter = float(np.mean(np.abs(np.diff(periods))) / np.mean(periods))

        rms = librosa.feature.rms(y=audio)[0]
        frame_peaks = rms[: len(voiced)][voiced[: len(rms)]] if len(rms) else rms
        shimmer = (
            float(np.mean(np.abs(np.diff(frame_peaks))) / (np.mean(frame_peaks) + 1e-9))
            if frame_peaks.size > 2
            else 0.0
        )

        silent = rms < (0.1 * rms.max() + 1e-9)
        hop_s = 512 / self.sr
        pauses = _runs(silent)
        pause_lens = [r * hop_s for r in pauses if r * hop_s >= 0.2]
        onsets = librosa.onset.onset_detect(y=audio, sr=self.sr, units="time")
        duration = audio.size / self.sr

        latency = 0.0
        if question_end_offset_s is not None:
            speaking = np.where(~silent)[0]
            if speaking.size:
                latency = max(0.0, speaking[0] * hop_s - question_end_offset_s)

        spec = np.abs(librosa.stft(audio))
        freqs = librosa.fft_frequencies(sr=self.sr)
        low = spec[freqs < 1000].mean()
        high = spec[(freqs >= 1000) & (freqs < 4000)].mean()
        tilt = float(20 * np.log10((high + 1e-9) / (low + 1e-9)))

        feats = np.array(
            [
                st.mean(),
                st.std(),
                np.ptp(st),
                jitter,
                shimmer,
                rms.mean(),
                rms.std(),
                float(silent.mean()),
                float(np.mean(pause_lens)) if pause_lens else 0.0,
                len(onsets) / duration,
                latency,
                tilt,
            ],
            dtype=np.float32,
        )
        assert feats.size == len(FEATURES)
        return feats, validity


def _runs(mask: np.ndarray) -> list[int]:
    runs, n = [], 0
    for m in mask:
        if m:
            n += 1
        elif n:
            runs.append(n)
            n = 0
    if n:
        runs.append(n)
    return runs
