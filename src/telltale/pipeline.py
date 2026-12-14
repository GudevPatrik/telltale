"""Real-time engine: device -> sync -> perception -> Astra -> fusion -> report -> HUD."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections import deque
from collections.abc import AsyncIterator

import numpy as np
import torch

from telltale.astra import AstraClient, OfflineAstra
from telltale.capture.sync import ClockSync, WindowAligner
from telltale.config import TelltaleConfig
from telltale.devices.base import DeviceAdapter
from telltale.fusion import CueFusionNet, confidence_label
from telltale.perception import (
    FaceFeatureExtractor,
    FaceFrame,
    GestureFeatureExtractor,
    SubjectBaseline,
    VoiceFeatureExtractor,
)
from telltale.safety import Guardrails
from telltale.schemas import CueReport, ModalityScore


class TelltaleEngine:
    def __init__(self, cfg: TelltaleConfig, device: DeviceAdapter, guardrails: Guardrails):
        self.cfg, self.device, self.guard = cfg, device, guardrails
        c = cfg.capture
        self.sync = ClockSync()
        self.aligner = WindowAligner(c.window_seconds, c.hop_seconds, c.audio_sample_rate)
        self.face = FaceFeatureExtractor(c.fps)
        self.voice = VoiceFeatureExtractor(c.audio_sample_rate)
        self.gesture = GestureFeatureExtractor(c.fps)
        self.baseline = {m: SubjectBaseline() for m in ("face", "voice", "gesture")}
        self.astra = AstraClient(cfg.astra) if cfg.astra.enabled else OfflineAstra()
        self.model = CueFusionNet(cfg.fusion.hidden, cfg.fusion.heads, cfg.fusion.layers,
                                  cfg.fusion.dropout)
        if cfg.fusion.checkpoint:
            # untrained model -> reports will be 'insufficient'
            with contextlib.suppress(FileNotFoundError):
                self.model.load_state_dict(torch.load(cfg.fusion.checkpoint, map_location="cpu"))
        self.model.eval()
        self.history: deque = deque(maxlen=16)
        self.calibrating = True

    async def _clock_loop(self) -> None:
        while True:
            t0 = time.monotonic()
            t1, t2 = await self.device.ping()
            self.sync.add_exchange(t0, t1, t2, time.monotonic())
            await asyncio.sleep(10)

    def end_calibration(self) -> None:
        """Call after the neutral baseline questions are done."""
        self.calibrating = False

    def _features(self, win: dict):
        fps = self.cfg.capture.fps
        lms = FaceFeatureExtractor.detect(win["frames"]) if win["frames"] else []
        poses = GestureFeatureExtractor.detect(win["frames"]) if win["frames"] else []
        f, fv = self.face.window_features([FaceFrame(i / fps, lm) for i, lm in enumerate(lms)])
        v, vv = self.voice.window_features(win["audio"])
        g, _ = self.gesture.window_features(poses)
        return f, v, g, fv, vv

    async def run(self) -> AsyncIterator[CueReport]:
        self.guard.check()
        await self.device.connect()
        clock = asyncio.create_task(self._clock_loop())
        try:
            async for pkt in self.device.stream():
                self.guard.check()  # consent can be withdrawn at any moment
                self.aligner.push(self.sync.stamp(pkt))
                for win in self.aligner.pop_ready():
                    f, v, g, fv, vv = await asyncio.to_thread(self._features, win)
                    if self.calibrating:
                        for m, x in zip(("face", "voice", "gesture"), (f, v, g), strict=True):
                            self.baseline[m].add(x)
                        continue
                    obs = await asyncio.to_thread(self.astra.observe, win["frames"], win["audio"],
                                                  self.cfg.capture.audio_sample_rate)
                    self.history.append((self.baseline["face"].transform(f),
                                         self.baseline["voice"].transform(v),
                                         self.baseline["gesture"].transform(g),
                                         obs.as_vector(), fv, vv))
                    report = self._score(win, obs)
                    shown = self.guard.filter(report)
                    if shown is not None:
                        await self.device.render(shown)
                        yield shown
        finally:
            clock.cancel()
            await self.device.close()

    @torch.no_grad()
    def _score(self, win: dict, obs) -> CueReport:  # noqa: ANN001
        H = list(self.history)
        batch = {
            "face": torch.tensor(np.stack([h[0] for h in H]))[None],
            "voice": torch.tensor(np.stack([h[1] for h in H]))[None],
            "gesture": torch.tensor(np.stack([h[2] for h in H]))[None],
            "astra": torch.tensor(np.stack([h[3] for h in H]))[None],
            "face_valid": torch.tensor([[h[4] for h in H]], dtype=torch.float32),
            "voice_valid": torch.tensor([[h[5] for h in H]], dtype=torch.float32),
            "mask": torch.ones(1, len(H), dtype=torch.bool),
        }
        self.model.train()
        self.model.p_mod = 0.0
        probs = np.array([self.model(batch)["prob"].item() for _ in range(12)])
        self.model.eval()
        out = self.model(batch)
        p, lo, hi = float(probs.mean()), *map(float, np.percentile(probs, [10, 90]))
        w = out["modality_weights"][0].numpy()
        validity = (H[-1][4] + H[-1][5]) / 2
        a = obs.as_vector()
        return CueReport(
            t_start=win["t_start"], t_end=win["t_end"], cue_score=p, ci_low=lo, ci_high=hi,
            confidence=confidence_label(lo, hi, validity),
            modalities=[
                ModalityScore(modality="face", score=float(a[0]), weight=float(w[0])),
                ModalityScore(modality="voice", score=float(a[1]), weight=float(w[1])),
                ModalityScore(modality="gesture", score=float(a[2]), weight=float(w[2])),
                ModalityScore(modality="language", score=float(a[3]), weight=float(w[3])),
            ],
            evidence=obs.cues,
            transcript=obs.transcript,
        )
