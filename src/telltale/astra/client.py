"""Thin client around the OpenAI Responses API for GPT-6.3 Astra.

GPT-6.3 Astra (released 11 Dec 2026) is the first Astra-family model with
native audio + video understanding. We send each analysis window as a short
set of sampled frames plus the audio track and request a strict JSON object.

The exact content-part names for native video input may evolve; the
`_build_input` method is the single place to adapt if OpenAI's API changes.
"""

from __future__ import annotations

import base64
import io
import json
import os
import time

import numpy as np

from telltale.astra.prompts import OBSERVATION_SCHEMA, SYSTEM_PROMPT
from telltale.config import AstraConfig
from telltale.schemas import AstraObservation


def _jpeg_b64(frame_bgr: np.ndarray, max_side: int = 512) -> str:
    import cv2

    h, w = frame_bgr.shape[:2]
    s = max_side / max(h, w)
    if s < 1:
        frame_bgr = cv2.resize(frame_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
    assert ok
    return base64.b64encode(buf.tobytes()).decode()


def _wav_b64(audio: np.ndarray, sr: int) -> str:
    import soundfile as sf

    bio = io.BytesIO()
    sf.write(bio, audio.astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return base64.b64encode(bio.getvalue()).decode()


class AstraClient:
    def __init__(self, cfg: AstraConfig):
        from openai import OpenAI

        self.cfg = cfg
        key = os.getenv(cfg.api_key_env)
        if not key:
            raise RuntimeError(f"Set {cfg.api_key_env} to use GPT-6.3 Astra")
        self.client = OpenAI(api_key=key, timeout=cfg.timeout_s)

    def _build_input(
        self, frames: list[np.ndarray], audio: np.ndarray | None, sr: int, baseline: str | None
    ) -> list[dict]:
        idx = np.linspace(0, len(frames) - 1, num=min(self.cfg.frames_per_window, len(frames)))
        content: list[dict] = [
            {
                "type": "input_text",
                "text": f"BASELINE: {baseline or 'not available'}\nAnalyse the following clip.",
            }
        ]
        for i in idx.astype(int):
            content.append(
                {
                    "type": "input_image",
                    "image_url": f"data:image/jpeg;base64,{_jpeg_b64(frames[i])}",
                    "detail": "low",
                }
            )
        if audio is not None and self.cfg.send_audio:
            content.append(
                {"type": "input_audio", "input_audio": {"data": _wav_b64(audio, sr), "format": "wav"}}
            )
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]

    def observe(
        self,
        frames: list[np.ndarray],
        audio: np.ndarray | None,
        sr: int,
        baseline: str | None = None,
        retries: int = 2,
    ) -> AstraObservation:
        payload = self._build_input(frames, audio, sr, baseline)
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            try:
                resp = self.client.responses.create(
                    model=self.cfg.model,
                    input=payload,
                    temperature=self.cfg.temperature,
                    service_tier="priority" if self.cfg.mode == "fast" else "auto",
                    text={"format": {"type": "json_schema", **OBSERVATION_SCHEMA}},
                )
                return AstraObservation.model_validate(json.loads(resp.output_text))
            except Exception as e:  # noqa: BLE001 (network and schema errors are retried)
                last_err = e
                time.sleep(0.5 * 2**attempt)
        raise RuntimeError(f"Astra observation failed: {last_err}")


class OfflineAstra:
    """Drop-in stub used in tests and when `astra.enabled = false`."""

    def observe(self, frames, audio, sr, baseline=None, retries=0) -> AstraObservation:  # noqa: ANN001
        return AstraObservation(rationale="offline mode: Astra disabled")
