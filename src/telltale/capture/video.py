"""File and live capture helpers (OpenCV for video, ffmpeg for audio)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np


def read_video_with_audio(path: str | Path, fps: int, sr: int):
    import cv2

    cap = cv2.VideoCapture(str(path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or fps
    step = max(1, round(src_fps / fps))
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    cap.release()
    audio = read_audio(path, sr)
    return frames, src_fps / step, audio, sr


def read_audio(path: str | Path, sr: int) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()
