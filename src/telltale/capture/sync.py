"""Clock synchronisation and A/V alignment across devices.

Smart glasses, the companion phone and the inference host each have their own
clock. Audio and video can drift by 50-300 ms over a session, which is enough to
misattribute a lip press to the wrong word. TELLTALE therefore:

1. Estimates the device->host clock offset with an NTP-style 4-timestamp
   exchange over the control channel, keeping the sample with the lowest RTT
   (Cristian / NTP min-filter). Re-estimated every 10 s to track drift.
2. Restamps every media packet into host time.
3. Buffers packets in a jitter buffer and releases *aligned* windows only once
   both audio and video covering [t, t+win] have arrived (or a timeout hits,
   in which case the missing modality is marked invalid, not faked).
"""

from __future__ import annotations

import bisect
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Literal

import numpy as np


@dataclass
class MediaPacket:
    kind: Literal["video", "audio", "imu"]
    t_device: float  # seconds, device clock
    data: np.ndarray
    t_host: float = 0.0  # filled by ClockSync


@dataclass
class ClockSync:
    window: int = 16
    samples: deque = field(default_factory=lambda: deque(maxlen=16))
    offset: float = 0.0  # host = device + offset
    drift: float = 0.0  # seconds per second
    _t_ref: float = 0.0

    def add_exchange(self, t0_host: float, t1_dev: float, t2_dev: float, t3_host: float) -> None:
        """t0: host send, t1: device receive, t2: device reply, t3: host receive."""
        rtt = (t3_host - t0_host) - (t2_dev - t1_dev)
        off = ((t0_host - t1_dev) + (t3_host - t2_dev)) / 2
        self.samples.append((rtt, off, t3_host))
        best = sorted(self.samples)[: max(1, len(self.samples) // 4)]  # lowest-RTT quartile
        offs = np.array([o for _, o, _ in best])
        ts = np.array([t for *_, t in best])
        new_off = float(np.median(offs))
        if len(best) >= 3 and np.ptp(ts) > 5:
            self.drift = float(np.polyfit(ts, offs, 1)[0])
        self.offset, self._t_ref = new_off, float(ts.mean())

    def to_host(self, t_device: float) -> float:
        approx_host = t_device + self.offset
        return approx_host + self.drift * (approx_host - self._t_ref)

    def stamp(self, pkt: MediaPacket) -> MediaPacket:
        pkt.t_host = self.to_host(pkt.t_device)
        return pkt


class WindowAligner:
    """Jitter buffer that emits time-aligned (frames, audio) windows."""

    def __init__(self, win: float, hop: float, sr: int, max_wait: float = 0.6):
        self.win, self.hop, self.sr, self.max_wait = win, hop, sr, max_wait
        self.video_t: list[float] = []
        self.video: list[np.ndarray] = []
        self.audio_chunks: list[tuple[float, np.ndarray]] = []
        self.next_start: float | None = None

    def push(self, pkt: MediaPacket) -> None:
        if pkt.kind == "video":
            i = bisect.bisect(self.video_t, pkt.t_host)
            self.video_t.insert(i, pkt.t_host)
            self.video.insert(i, pkt.data)
        elif pkt.kind == "audio":
            self.audio_chunks.append((pkt.t_host, pkt.data))
            self.audio_chunks.sort(key=lambda c: c[0])
        if self.next_start is None:
            self.next_start = pkt.t_host

    def _audio_end(self) -> float:
        if not self.audio_chunks:
            return -np.inf
        t, a = self.audio_chunks[-1]
        return t + len(a) / self.sr

    def pop_ready(self, now: float | None = None):
        now = time.monotonic() if now is None else now
        out = []
        while self.next_start is not None:
            a, b = self.next_start, self.next_start + self.win
            v_ok = bool(self.video_t) and self.video_t[-1] >= b
            a_ok = self._audio_end() >= b
            timed_out = now - b > self.max_wait
            if not ((v_ok and a_ok) or timed_out):
                break
            i0, i1 = bisect.bisect_left(self.video_t, a), bisect.bisect_left(self.video_t, b)
            frames = self.video[i0:i1]
            audio = self._slice_audio(a, b)
            out.append({"t_start": a, "t_end": b, "frames": frames, "audio": audio,
                        "video_complete": v_ok, "audio_complete": a_ok})
            self.next_start += self.hop
            self._gc(self.next_start)
        return out

    def _slice_audio(self, a: float, b: float) -> np.ndarray:
        n = int(round((b - a) * self.sr))
        buf = np.zeros(n, np.float32)
        for t, chunk in self.audio_chunks:
            s = int(round((t - a) * self.sr))
            e = s + len(chunk)
            if e <= 0 or s >= n:
                continue
            cs, ce = max(0, -s), len(chunk) - max(0, e - n)
            buf[max(s, 0): max(s, 0) + (ce - cs)] = chunk[cs:ce]
        return buf

    def _gc(self, t: float) -> None:
        k = bisect.bisect_left(self.video_t, t - 1.0)
        del self.video_t[:k], self.video[:k]
        self.audio_chunks = [(ts, c) for ts, c in self.audio_chunks if ts + len(c) / self.sr > t - 1.0]
