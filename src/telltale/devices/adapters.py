"""Concrete adapters that work today: local webcam and stream bridges."""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import AsyncIterator

import numpy as np

from telltale.capture.sync import MediaPacket
from telltale.devices.base import DeviceAdapter
from telltale.devices.registry import get_profile


class WebcamAdapter(DeviceAdapter):
    """UVC camera via OpenCV + default microphone via sounddevice."""

    def __init__(self, index: int = 0, fps: int = 15, sr: int = 16_000):
        self.profile = get_profile("webcam")
        self.index, self.fps, self.sr = index, fps, sr
        self._cap = None
        self._q: asyncio.Queue[MediaPacket] = asyncio.Queue(maxsize=512)

    async def connect(self) -> None:
        import cv2
        import sounddevice as sd

        self._cap = cv2.VideoCapture(self.index)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        loop = asyncio.get_running_loop()

        def on_audio(indata, frames, t, status):  # noqa: ANN001
            pkt = MediaPacket("audio", time.monotonic() - frames / self.sr, indata[:, 0].copy())
            loop.call_soon_threadsafe(self._q.put_nowait, pkt)

        self._mic = sd.InputStream(samplerate=self.sr, channels=1, callback=on_audio,
                                   blocksize=self.sr // 10)
        self._mic.start()
        loop.run_in_executor(None, self._video_loop, loop)

    def _video_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        while self._cap is not None and self._cap.isOpened():
            ok, frame = self._cap.read()
            if ok:
                loop.call_soon_threadsafe(self._q.put_nowait,
                                          MediaPacket("video", time.monotonic(), frame))
            time.sleep(1 / self.fps)

    async def stream(self) -> AsyncIterator[MediaPacket]:
        while True:
            yield await self._q.get()

    async def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        if getattr(self, "_mic", None):
            self._mic.stop()


class StreamBridgeAdapter(DeviceAdapter):
    """Pulls an RTMP/RTSP/WebRTC-WHEP stream relayed by the companion phone app.

    The phone app (see /clients/android in ROADMAP) receives the glasses' camera +
    mic via the vendor SDK, timestamps packets with the glasses' clock, and
    republishes them. ffmpeg demuxes the stream here.
    """

    def __init__(self, url: str, device_key: str = "phone_bridge", fps: int = 15,
                 sr: int = 16_000, width: int = 640, height: int = 480):
        self.profile = get_profile(device_key)
        self.url, self.fps, self.sr, self.w, self.h = url, fps, sr, width, height
        self._procs: list[subprocess.Popen] = []

    async def connect(self) -> None:
        common = ["ffmpeg", "-v", "error", "-fflags", "nobuffer", "-i", self.url]
        self._v = subprocess.Popen(common + ["-an", "-vf", f"fps={self.fps},scale={self.w}:{self.h}",
                                             "-pix_fmt", "bgr24", "-f", "rawvideo", "-"],
                                   stdout=subprocess.PIPE)
        self._a = subprocess.Popen(common + ["-vn", "-ac", "1", "-ar", str(self.sr),
                                             "-f", "f32le", "-"], stdout=subprocess.PIPE)
        self._procs = [self._v, self._a]
        self._t0 = time.monotonic()

    async def stream(self) -> AsyncIterator[MediaPacket]:
        loop = asyncio.get_running_loop()
        fbytes = self.w * self.h * 3
        abytes = (self.sr // 10) * 4
        n_v = n_a = 0
        while True:
            vbuf, abuf = await asyncio.gather(
                loop.run_in_executor(None, self._v.stdout.read, fbytes),
                loop.run_in_executor(None, self._a.stdout.read, abytes),
            )
            if vbuf and len(vbuf) == fbytes:
                frame = np.frombuffer(vbuf, np.uint8).reshape(self.h, self.w, 3)
                yield MediaPacket("video", self._t0 + n_v / self.fps, frame)
                n_v += 1
            if abuf:
                chunk = np.frombuffer(abuf, np.float32)
                yield MediaPacket("audio", self._t0 + n_a / self.sr, chunk)
                n_a += len(chunk)
            if not vbuf and not abuf:
                return

    async def close(self) -> None:
        for p in self._procs:
            p.kill()


def make_adapter(kind: str, **opts) -> DeviceAdapter:
    if kind == "webcam":
        return WebcamAdapter(**opts)
    profile = get_profile(kind)
    if "url" in opts:
        return StreamBridgeAdapter(device_key=profile.key, **opts)
    raise NotImplementedError(
        f"{profile.name} has status '{profile.status}'. Stream it through the companion "
        f"phone app and pass url=... to use the bridge adapter."
    )
