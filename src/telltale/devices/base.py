"""Device abstraction.

Every wearable is reduced to the same contract:
    - an async stream of MediaPacket (video / audio / optional IMU)
    - a control channel for clock-sync pings and consent signalling
    - an optional `render(report)` sink for a HUD, haptics or audio cue
"""

from __future__ import annotations

import abc
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Literal

from telltale.capture.sync import MediaPacket
from telltale.schemas import CueReport

Transport = Literal["usb_uvc", "sdk_stream", "webrtc_bridge", "rtmp_bridge", "wifi_direct"]
Output = Literal["hud", "audio", "haptic", "phone", "none"]


@dataclass(frozen=True)
class DeviceProfile:
    key: str
    name: str
    vendor: str
    camera: bool
    microphone: bool
    display: bool
    transport: Transport
    outputs: tuple[Output, ...]
    status: Literal["supported", "experimental", "planned", "legacy"]
    notes: str = ""
    sdk_hint: str = ""
    extras: dict = field(default_factory=dict)


class DeviceAdapter(abc.ABC):
    profile: DeviceProfile

    @abc.abstractmethod
    async def connect(self) -> None: ...

    @abc.abstractmethod
    def stream(self) -> AsyncIterator[MediaPacket]: ...

    async def ping(self) -> tuple[float, float]:
        """Return (t_device_receive, t_device_reply) for ClockSync. Override per device."""
        import time

        t = time.monotonic()
        return t, t

    async def consent_granted(self) -> bool:
        """Devices with an outward-facing privacy LED must have it on while recording."""
        return True

    async def render(self, report: CueReport) -> None:  # noqa: B027 — optional sink
        pass

    async def close(self) -> None:  # noqa: B027
        pass
