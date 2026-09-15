"""Typed configuration loaded from YAML + environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field


class CaptureConfig(BaseModel):
    fps: int = 15
    audio_sample_rate: int = 16_000
    window_seconds: float = 4.0
    hop_seconds: float = 1.0


class AstraConfig(BaseModel):
    model: str = Field(default_factory=lambda: os.getenv("TELLTALE_ASTRA_MODEL", "gpt-6.3-astra"))
    api_key_env: str = "OPENAI_API_KEY"
    mode: Literal["standard", "fast"] = "fast"
    frames_per_window: int = 8
    send_audio: bool = True
    temperature: float = 0.0
    timeout_s: float = 20.0
    enabled: bool = True


class FusionConfig(BaseModel):
    hidden: int = 128
    heads: int = 4
    layers: int = 2
    dropout: float = 0.2
    checkpoint: str | None = "checkpoints/fusion.pt"
    temperature: float = 1.0  # set by post-hoc calibration


class SafetyConfig(BaseModel):
    require_consent: bool = True
    min_confidence_to_display: float = 0.15
    blocked_contexts: list[str] = Field(
        default_factory=lambda: ["employment", "education", "law_enforcement", "border_control"]
    )
    store_raw_media: bool = False


class DeviceConfig(BaseModel):
    kind: str = "webcam"
    options: dict = Field(default_factory=dict)


class TelltaleConfig(BaseModel):
    capture: CaptureConfig = CaptureConfig()
    astra: AstraConfig = AstraConfig()
    fusion: FusionConfig = FusionConfig()
    safety: SafetyConfig = SafetyConfig()
    device: DeviceConfig = DeviceConfig()


def load_config(path: str | Path | None = None) -> TelltaleConfig:
    """Load config from YAML; missing keys fall back to defaults."""
    if path is None:
        return TelltaleConfig()
    data = yaml.safe_load(Path(path).read_text()) or {}
    return TelltaleConfig.model_validate(data)
