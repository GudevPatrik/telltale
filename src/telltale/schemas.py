"""Data contracts shared by every stage of the pipeline."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["face", "voice", "gesture", "language"]


class WindowFeatures(BaseModel):
    """Hand-engineered features for one sliding window (e.g. 4 s)."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    t_start: float
    t_end: float
    face: np.ndarray  # (F_face,)  action-unit proxies, blink rate, gaze aversion, asymmetry
    voice: np.ndarray  # (F_voice,) pitch stats, jitter, shimmer, pause ratio, speech rate
    gesture: np.ndarray  # (F_gest,)  self-touch, adaptors, illustrators, posture openness
    face_valid: float = 1.0  # fraction of frames with a detected face
    voice_valid: float = 1.0  # fraction of window with voiced speech


class AstraObservation(BaseModel):
    """Structured output requested from GPT-6.3 Astra for one window."""

    transcript: str = ""
    cues: list[str] = Field(default_factory=list)
    face_incongruence: float = Field(0.0, ge=0, le=1)
    voice_stress: float = Field(0.0, ge=0, le=1)
    gesture_mismatch: float = Field(0.0, ge=0, le=1)
    verbal_hedging: float = Field(0.0, ge=0, le=1)
    cognitive_load: float = Field(0.0, ge=0, le=1)
    baseline_deviation: float = Field(0.0, ge=0, le=1)
    rationale: str = ""

    def as_vector(self) -> np.ndarray:
        return np.array(
            [
                self.face_incongruence,
                self.voice_stress,
                self.gesture_mismatch,
                self.verbal_hedging,
                self.cognitive_load,
                self.baseline_deviation,
            ],
            dtype=np.float32,
        )


class ModalityScore(BaseModel):
    modality: Modality
    score: float = Field(ge=0, le=1)
    weight: float = Field(ge=0, le=1)


class CueReport(BaseModel):
    """What TELLTALE returns. Note: no boolean 'is_lie' field — by design."""

    t_start: float
    t_end: float
    cue_score: float = Field(ge=0, le=1, description="Calibrated P(deceptive-class | window)")
    ci_low: float = Field(ge=0, le=1)
    ci_high: float = Field(ge=0, le=1)
    confidence: Literal["insufficient", "low", "moderate"]
    modalities: list[ModalityScore]
    evidence: list[str] = Field(default_factory=list)
    transcript: str = ""
    disclaimer: str = (
        "Cue score reflects behavioural similarity to training data, not truthfulness. "
        "Not admissible as evidence of deception."
    )
