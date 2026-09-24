"""Facial behaviour features from MediaPipe Face Landmarker (478 landmarks).

We compute geometric *proxies* for FACS action units rather than claiming
certified AU coding. Features are expressed relative to the subject's own
baseline (see `telltale.perception.baseline`), which matters far more than
absolute values.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# MediaPipe face-mesh landmark indices used below
L_EYE_TOP, L_EYE_BOT, L_EYE_L, L_EYE_R = 159, 145, 33, 133
R_EYE_TOP, R_EYE_BOT, R_EYE_L, R_EYE_R = 386, 374, 362, 263
L_BROW_IN, R_BROW_IN = 55, 285
L_BROW_OUT, R_BROW_OUT = 70, 300
MOUTH_L, MOUTH_R, LIP_TOP, LIP_BOT = 61, 291, 13, 14
NOSE_TIP, CHIN, FOREHEAD = 1, 152, 10
L_IRIS, R_IRIS = 468, 473

FACE_FEATURES = [
    "au1_inner_brow_raise",
    "au2_outer_brow_raise",
    "au4_brow_lower",
    "au12_lip_corner_pull",
    "au14_dimpler_asym",
    "au15_lip_corner_depress",
    "au24_lip_press",
    "au26_jaw_drop",
    "smile_asymmetry",
    "blink_rate_hz",
    "gaze_aversion_ratio",
    "head_yaw_std",
    "head_pitch_std",
    "micro_expression_bursts",
]


def _dist(p: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(p[a] - p[b]))


def eye_aspect_ratio(p: np.ndarray) -> float:
    left = _dist(p, L_EYE_TOP, L_EYE_BOT) / (_dist(p, L_EYE_L, L_EYE_R) + 1e-6)
    right = _dist(p, R_EYE_TOP, R_EYE_BOT) / (_dist(p, R_EYE_L, R_EYE_R) + 1e-6)
    return (left + right) / 2


@dataclass
class FaceFrame:
    t: float
    landmarks: np.ndarray | None  # (478, 3) normalised, or None if no face


class FaceFeatureExtractor:
    """Turns a window of landmark frames into a fixed-length feature vector."""

    def __init__(self, fps: float, blink_ear_threshold: float = 0.21):
        self.fps = fps
        self.blink_thr = blink_ear_threshold

    @staticmethod
    def detect(frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        """Run MediaPipe on raw frames. Imported lazily so tests run without it."""
        import mediapipe as mp

        out: list[np.ndarray | None] = []
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False, refine_landmarks=True, max_num_faces=1
        ) as mesh:
            for f in frames_bgr:
                res = mesh.process(f[:, :, ::-1])
                if not res.multi_face_landmarks:
                    out.append(None)
                    continue
                lm = res.multi_face_landmarks[0].landmark
                out.append(np.array([[q.x, q.y, q.z] for q in lm], dtype=np.float32))
        return out

    def window_features(self, frames: list[FaceFrame]) -> tuple[np.ndarray, float]:
        valid = [f.landmarks for f in frames if f.landmarks is not None]
        validity = len(valid) / max(len(frames), 1)
        if len(valid) < 3:
            return np.zeros(len(FACE_FEATURES), np.float32), validity

        P = np.stack(valid)  # (T, 478, 3)
        face_h = np.linalg.norm(P[:, FOREHEAD] - P[:, CHIN], axis=1, keepdims=True) + 1e-6

        def series(a: int, b: int, axis: int | None = None) -> np.ndarray:
            d = P[:, a] - P[:, b]
            v = np.abs(d[:, axis]) if axis is not None else np.linalg.norm(d, axis=1)
            return v / face_h[:, 0]

        brow_in = (series(L_BROW_IN, L_EYE_TOP, 1) + series(R_BROW_IN, R_EYE_TOP, 1)) / 2
        brow_out = (series(L_BROW_OUT, L_EYE_L, 1) + series(R_BROW_OUT, R_EYE_R, 1)) / 2
        brow_gap = series(L_BROW_IN, R_BROW_IN)
        mouth_w = series(MOUTH_L, MOUTH_R)
        lip_gap = series(LIP_TOP, LIP_BOT)
        corner_l = (P[:, MOUTH_L, 1] - P[:, LIP_TOP, 1]) / face_h[:, 0]
        corner_r = (P[:, MOUTH_R, 1] - P[:, LIP_TOP, 1]) / face_h[:, 0]

        ear = np.array([eye_aspect_ratio(p) for p in valid])
        closed = ear < self.blink_thr
        blinks = int(np.sum(closed[1:] & ~closed[:-1]))
        duration = len(frames) / self.fps

        iris_off = np.abs(P[:, L_IRIS, 0] - (P[:, L_EYE_L, 0] + P[:, L_EYE_R, 0]) / 2) / (
            np.abs(P[:, L_EYE_L, 0] - P[:, L_EYE_R, 0]) + 1e-6
        )
        yaw = P[:, NOSE_TIP, 0] - (P[:, L_EYE_L, 0] + P[:, R_EYE_R, 0]) / 2
        pitch = P[:, NOSE_TIP, 1] - (P[:, L_EYE_TOP, 1] + P[:, R_EYE_TOP, 1]) / 2

        # micro-expression bursts: short (<500 ms) spikes in total landmark velocity
        vel = np.linalg.norm(np.diff(P[:, :468, :2], axis=0), axis=2).mean(axis=1)
        thr = vel.mean() + 2.5 * vel.std() if vel.size > 2 else np.inf
        spikes = vel > thr
        bursts = int(np.sum(spikes[1:] & ~spikes[:-1]))

        feats = np.array(
            [
                brow_in.mean(),
                brow_out.mean(),
                -brow_gap.mean(),
                mouth_w.mean(),
                np.abs(corner_l - corner_r).mean(),
                ((corner_l + corner_r) / 2).mean(),
                -lip_gap.min(),
                lip_gap.max(),
                np.abs(corner_l - corner_r).max(),
                blinks / max(duration, 1e-6),
                float(np.mean(iris_off > 0.35)),
                yaw.std(),
                pitch.std(),
                bursts / max(duration, 1e-6),
            ],
            dtype=np.float32,
        )
        return feats, validity
