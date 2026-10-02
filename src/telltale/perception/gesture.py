"""Body & hand behaviour: adaptors (self-touch), illustrators, posture openness.

Posture openness is included because open vs. closed body posture changes how
observers *perceive* honesty (Zloteanu & Richardson, UCL) — we log it as a
potential confound, not as a cue of deception by itself.
"""

from __future__ import annotations

import numpy as np

GESTURE_FEATURES = [
    "hand_face_touch_rate",
    "hand_neck_touch_rate",
    "illustrator_rate",
    "hand_motion_energy",
    "arms_crossed_ratio",
    "posture_openness",
    "shoulder_shrug_rate",
    "torso_lean_forward",
    "fidget_index",
]

# MediaPipe Pose indices
NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 11, 12, 13, 14, 15, 16, 23, 24


class GestureFeatureExtractor:
    def __init__(self, fps: float, touch_thresh: float = 0.12):
        self.fps = fps
        self.touch = touch_thresh

    @staticmethod
    def detect(frames_bgr: list[np.ndarray]) -> list[np.ndarray | None]:
        import mediapipe as mp

        out: list[np.ndarray | None] = []
        with mp.solutions.pose.Pose(model_complexity=1) as pose:
            for f in frames_bgr:
                r = pose.process(f[:, :, ::-1])
                if r.pose_landmarks is None:
                    out.append(None)
                else:
                    out.append(
                        np.array(
                            [[q.x, q.y, q.z, q.visibility] for q in r.pose_landmarks.landmark],
                            dtype=np.float32,
                        )
                    )
        return out

    def window_features(self, poses: list[np.ndarray | None]) -> tuple[np.ndarray, float]:
        valid = [p for p in poses if p is not None]
        validity = len(valid) / max(len(poses), 1)
        if len(valid) < 3:
            return np.zeros(len(GESTURE_FEATURES), np.float32), validity

        P = np.stack(valid)[:, :, :3]
        sh_w = np.linalg.norm(P[:, L_SH] - P[:, R_SH], axis=1) + 1e-6
        dur = len(poses) / self.fps

        def near(a: int, b: int) -> np.ndarray:
            return np.linalg.norm(P[:, a] - P[:, b], axis=1) / sh_w < self.touch * 4

        face_touch = near(L_WR, NOSE) | near(R_WR, NOSE)
        neck_mid = (P[:, L_SH] + P[:, R_SH]) / 2
        neck_touch = (
            np.linalg.norm(P[:, L_WR] - neck_mid, axis=1) / sh_w < 0.5
        ) | (np.linalg.norm(P[:, R_WR] - neck_mid, axis=1) / sh_w < 0.5)

        wr_vel = np.linalg.norm(np.diff(P[:, [L_WR, R_WR], :2], axis=0), axis=2).mean(axis=1)
        illustrators = wr_vel > (np.median(wr_vel) + 2 * wr_vel.std())
        crossed = (P[:, L_WR, 0] > P[:, R_EL, 0]) & (P[:, R_WR, 0] < P[:, L_EL, 0])
        openness = (np.abs(P[:, L_WR, 0] - P[:, R_WR, 0]) / sh_w).mean()
        sh_y = (P[:, L_SH, 1] + P[:, R_SH, 1]) / 2
        shrug = np.diff(sh_y) < -0.015
        hip_mid = (P[:, L_HIP] + P[:, R_HIP]) / 2
        lean = float(np.mean(neck_mid[:, 2] - hip_mid[:, 2]))
        fidget = float(np.std(wr_vel) / (np.mean(wr_vel) + 1e-6))

        def rate(mask: np.ndarray) -> float:
            return float(np.sum(mask[1:] & ~mask[:-1])) / dur

        feats = np.array(
            [
                rate(face_touch),
                rate(neck_touch),
                rate(illustrators),
                float(wr_vel.mean()),
                float(crossed.mean()),
                float(openness),
                rate(shrug),
                lean,
                fidget,
            ],
            dtype=np.float32,
        )
        return feats, validity
