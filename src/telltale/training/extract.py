"""Offline feature extraction: raw session videos -> per-answer .npz sequences.

Expects a session folder per subject:
    data/raw/<dataset>/<subject_id>/
        session.mp4            (or glasses.mp4 + webcam.mp4)
        answers.csv            answer_id,t_start,t_end,label,question_end
        baseline.csv           t_start,t_end   (neutral control questions)
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from rich.progress import track

from telltale.astra import AstraClient, OfflineAstra
from telltale.capture.video import read_video_with_audio
from telltale.config import TelltaleConfig
from telltale.perception import (
    FaceFeatureExtractor,
    FaceFrame,
    GestureFeatureExtractor,
    SubjectBaseline,
    VoiceFeatureExtractor,
)


def _windows(t0: float, t1: float, win: float, hop: float):
    t = t0
    while t + win <= t1 + 1e-6:
        yield t, t + win
        t += hop
    if t1 - t0 < win:
        yield t0, t1


def extract_subject(subject_dir: Path, out_dir: Path, cfg: TelltaleConfig, dataset: str) -> list[dict]:
    frames, fps, audio, sr = read_video_with_audio(subject_dir / "session.mp4", cfg.capture.fps,
                                                    cfg.capture.audio_sample_rate)
    face_x = FaceFeatureExtractor(fps)
    voice_x = VoiceFeatureExtractor(sr)
    gest_x = GestureFeatureExtractor(fps)
    astra = AstraClient(cfg.astra) if cfg.astra.enabled else OfflineAstra()

    landmarks = FaceFeatureExtractor.detect(frames)
    poses = GestureFeatureExtractor.detect(frames)

    def window_vec(a: float, b: float, q_end: float | None = None):
        i0, i1 = int(a * fps), int(b * fps)
        ff = [FaceFrame(t=i / fps, landmarks=landmarks[i]) for i in range(i0, min(i1, len(frames)))]
        f, fv = face_x.window_features(ff)
        aud = audio[int(a * sr): int(b * sr)]
        v, vv = voice_x.window_features(aud, None if q_end is None else max(0.0, q_end - a))
        g, _ = gest_x.window_features(poses[i0:i1])
        obs = astra.observe(frames[i0:i1], aud, sr)
        return f, v, g, obs.as_vector(), fv, vv

    base = {m: SubjectBaseline() for m in ("face", "voice", "gesture")}
    with open(subject_dir / "baseline.csv") as fh:
        for row in csv.DictReader(fh):
            for a, b in _windows(float(row["t_start"]), float(row["t_end"]),
                                 cfg.capture.window_seconds, cfg.capture.hop_seconds):
                f, v, g, *_ = window_vec(a, b)
                base["face"].add(f)
                base["voice"].add(v)
                base["gesture"].add(g)

    out_rows = []
    with open(subject_dir / "answers.csv") as fh:
        for row in csv.DictReader(fh):
            seq: dict[str, list] = {k: [] for k in
                                    ("face", "voice", "gesture", "astra", "face_valid", "voice_valid")}
            q_end = float(row["question_end"]) if row.get("question_end") else None
            for a, b in _windows(float(row["t_start"]), float(row["t_end"]),
                                 cfg.capture.window_seconds, cfg.capture.hop_seconds):
                f, v, g, s, fv, vv = window_vec(a, b, q_end)
                seq["face"].append(base["face"].transform(f))
                seq["voice"].append(base["voice"].transform(v))
                seq["gesture"].append(base["gesture"].transform(g))
                seq["astra"].append(s)
                seq["face_valid"].append(fv)
                seq["voice_valid"].append(vv)
            rel = Path(dataset) / subject_dir.name / f'{row["answer_id"]}.npz'
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / rel, **{k: np.asarray(v, np.float32) for k, v in seq.items()})
            out_rows.append({"dataset": dataset, "subject_id": subject_dir.name,
                             "answer_id": row["answer_id"], "label": row["label"],
                             "path": str(rel)})
    return out_rows


def extract_dataset(raw_root: Path, out_root: Path, cfg: TelltaleConfig) -> Path:
    rows: list[dict] = []
    for ds in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        for subj in track(sorted(p for p in ds.iterdir() if p.is_dir()), description=ds.name):
            rows += extract_subject(subj, out_root, cfg, ds.name)
    manifest = out_root / "manifest.csv"
    with open(manifest, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return manifest
