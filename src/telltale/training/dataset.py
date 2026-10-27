"""Dataset of pre-extracted answer sequences.

On disk (produced by `telltale extract`):
    data/processed/<dataset>/<subject_id>/<answer_id>.npz
        face (T,14) voice (T,12) gesture (T,9) astra (T,6)
        face_valid (T,) voice_valid (T,)
    data/processed/manifest.csv
        dataset,subject_id,answer_id,label,stakes,language,split_group,path

label: 1 = deceptive answer (ground truth from the protocol, never from annotators' guesses)
       0 = truthful answer
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from telltale.fusion.model import DIMS


class AnswerDataset(Dataset):
    def __init__(self, manifest: str | Path, rows: list[dict] | None = None, max_windows: int = 64):
        self.root = Path(manifest).parent
        if rows is None:
            with open(manifest) as f:
                rows = list(csv.DictReader(f))
        self.rows = rows
        self.max_windows = max_windows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> dict:
        r = self.rows[i]
        z = np.load(self.root / r["path"])
        T = min(len(z["face"]), self.max_windows)
        item = {m: torch.from_numpy(z[m][:T].astype(np.float32)) for m in DIMS}
        item["face_valid"] = torch.from_numpy(z["face_valid"][:T].astype(np.float32))
        item["voice_valid"] = torch.from_numpy(z["voice_valid"][:T].astype(np.float32))
        item["label"] = torch.tensor(float(r["label"]))
        item["subject"] = r["subject_id"]
        return item

    def groups(self) -> np.ndarray:
        return np.array([f'{r["dataset"]}:{r["subject_id"]}' for r in self.rows])

    def labels(self) -> np.ndarray:
        return np.array([int(r["label"]) for r in self.rows])


def collate(items: list[dict]) -> dict:
    T = max(len(it["face"]) for it in items)
    B = len(items)
    out: dict = {}
    for m, d in DIMS.items():
        x = torch.zeros(B, T, d)
        for b, it in enumerate(items):
            x[b, : len(it[m])] = it[m]
        out[m] = x
    for k in ("face_valid", "voice_valid"):
        x = torch.zeros(B, T)
        for b, it in enumerate(items):
            x[b, : len(it[k])] = it[k]
        out[k] = x
    mask = torch.zeros(B, T, dtype=torch.bool)
    for b, it in enumerate(items):
        mask[b, : len(it["face"])] = True
    out["mask"] = mask
    out["label"] = torch.stack([it["label"] for it in items])
    return out
