"""Per-subject baselining.

Deception research consistently shows that *deviation from a person's own
baseline* is more informative than absolute behaviour. The first N seconds of
each session (neutral, verifiable questions) are used to fit a robust
z-scorer; every later window is expressed relative to it.
"""

from __future__ import annotations

import numpy as np


class SubjectBaseline:
    def __init__(self, min_windows: int = 5):
        self.min_windows = min_windows
        self._buf: list[np.ndarray] = []
        self.median: np.ndarray | None = None
        self.mad: np.ndarray | None = None

    @property
    def ready(self) -> bool:
        return self.median is not None

    def add(self, x: np.ndarray) -> None:
        self._buf.append(x.astype(np.float32))
        if len(self._buf) >= self.min_windows:
            X = np.stack(self._buf)
            self.median = np.median(X, axis=0)
            self.mad = np.median(np.abs(X - self.median), axis=0) * 1.4826 + 1e-6

    def transform(self, x: np.ndarray) -> np.ndarray:
        if not self.ready:
            return np.zeros_like(x, dtype=np.float32)
        z = (x - self.median) / self.mad
        return np.clip(z, -6, 6).astype(np.float32)
