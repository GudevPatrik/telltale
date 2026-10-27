"""Generate a synthetic dataset with a weak planted signal, for smoke-testing the
training loop end-to-end without any real recordings or API key.

    python scripts/make_synthetic.py --out data/synthetic --subjects 40
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

DIMS = {"face": 14, "voice": 12, "gesture": 9, "astra": 6}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--subjects", type=int, default=40)
    ap.add_argument("--answers", type=int, default=24)
    ap.add_argument("--effect", type=float, default=0.35, help="planted effect size (Cohen's d)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rows = []
    for s in range(a.subjects):
        style = {m: rng.normal(0, 0.5, d) for m, d in DIMS.items()}  # idiosyncratic baseline
        labels = rng.permutation([0, 1] * (a.answers // 2))
        for i, y in enumerate(labels):
            T = int(rng.integers(4, 20))
            seq = {}
            for m, d in DIMS.items():
                x = rng.normal(0, 1, (T, d)) + style[m]
                if y:  # lies: slight shift on a few dims (blink, pause, self-touch, Astra load)
                    x[:, : max(1, d // 4)] += a.effect
                seq[m] = x.astype(np.float32)
            seq["face_valid"] = rng.uniform(0.3, 1, T).astype(np.float32)
            seq["voice_valid"] = rng.uniform(0.3, 1, T).astype(np.float32)
            rel = Path("synthetic") / f"s{s:03d}" / f"a{i:02d}.npz"
            (a.out / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out / rel, **seq)
            rows.append({"dataset": "synthetic", "subject_id": f"s{s:03d}",
                         "answer_id": f"a{i:02d}", "label": int(y), "path": str(rel)})
    with open(a.out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} answers to {a.out}/manifest.csv")


if __name__ == "__main__":
    main()
