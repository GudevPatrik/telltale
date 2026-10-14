"""Post-hoc calibration and uncertainty.

* Temperature scaling (Guo et al., 2017) fitted on the validation fold.
* MC-dropout gives an uncertainty band; if the band is wide, confidence is
  reported as 'insufficient' and the UI shows nothing.
"""

from __future__ import annotations

import numpy as np
import torch


def fit_temperature(logits: np.ndarray, labels: np.ndarray, iters: int = 300) -> float:
    lt = torch.zeros(1, requires_grad=True)
    x = torch.tensor(logits, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    opt = torch.optim.LBFGS([lt], lr=0.05, max_iter=iters)
    bce = torch.nn.BCEWithLogitsLoss()

    def closure():
        opt.zero_grad()
        loss = bce(x / lt.exp(), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(lt.exp().item())


@torch.no_grad()
def mc_dropout_predict(model: torch.nn.Module, batch: dict, n: int = 20) -> tuple[np.ndarray, ...]:
    model.train()  # enable dropout
    model.p_mod = 0.0
    probs = np.stack([model(batch)["prob"].cpu().numpy() for _ in range(n)])
    model.eval()
    mean = probs.mean(0)
    lo, hi = np.percentile(probs, [10, 90], axis=0)
    return mean, lo, hi


def confidence_label(lo: float, hi: float, validity: float) -> str:
    width = hi - lo
    if validity < 0.4 or width > 0.45:
        return "insufficient"
    if width > 0.25:
        return "low"
    return "moderate"  # 'high' intentionally does not exist
