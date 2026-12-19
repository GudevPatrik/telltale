"""Training loop for CueFusionNet.

Key protocol decisions (see docs/TRAINING.md for the reasoning):
  * Subject-grouped K-fold: no person ever appears in both train and test.
  * Leave-one-dataset-out (LODO) as the headline generalisation number.
  * Balanced BCE (pos_weight), since most datasets are not 50/50.
  * Early stopping on validation AUC; temperature fitted on the validation fold.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from telltale.evaluation.metrics import evaluate
from telltale.fusion import CueFusionNet, fit_temperature
from telltale.training.dataset import AnswerDataset, collate


def _run_epoch(model, loader, opt, loss_fn, device, train: bool):
    model.train(train)
    logits, labels = [], []
    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        with torch.set_grad_enabled(train):
            out = model(batch)
            loss = loss_fn(out["logit"], batch["label"])
            if train:
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        logits.append(out["logit"].detach().cpu().numpy())
        labels.append(batch["label"].cpu().numpy())
    return np.concatenate(logits), np.concatenate(labels)


def train_fold(train_ds, val_ds, cfg: dict, device: str) -> tuple[CueFusionNet, dict]:
    model = CueFusionNet(**cfg["model"]).to(device)
    y = train_ds.labels()
    pos_w = torch.tensor((len(y) - y.sum()) / max(y.sum(), 1), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_w)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    tl = DataLoader(train_ds, cfg["batch_size"], shuffle=True, collate_fn=collate)
    vl = DataLoader(val_ds, cfg["batch_size"], shuffle=False, collate_fn=collate)

    best, best_state, patience = -1.0, None, 0
    for _ in range(cfg["epochs"]):
        _run_epoch(model, tl, opt, loss_fn, device, train=True)
        sched.step()
        vlog, vlab = _run_epoch(model, vl, opt, loss_fn, device, train=False)
        auc = evaluate(1 / (1 + np.exp(-vlog)), vlab)["auc"]
        if auc > best:
            best, best_state, patience = auc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            patience += 1
            if patience >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    vlog, vlab = _run_epoch(model, vl, opt, loss_fn, device, train=False)
    model.set_temperature(fit_temperature(vlog, vlab))
    return model, {"val_auc": best}


def cross_validate(manifest: str, cfg: dict, out_dir: str = "runs/latest") -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["seed"])
    full = AnswerDataset(manifest)
    groups, labels = full.groups(), full.labels()
    skf = StratifiedGroupKFold(n_splits=cfg["folds"], shuffle=True, random_state=cfg["seed"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    oof = np.zeros(len(full))
    for k, (tr, te) in enumerate(skf.split(np.zeros(len(labels)), labels, groups)):
        # carve a validation split out of train, again grouped by subject
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=k)
        tr_i, va_i = next(inner.split(np.zeros(len(tr)), labels[tr], groups[tr]))
        rows = full.rows
        tr_ds = AnswerDataset(manifest, [rows[i] for i in tr[tr_i]])
        va_ds = AnswerDataset(manifest, [rows[i] for i in tr[va_i]])
        te_ds = AnswerDataset(manifest, [rows[i] for i in te])
        model, info = train_fold(tr_ds, va_ds, cfg, device)
        tl = DataLoader(te_ds, cfg["batch_size"], collate_fn=collate)
        with torch.no_grad():
            model.eval()
            probs = np.concatenate([model({k2: v.to(device) if torch.is_tensor(v) else v
                                           for k2, v in b.items()})["prob"].cpu().numpy() for b in tl])
        oof[te] = probs
        torch.save(model.state_dict(), out / f"fold{k}.pt")
        print(f"fold {k}: val_auc={info['val_auc']:.3f} test={evaluate(probs, labels[te])}")

    report = evaluate(oof, labels)
    (out / "oof_report.json").write_text(json.dumps(report, indent=2))
    np.save(out / "oof_probs.npy", oof)
    return report
