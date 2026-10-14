"""CueFusionNet — the part of TELLTALE that we actually train.

Inputs per window t (sequence of T windows for one answer):
    face_z    (14)  baseline-normalised facial features
    voice_z   (12)  baseline-normalised prosody
    gesture_z  (9)  baseline-normalised body/hand features
    astra      (6)  GPT-6.3 Astra perceptual ratings
    validity   (2)  face/voice validity masks

Architecture:
    per-modality MLP encoders  ->  modality tokens
    learned modality-dropout   ->  robustness to missing streams (glasses often lose the face)
    temporal Transformer       ->  context across the answer
    gated attention pooling    ->  per-modality contribution weights (explainability)
    1-logit head + temperature ->  calibrated cue score
"""

from __future__ import annotations

import torch
from torch import nn

DIMS = {"face": 14, "voice": 12, "gesture": 9, "astra": 6}


class ModalityEncoder(nn.Module):
    def __init__(self, d_in: int, d: int, p: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d_in), nn.Linear(d_in, d), nn.GELU(), nn.Dropout(p), nn.Linear(d, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CueFusionNet(nn.Module):
    def __init__(self, hidden: int = 128, heads: int = 4, layers: int = 2, dropout: float = 0.2,
                 modality_dropout: float = 0.25, max_windows: int = 64):
        super().__init__()
        self.mods = list(DIMS)
        self.enc = nn.ModuleDict({m: ModalityEncoder(d, hidden, dropout) for m, d in DIMS.items()})
        self.mod_emb = nn.Parameter(torch.randn(len(DIMS), hidden) * 0.02)
        self.pos_emb = nn.Parameter(torch.randn(max_windows, hidden) * 0.02)
        self.missing = nn.Parameter(torch.zeros(hidden))
        layer = nn.TransformerEncoderLayer(hidden, heads, hidden * 4, dropout, batch_first=True,
                                           norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, layers)
        self.gate = nn.Linear(hidden, 1)
        self.head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, 1))
        self.p_mod = modality_dropout
        self.log_temperature = nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """batch[m]: (B, T, D_m); batch['mask']: (B, T) bool valid windows;
        batch['face_valid'], batch['voice_valid']: (B, T) in [0,1]."""
        B, T = batch["mask"].shape
        tokens = []
        for i, m in enumerate(self.mods):
            h = self.enc[m](batch[m]) + self.mod_emb[i]
            present = torch.ones(B, T, 1, device=h.device)
            if m == "face":
                present = (batch["face_valid"] > 0.3).float().unsqueeze(-1)
            elif m == "voice":
                present = (batch["voice_valid"] > 0.3).float().unsqueeze(-1)
            if self.training and self.p_mod > 0:
                present = present * (torch.rand(B, 1, 1, device=h.device) > self.p_mod).float()
            h = present * h + (1 - present) * self.missing
            tokens.append(h)

        tok = torch.stack(tokens, dim=2)  # (B, T, M, H)
        M, H = tok.shape[2], tok.shape[3]
        tok = tok + self.pos_emb[:T].view(1, T, 1, H)
        seq = tok.reshape(B, T * M, H)
        key_pad = ~batch["mask"].repeat_interleave(M, dim=1)
        z = self.temporal(seq, src_key_padding_mask=key_pad)

        g = self.gate(z).squeeze(-1).masked_fill(key_pad, -1e4)
        w = torch.softmax(g, dim=1)  # (B, T*M)
        pooled = (w.unsqueeze(-1) * z).sum(1)
        logit = self.head(pooled).squeeze(-1) / self.log_temperature.exp()
        contrib = w.view(B, T, M).sum(1)  # (B, M) modality contribution
        return {"logit": logit, "prob": torch.sigmoid(logit), "modality_weights": contrib}

    def set_temperature(self, t: float) -> None:
        self.log_temperature.data.fill_(float(torch.log(torch.tensor(t))))
