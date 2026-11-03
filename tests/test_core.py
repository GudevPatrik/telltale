import numpy as np
import pytest
import torch

from telltale.capture.sync import ClockSync, MediaPacket, WindowAligner
from telltale.config import SafetyConfig
from telltale.evaluation.metrics import a_prime, b_double_prime, evaluate
from telltale.fusion import CueFusionNet, fit_temperature
from telltale.perception import SubjectBaseline
from telltale.safety import ConsentError, ConsentRecord, Guardrails
from telltale.schemas import AstraObservation


def _batch(B=3, T=6):
    return {
        "face": torch.randn(B, T, 14), "voice": torch.randn(B, T, 12),
        "gesture": torch.randn(B, T, 9), "astra": torch.rand(B, T, 6),
        "face_valid": torch.ones(B, T), "voice_valid": torch.ones(B, T),
        "mask": torch.ones(B, T, dtype=torch.bool),
    }


def test_fusion_shapes_and_range():
    m = CueFusionNet().eval()
    out = m(_batch())
    assert out["prob"].shape == (3,)
    assert torch.all((out["prob"] >= 0) & (out["prob"] <= 1))
    assert torch.allclose(out["modality_weights"].sum(1), torch.ones(3), atol=1e-4)


def test_fusion_handles_missing_face():
    m = CueFusionNet().eval()
    b = _batch()
    b["face_valid"][:] = 0
    assert torch.isfinite(m(b)["logit"]).all()


def test_temperature_reduces_overconfidence():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    logits = (y * 2 - 1) * 0.5 * 6 + rng.normal(0, 3, 500)  # overconfident
    assert fit_temperature(logits, y) > 1.0


def test_signal_detection_measures():
    assert a_prime(0.5, 0.5) == 0.5
    assert a_prime(0.9, 0.1) > 0.9
    assert b_double_prime(0.6, 0.4) == pytest.approx(0.0, abs=1e-9)
    r = evaluate(np.array([0.9, 0.8, 0.2, 0.1]), np.array([1, 1, 0, 0]))
    assert r["auc"] == 1.0 and r["balanced_acc"] == 1.0


def test_baseline_zscore():
    b = SubjectBaseline(min_windows=5)
    for _ in range(5):
        b.add(np.array([1.0, 10.0]))
    b.add(np.array([1.1, 10.2]))
    z = b.transform(np.array([1.0, 10.0]))
    assert np.allclose(z, 0, atol=1e-3)


def test_clock_sync_recovers_offset():
    cs = ClockSync()
    true_off = 3.25
    for k in range(16):
        t0 = 100 + k
        delay = 0.01 + 0.02 * (k % 3)
        t1 = t0 - true_off + delay
        t2 = t1 + 0.001
        t3 = t2 + true_off + delay
        cs.add_exchange(t0, t1, t2, t3)
    assert cs.offset == pytest.approx(true_off, abs=0.005)


def test_window_aligner_emits_aligned_windows():
    sr, fps = 16_000, 10
    al = WindowAligner(win=2.0, hop=1.0, sr=sr)
    for i in range(40):
        al.push(MediaPacket("video", i / fps, np.zeros((4, 4, 3), np.uint8), t_host=i / fps))
    for k in range(40):
        al.push(MediaPacket("audio", k * 0.1, np.ones(sr // 10, np.float32), t_host=k * 0.1))
    wins = al.pop_ready(now=0.0)
    assert len(wins) >= 2
    assert all(len(w["audio"]) == 2 * sr for w in wins)
    assert all(15 <= len(w["frames"]) <= 21 for w in wins)


def test_consent_is_enforced():
    g = Guardrails(SafetyConfig())
    with pytest.raises(ConsentError):
        g.check()
    with pytest.raises(ConsentError):
        g.register_consent(ConsentRecord("x", "signed_form", "employment"))
    g.register_consent(ConsentRecord("x", "signed_form", "research"))
    g.check()
    g.withdraw()
    with pytest.raises(ConsentError):
        g.check()


def test_astra_observation_vector():
    o = AstraObservation(voice_stress=0.7, cognitive_load=0.4)
    v = o.as_vector()
    assert v.shape == (6,) and v[1] == pytest.approx(0.7)
