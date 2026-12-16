# Model card — CueFusionNet v0.4 (pre-release)

| | |
|---|---|
| **Type** | Temporal multimodal fusion head (Transformer, ~0.9 M params) |
| **Upstream** | OpenAI GPT-6.3 Astra (frozen, via API) + MediaPipe Face/Pose + librosa |
| **Input** | Sequence of 4 s windows: 14 face, 12 voice, 9 gesture, 6 Astra features + validity masks |
| **Output** | Calibrated cue score ∈ [0,1], 10–90 % band, confidence label, modality weights |
| **Training data** | Public deception corpora (pre-train) + `telltale_home_v1` (fine-tune) |
| **Intended use** | Research; consented self-training and practice interviews |
| **Out of scope** | Any decision about a person: hiring, grading, policing, border, insurance, courts |

## Known limitations

* Trained on low-to-medium stakes lies; high-stakes behaviour differs.
* Cultural display rules vary; training data over-represents English and Russian speakers.
* Glasses POV loses the face during head turns; reports then fall back to voice + language.
* The wearer's own voice can leak into the mic; speaker diarisation is heuristic.
* GPT-6.3 Astra ratings can shift between model snapshots — pin the snapshot in production and
  re-calibrate on every change.

## Metrics

To be filled after `telltale_home_v1` closes — see [docs/TRAINING.md](docs/TRAINING.md#results).
