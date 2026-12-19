# How we train TELLTALE

> GPT-6.3 Astra is **frozen** and used as a perceptual annotator. What we train is
> **CueFusionNet**, a ~0.9 M-parameter temporal fusion head that learns how much to trust each
> modality for each person, on top of baseline-normalised features and Astra's ratings.

<p align="center"><img src="assets/img/training.jpg" width="100%"></p>

---

## 0. Why not just ask Astra "is this person lying?"

| Approach | Problem |
|---|---|
| Zero-shot prompt to a frontier model | Uncalibrated, prompt-sensitive, inherits stereotypes, cannot be audited against ground truth |
| End-to-end video model trained from scratch | Deception datasets are tiny (hundreds of clips), so it memorises identities and backgrounds |
| **Frozen Astra perception + small trained fusion head** | Astra gives rich, general behavioural descriptions; the head is small enough to train on small data, is calibrated, and every prediction decomposes into modality contributions |

## 1. Data

### 1.1 Public corpora (pre-training)

Defined in [`configs/datasets.yaml`](../configs/datasets.yaml). Each must be requested from its owners;
we never redistribute them.

| Corpus | Size | Setting | Stakes | Role |
|---|---|---|---|---|
| Real-Life Trial (Pérez-Rosas 2015) | 121 clips | courtroom | high | pre-train + LODO test |
| MU3D (Lloyd 2019) | 320 videos, 80 speakers | lab, frontal | low | pre-train + LODO test |
| Bag-of-Lies (Gupta 2019) | 325 recordings, 35 subjects | lab, gaze + EEG | low | pre-train |
| Box of Lies (Soldner 2019) | game-show dialogue | TV | medium | pre-train |
| DOLOS (Guo 2023) | 1,675 clips | game show | medium | pre-train |

### 1.2 Our own data: `telltale_home_v1`

Recorded at home, through the glasses, with friends and volunteers who signed the
[consent form](CONSENT_FORM.md).

<sub>Photos below: openly licensed stock images of typical setups (see CREDITS.md), not participants.</sub> Full protocol: [DATA_COLLECTION.md](DATA_COLLECTION.md).

* 120 target participants × 24 answers (12 truthful, 12 deceptive, counterbalanced)
* 3 synchronised streams: glasses POV, phone frontal, lavalier mic
* Ground truth = **instruction card** the participant drew, logged before the answer

<p align="center">
  <img src="assets/img/real_dining.jpg" width="49%">
  <img src="assets/img/real_tripod.jpg" width="49%">
</p>

## 2. Feature extraction

```bash
telltale extract data/raw --out data/processed --config configs/default.yaml
```

For every answer, a 4 s window slides with a 1 s hop. Per window:

| Stream | Extractor | Dim | Examples |
|---|---|---|---|
| Face | MediaPipe Face Landmarker (478 pts) | 14 | AU1/2/4/12/14/15/24/26 proxies, blink rate, gaze aversion, micro-expression bursts |
| Voice | librosa pYIN + RMS + onsets | 12 | F0 mean/SD/range (semitones), jitter, shimmer, pause ratio, response latency |
| Gesture | MediaPipe Pose (33 pts) | 9 | face/neck self-touch rate, illustrators, arms crossed, posture openness, fidget index |
| Astra | GPT-6.3 Astra, strict JSON schema | 6 | face incongruence, voice stress, gesture mismatch, verbal hedging, cognitive load, baseline deviation |

**Baselining.** The first ~60 s of every session are neutral, verifiable questions
("what did you have for breakfast?"). A robust z-scorer (median / MAD) is fit on these windows,
and every later window is expressed as deviation from that person's own baseline.
This single step matters more than any architecture choice.

## 3. Model: CueFusionNet

```
per-modality MLP ─► modality tokens ─► modality dropout (p=0.25)
                                     ─► temporal Transformer (2 layers, 4 heads, d=128)
                                     ─► gated attention pooling ─► modality weights (explainability)
                                     ─► 1 logit ─► temperature ─► cue score
```

Code: [`src/telltale/fusion/model.py`](../src/telltale/fusion/model.py)

*Modality dropout* randomly blanks whole streams during training, because on real glasses the
face is often out of frame and the mic picks up the wearer, not the speaker.

## 4. Training protocol

```bash
telltale train data/processed/manifest.csv --config configs/train.yaml --out runs/v1
```

| Setting | Value | Why |
|---|---|---|
| Split | `StratifiedGroupKFold`, 5 folds, grouped by person | a person in train **and** test inflates AUC by 10-25 points |
| Inner val | grouped 5-fold inside each train fold | early stopping + temperature fit |
| Loss | BCE with `pos_weight` | class imbalance differs per corpus |
| Optimiser | AdamW, lr 3e-4, wd 0.05, cosine schedule | |
| Epochs | ≤80, patience 12 on val AUC | |
| Headline number | **leave-one-dataset-out** AUC | measures generalisation, not dataset artefacts |

Stage order: **pre-train** on public corpora → **fine-tune** on `telltale_home_v1`
(lr ×0.3, encoders unfrozen) → **calibrate** on the held-out inner fold.

## 5. Calibration & uncertainty

* Temperature scaling on validation logits ([`calibration.py`](../src/telltale/fusion/calibration.py))
* MC-dropout (12-20 passes) → 10th-90th percentile band
* `confidence ∈ {insufficient, low, moderate}`. There is deliberately no "high"
* Reports with `insufficient` confidence are **never shown** to the wearer

## 6. Evaluation

[`evaluation/metrics.py`](../src/telltale/evaluation/metrics.py) reports:

| Metric | Meaning |
|---|---|
| AUC, balanced accuracy | standard discrimination |
| truth accuracy / lie accuracy | same decomposition used in human-observer studies |
| **A′** (Grier) | non-parametric sensitivity, 0.5 = chance |
| **B″** | response bias: is the model "lie-biased"? |
| ECE, Brier | calibration |
| FPR gap across groups | fairness: are some groups flagged more often when truthful? |

Reference point: untrained human observers average ~54 % accuracy (Bond & DePaulo, 2006), and
observers' sensitivity changes with their own body posture (Zloteanu & Richardson, UCL). A model
that cannot beat humans *across datasets* is not shipped.

### Results

> Results will be published here after `telltale_home_v1` collection closes.
> We do not publish numbers from a single corpus or from identity-leaking splits.

| Split | AUC | A′ | B″ | ECE | max FPR gap |
|---|---|---|---|---|---|
| 5-fold subject-grouped (home_v1) | TBD | TBD | TBD | TBD | TBD |
| LODO → Real-Life Trial | TBD | TBD | TBD | TBD | TBD |
| LODO → MU3D | TBD | TBD | TBD | TBD | TBD |

## 7. Reproducing

```bash
make setup            # venv + deps
make extract          # data/raw -> data/processed
make train            # 5-fold CV, writes runs/latest/oof_report.json
make audit            # fairness + calibration plots
```
