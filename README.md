<div align="center">

<img src="docs/assets/anim/banner.gif" width="100%" alt="TELLTALE">

<h3>See what the face, the voice and the hands say before the words do.</h3>

<p>
<b>TELLTALE</b> is an open research stack that turns smart glasses into a multimodal<br>
behaviour analyser. <b>OpenAI GPT-6.3 Astra</b> watches and listens; a small model we train<br>
ourselves decides how much each cue actually matters for <i>this</i> person.
</p>

<p>
<a href="#quick-start"><img src="https://img.shields.io/badge/python-3.10%2B-0d1117?style=flat-square&logo=python&logoColor=f0a500"></a>
<a href="#gpt-63-astra"><img src="https://img.shields.io/badge/core-GPT--6.3%20Astra-0d1117?style=flat-square&logo=openai&logoColor=f0a500"></a>
<a href="docs/DEVICES.md"><img src="https://img.shields.io/badge/devices-14%20profiles-0d1117?style=flat-square&logo=googlecardboard&logoColor=f0a500"></a>
<a href="ETHICS.md"><img src="https://img.shields.io/badge/consent-enforced%20in%20code-0d1117?style=flat-square&logoColor=3fb950"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0d1117?style=flat-square"></a>
<img src="https://img.shields.io/badge/status-alpha%20·%20collecting%20data-0d1117?style=flat-square">
</p>

<sub>
<a href="#overview">Overview</a> ·
<a href="#gpt-63-astra">Astra</a> ·
<a href="#what-we-measure">Signals</a> ·
<a href="#how-we-train-it">Training</a> ·
<a href="#data-collection">Data</a> ·
<a href="#prior-work">Research</a> ·
<a href="#hardware">Hardware</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#limitations">Limits</a>
</sub>

</div>

---

> [!IMPORTANT]
> **TELLTALE is not a lie detector, and nothing is.** It reports a *cue score*: how far
> someone's behaviour has moved from their own baseline toward patterns seen in deceptive
> answers in our training data, with an uncertainty band. It never says "lie".
> It will not start without the analysed person's consent. Read [ETHICS.md](ETHICS.md).

<br>

## Overview

<table>
<tr>
<td width="55%">

You are wearing glasses. Someone is answering your question.

In the corner of your lens, three thin bars move (**face**, **voice**, **gesture**)
next to a single number with a band around it. If the band is too wide, nothing is shown at all.

After the conversation, your phone shows the full timeline: what changed, when, and
the evidence (*"2.1 s lip press · 0.8 s longer pause than baseline · hand to neck"*).

</td>
<td width="45%">
<img src="docs/assets/anim/lens_hud.gif" width="100%">
<sub><i>Concept: the TELLTALE × Astra 6.3 tile on a waveguide lens.</i></sub>
</td>
</tr>
</table>

<br>

## The pipeline

<p align="center"><img src="docs/assets/anim/pipeline.gif" width="100%"></p>

```mermaid
flowchart LR
    G([Glasses<br/>cam · mic]) -->|BLE / Wi-Fi| P([Phone bridge])
    P -->|WebRTC| S{{ClockSync<br/>WindowAligner}}
    S --> F[Face<br/>478 landmarks → 14 AU proxies]
    S --> V[Voice<br/>pYIN prosody → 12 feats]
    S --> X[Gesture<br/>33-pt pose → 9 feats]
    S -->|8 frames + 4 s audio| A[[GPT-6.3 Astra<br/>strict JSON ratings]]
    F & V & X --> B[(Subject<br/>baseline z-score)]
    B --> N[CueFusionNet<br/>trained by us]
    A --> N
    N --> C{calibrated?<br/>confident?}
    C -- yes --> H([HUD tile · phone timeline])
    C -- no --> Q([show nothing])
```

<br>

## GPT-6.3 Astra

OpenAI released **GPT-6.3 Astra** on 11 December 2026. It is the first Astra-family model that
natively processes **audio and video**, not just text and stills. This is what makes TELLTALE
possible on glasses. One model call per 4-second window sees the micro-expression, hears the
pitch break, and reads the transcript *together*.

| What Astra does in TELLTALE | What it is **not** allowed to do |
|---|---|
| Transcribes the answer verbatim | Say whether the person is lying |
| Rates 6 behavioural dimensions 0-1 against the person's baseline | Use age, gender, ethnicity, accent or disability |
| Lists up to 5 timestamped, observable cues | Infer intent, character or emotion labels |
| Flags when the face or audio is unusable | Fill in missing modalities |

```python
# src/telltale/astra/client.py: one call per window, strict JSON schema
resp = client.responses.create(
    model="gpt-6.3-astra",
    input=[system_prompt, frames_8x_jpeg, audio_4s_wav],
    text={"format": {"type": "json_schema", **OBSERVATION_SCHEMA}},
    service_tier="priority",          # Astra "fast" mode
)
obs = AstraObservation.model_validate_json(resp.output_text)
```

Astra stays **frozen**. We never fine-tune it and never trust its ratings alone. They are
6 of the 41 inputs to the model we actually train.

<br>

## What we measure

<p align="center"><img src="docs/assets/anim/signals.gif" width="100%"></p>

<p align="center"><img src="docs/assets/anim/face_tracking.gif" width="100%"></p>

<details open>
<summary><b>Face: 14 features</b> · MediaPipe Face Landmarker</summary>

`AU1` inner brow raise · `AU2` outer brow raise · `AU4` brow lower · `AU12` lip-corner pull ·
`AU14` dimpler asymmetry · `AU15` lip-corner depress · `AU24` lip press · `AU26` jaw drop ·
smile asymmetry · blink rate · gaze-aversion ratio · head yaw SD · head pitch SD ·
micro-expression bursts (< 500 ms velocity spikes)
</details>

<details>
<summary><b>Voice: 12 features</b> · librosa pYIN</summary>

F0 mean / SD / range (semitones) · jitter · shimmer · RMS mean / SD · pause ratio ·
mean pause length · speech rate · **response latency** · spectral tilt
</details>

<details>
<summary><b>Gesture: 9 features</b> · MediaPipe Pose</summary>

hand-to-face touch rate · hand-to-neck touch rate · illustrator rate · hand motion energy ·
arms-crossed ratio · posture openness · shrug rate · forward lean · fidget index
</details>

<details>
<summary><b>Astra: 6 ratings</b></summary>

face incongruence · voice stress · gesture mismatch · verbal hedging · cognitive load ·
baseline deviation
</details>

**Everything is relative.** The first ~60 s of a conversation are neutral questions. Each
person gets their own robust baseline (median / MAD), and every later window is measured as
deviation from *them*. A naturally fidgety person is not "suspicious".

<br>

## How we train it

<p align="center"><img src="docs/assets/img/training.jpg" width="100%"></p>

```
                 ┌──────────── modality tokens ────────────┐
 face  (T×14) ─► MLP ─┐                                     │
 voice (T×12) ─► MLP ─┼─► modality dropout ─► Transformer ─► gated pooling ─► logit ─► /T ─► cue score
 gest  (T×9)  ─► MLP ─┤      (p = 0.25)       2 × 4 heads         │                 temperature
 astra (T×6)  ─► MLP ─┘                                           └─► modality weights (why)
```

| | |
|---|---|
| **Model** | `CueFusionNet`, ~0.9 M params, see [`fusion/model.py`](src/telltale/fusion/model.py) |
| **Pre-train** | Real-Life Trial · MU3D · Bag-of-Lies · Box of Lies · DOLOS |
| **Fine-tune** | `telltale_home_v1`, our own glasses-POV recordings, 120 people × 24 answers |
| **Labels** | from the instruction card the participant drew, never from someone's guess |
| **Split** | subject-grouped 5-fold + **leave-one-dataset-out** (the number we report) |
| **Calibration** | temperature scaling + MC-dropout band; `insufficient` → hidden |
| **Metrics** | AUC · balanced acc · **A′ / B″** (signal-detection, comparable to human studies) · ECE · per-group FPR gap |

```bash
telltale extract data/raw --out data/processed      # video → per-answer feature sequences
telltale train  data/processed/manifest.csv         # 5-fold CV, writes runs/latest/
```

Full walkthrough: **[docs/TRAINING.md](docs/TRAINING.md)**

<br>

## Data collection

We don't record in a lab. Glasses get worn at kitchen tables, on sofas and in cafés, so
that's where the data comes from: friends, family and volunteers at home, with cheap gear.


### Protocol in one picture

```mermaid
sequenceDiagram
    participant P as Participant
    participant I as Interviewer 👓
    participant L as Laptop
    P->>L: consent + alias
    L->>L: clap sync
    I->>P: 8 neutral questions (baseline)
    loop 24 answers · 3 paradigms
        L-->>P: private card: TRUTH / LIE
        I->>P: question (blind to card)
        P->>I: answer ≤ 45 s
        I->>L: interviewer's own guess
    end
    I->>P: debrief + right to withdraw
```

Three paradigms × 8 answers: **autobiographical** (real vs invented holiday),
**hidden envelope** (took the €5 or not), **opinion** (real view vs argued opposite).

[Data-collection protocol](docs/DATA_COLLECTION.md) · [Consent form](docs/CONSENT_FORM.md) · [Annotation guide](docs/ANNOTATION_GUIDE.md)

<br>

## Prior work

Three published works shaped the design: one for the camera viewpoint, one for the face
features and one for how we evaluate the model.

<table>
<tr>
<td width="55%"><img src="docs/assets/img/idea_eyetap.jpg"></td>
<td width="45%">

#### 1. EyeTap and the camera viewpoint

Steve Mann's **EyeTap** puts a two-sided mirror in front of the eye: one side feeds the
camera *exactly* what the wearer sees, the other projects the display back along the same
line of sight.

**What we took:** the glasses camera is the interviewer's own viewpoint, so features are
computed from the angle a real conversation happens at, not a lab's frontal camera. It's also
why the HUD tile sits *in* the line of sight instead of in a corner of the phone.

</td>
</tr>
<tr>
<td width="55%"><img src="docs/assets/img/idea_emg.jpg"></td>
<td width="45%">

#### 2. Facial EMG and deception

Tel Aviv University recorded facial EMG while pairs played a **sender / receiver** game
(hear "KAV" or "ETZ", then repeat it or say the other word). Human receivers guessed at chance; the electrodes on
the **zygomaticus major** (cheek) and **corrugator** (brow) did far better, and people split
into "cheek liars" and "brow liars".

**What we took:** our two strongest face features are AU12 (zygomaticus) and AU4 (corrugator)
proxies, measured from a camera instead of electrodes. The "people lie with different muscles" finding is
exactly why we baseline **per person**. And our home "two truths and a lie" rounds are a
looser version of their sender/receiver protocol.

</td>
</tr>
<tr>
<td width="55%"><img src="docs/assets/img/idea_posture.jpg"></td>
<td width="45%">

#### 3. Observer posture and signal detection

Zloteanu & Richardson (UCL) had 80 people judge truthful and deceptive videos while sitting
in an **open** or **closed** posture. Open-posture observers were more accurate on truths
(77.5 % vs 66.3 %), lies stayed near chance, and the effect held up in **signal-detection**
analysis (A′), not just raw accuracy.

**What we took:**
* we report **A′ and B″**, not only accuracy, because a "lie-biased" model can look accurate
* posture openness is logged for **both** people as a confound
* ~54 % human accuracy (Bond & DePaulo) is the floor we must beat **across** datasets

</td>
</tr>
</table>

<sub>Illustrations made for TELLTALE after the original works; numbers are the authors' reported results. Full references are in <a href="CREDITS.md">CREDITS.md</a>.</sub>

<br>

## Hardware

<table>
<tr>
<td width="50%"><img src="docs/assets/img/real_diy_oled.jpg"><br><sub><b>Prototype 0.</b> DIY frame: micro OLED on the lens, camera module and flex cable hot-glued to the hinge. Where the HUD layout was first tested.</sub></td>
<td width="50%"><img src="docs/assets/img/real_hud_bench.jpg"><br><sub><b>Bench testing.</b> Waveguide display glasses on the desk, cable spaghetti included, while tuning latency.</sub></td>
</tr>
</table>

### Inside Meta's glasses

We port TELLTALE to Meta hardware first: Ray-Ban Meta and Oakley Meta for audio-only cues,
and Meta Ray-Ban Display for the HUD tile. Before writing a line of the adapter we studied how
the frames are built: where the camera, mic array and SoC sit, how much battery headroom there is
for continuous streaming, and where the display's light engine lives.

<table>
<tr>
<td width="50%"><img src="docs/assets/img/meta_oakley_teardown.jpg"><br><sub><b>Oakley Meta HSTN, fully apart.</b> Camera, five-mic array, speakers and battery all live in the arms, so the small cell sets the streaming budget.</sub></td>
<td width="50%"><img src="docs/assets/img/meta_oakley_boards.jpg"><br><sub><b>The boards.</b> Qualcomm AR1 Gen 1, the same platform as Ray-Ban Meta, so one adapter covers both.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/img/meta_display_teardown.jpg"><br><sub><b>Meta Ray-Ban Display, disassembled.</b> The target for the HUD tile: a 600×600 monocular display in the right lens.</sub></td>
<td width="50%"><img src="docs/assets/img/meta_display_projector.jpg"><br><sub><b>The light engine:</b> lens, homogenizer and LCoS panel. Brightness and refresh limits here decide how small and simple our tile has to be.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/assets/img/meta_display_waveguide.jpg"><br><sub><b>Geometric waveguide</b> separated from the outer lenses. This is why the tile is invisible to the person you're talking to.</sub></td>
</tr>
</table>

<sub>Teardown photos © iFixit, licensed <a href="https://creativecommons.org/licenses/by-nc-sa/3.0/">CC BY-NC-SA 3.0</a>, see <a href="CREDITS.md">CREDITS.md</a>.</sub>

| | Device | Cam | Mic | HUD | Status |
|:-:|---|:-:|:-:|:-:|---|
|  | Any UVC webcam · phone WebRTC bridge | ✓ | ✓ | phone | **supported** |
|  | **Android XR** glasses (Google · Samsung & partners) | ✓ | ✓ | ✓ | experimental |
|  | **Ray-Ban Meta / Oakley Meta** | ✓ | ✓ | audio | experimental |
|  | Vuzix M400 / M4000 · XREAL One Pro + Eye · Brilliant Labs Frame | ✓ | ✓ | ✓ | experimental |
|  | Google Glass Enterprise Edition 2 | ✓ | ✓ | ✓ | legacy |
|  | Meta Ray-Ban Display · Apple Vision Pro · Snap Spectacles · Rokid · RealWear | ✓ | ✓ | ✓ | planned |
|  | Even Realities G1 / G2 (no camera → voice-only mode) | - | ✓ | ✓ | planned |

**How sync works:** glasses → phone over the vendor SDK → WebRTC to the host. The host runs an
NTP-style 4-timestamp clock exchange every 10 s, restamps every packet, and only releases a
window when *both* audio and video covering it have arrived. Late streams are marked invalid and
never interpolated. Target glance-to-update: **≈ 2-2.5 s**.

Details, latency budget and how to add a device: **[docs/DEVICES.md](docs/DEVICES.md)**

<br>

## Quick start

```bash
git clone https://github.com/<you>/telltale && cd telltale
python -m venv .venv && source .venv/bin/activate
pip install -e ".[server,dev]"
cp .env.example .env            # add OPENAI_API_KEY

telltale devices                                     # what's supported
telltale live --device webcam --subject alex         # asks for consent, 60 s baseline, then live
telltale live --device meta_rayban --url rtmp://phone.local/live --subject sam
telltale serve                                       # API + WebSocket for the phone app
```

<details>
<summary>Sample live output</summary>

```
Calibrating baseline, ask neutral questions for ~60 s...
   64.0s  cue 0.41 [0.30-0.55]  ████████             low          -
   65.0s  cue 0.44 [0.33-0.57]  ████████             low          -
   71.0s  cue 0.63 [0.52-0.71]  ████████████         moderate     1.9s lip press; pause +0.8s vs baseline
   72.0s  cue 0.66 [0.55-0.74]  █████████████        moderate     hand to neck; gaze away while answering
```
</details>

<br>

## Native clients and edge core

Python runs the models. Everything that has to live on a phone, on the glasses or in a browser is native.

| Folder | Language | Role |
|---|---|---|
| [`edge/`](edge) | Rust | Clock sync, A/V window aligner, per-person baseline and fast prosody for on-device use. 7 unit tests, clippy-clean. |
| [`clients/android/`](clients/android) | Kotlin | Companion app: glasses or phone camera to server over WebSocket, consent gate, Compose HUD tile. |
| [`clients/ios/`](clients/ios) | Swift | `TelltaleKit` package: async client, `AsyncStream` of reports, SwiftUI HUD card for iPhone and Vision Pro. |
| [`sdk/ts/`](sdk/ts) | TypeScript | Web SDK: typed client, live session, episode detection and summaries for the review screen. 6 tests. |

The same clock-sync algorithm runs in Python, Rust, Kotlin and Swift, so every hop (glasses, phone, host) agrees on time to within a frame.

```mermaid
flowchart LR
    G[Glasses SDK] --> K[Kotlin / Swift client]
    K -->|WebSocket| S[Python server]
    E[Rust edge core] -.->|optional on-device<br/>windows + prosody| K
    S -->|CueReport| K
    S -->|CueReport| W[TypeScript web review]
```

<br>

## Repository map

```
telltale/
├── src/telltale/
│   ├── astra/          GPT-6.3 Astra client, system prompt, JSON schema
│   ├── capture/        file readers, ClockSync, WindowAligner
│   ├── perception/     face · voice · gesture extractors, subject baseline
│   ├── fusion/         CueFusionNet, calibration, MC-dropout
│   ├── training/       dataset, feature extraction, cross-validated training
│   ├── evaluation/     AUC, A′, B″, ECE, fairness gap
│   ├── devices/        device profiles + webcam / stream-bridge adapters
│   ├── safety/         consent records, blocked contexts, report filtering
│   ├── server/         FastAPI + WebSocket for companion apps
│   ├── pipeline.py     real-time engine
│   └── cli.py          `telltale` command
├── configs/            runtime, training, dataset registry
├── docs/               TRAINING · DATA_COLLECTION · DEVICES · CONSENT_FORM · ANNOTATION_GUIDE
├── edge/               Rust: clock sync, window aligner, baseline, prosody
├── clients/android/    Kotlin companion app
├── clients/ios/        Swift package TelltaleKit
├── sdk/ts/             TypeScript SDK for web review
├── scripts/            card generation, synthetic smoke data
└── tests/
```

<br>

## Roadmap

Self-training for public speaking · negotiation role-play review · a drop-in behaviour-coding
toolkit for psychology labs · interviewer training for journalists · a party-game mode ·
consented video-call practice · accessibility (describing expressions and tone for blind or
autistic users, with no deception scoring at all).

**[ROADMAP.md](ROADMAP.md)**

<br>

## Limitations

* Behavioural deception cues are **weak**. The best published systems overfit to their
  datasets; we report leave-one-dataset-out results for that reason.
* Anxiety, cognitive load, neurodivergence and culture produce the same cues as lying.
* Glasses lose the face on every head turn; voice-only windows are less reliable.
* Results are **not published yet**. We won't post numbers until `telltale_home_v1` closes and
  the subject-grouped evaluation is done. See [MODEL_CARD.md](MODEL_CARD.md).
* Blocked in code: hiring, education, policing, border control. Covert use is not supported.

<br>

<div align="center">

**[Training](docs/TRAINING.md)** · **[Devices](docs/DEVICES.md)** · **[Protocol](docs/DATA_COLLECTION.md)** · **[Ethics](ETHICS.md)** · **[Model card](MODEL_CARD.md)** · **[Contributing](CONTRIBUTING.md)**

<sub>Apache-2.0 · built on OpenAI GPT-6.3 Astra · not affiliated with OpenAI, Google, Meta, Apple or any device vendor</sub>

</div>
