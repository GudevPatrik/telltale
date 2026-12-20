<div align="center">

<img src="docs/assets/anim/banner.gif" width="100%" alt="TELLTALE">

<h3>Real-time lie detection research with smart glasses and GPT-6.3 Astra</h3>

<p>
<b>TELLTALE</b> looks for signs of possible deception in live webcam and smart-glasses streams.<br>
It tracks how a speaker’s facial expressions, voice and gestures change during an answer.<br>
<b>CueFusionNet</b> combines these measurements with six ratings from <b>GPT-6.3 Astra</b>.
</p>

<p>
<a href="#quick-start"><img src="https://img.shields.io/badge/python-3.10%2B-0d1117?style=flat-square&logo=python&logoColor=f0a500"></a>
<a href="#gpt-63-astra"><img src="https://img.shields.io/badge/core-GPT--6.3%20Astra-0d1117?style=flat-square&logo=openai&logoColor=f0a500"></a>
<a href="docs/DEVICES.md"><img src="https://img.shields.io/badge/devices-14%20profiles-0d1117?style=flat-square&logo=googlecardboard&logoColor=f0a500"></a>
<a href="ETHICS.md"><img src="https://img.shields.io/badge/consent-enforced%20in%20code-0d1117?style=flat-square&logoColor=3fb950"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-0d1117?style=flat-square"></a>
<img src="https://img.shields.io/badge/status-active%20development-0d1117?style=flat-square">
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
> **How to read the deception cue score**
>
> A higher score means the speaker’s behaviour more closely resembles patterns the model
> learned from answers labelled as deceptive. The band around the score shows uncertainty.
> A score of 0.95 does **not** mean there is a 95% chance the speaker is lying.
>
> Live analysis starts once the operator confirms the speaker’s consent. See [ETHICS.md](ETHICS.md).

<br>

## Overview

<table>
<tr>
<td width="55%">

Start with a minute of neutral questions. TELLTALE uses the speaker’s usual pace,
expressions and gestures as a reference for the rest of the conversation.

The heads-up display (HUD) groups changes into three bars for **face**, **voice** and
**gesture**. A band around the score shows uncertainty. The display hides readings
when confidence falls below the threshold.

The timeline lets you review the observations behind a change, such as a **2.1 s lip press**,
a **pause 0.8 s longer than usual** or a **hand moving to the neck**.

</td>
<td width="45%">
<img src="docs/assets/anim/lens_hud.gif" width="100%">
<sub><i>Waveguide HUD with three signal bars and a confidence band.</i></sub>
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

The Astra client sends up to **eight frames**, **four seconds of audio** and the speaker’s
baseline in one request. It checks the response against a JSON schema so the timeline
can pair a change in pitch with a facial movement and the words spoken at that moment.
The default configuration selects `gpt-6.3-astra` and requires API access to that model.

| Astra output | How TELLTALE uses it |
|---|---|
| Verbatim transcript | Pairs the speaker’s words with changes in expression and tone |
| Six ratings from 0 to 1 | Adds behavioural features to the inputs for CueFusionNet |
| Up to five timestamped observations | Shows which moments to review in the recording |
| Face and audio quality flags | Identifies gaps in the available evidence |

The prompt limits Astra to observable behaviour. It excludes demographic traits,
assumptions about intent or emotion, and guesses about missing signals.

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

We train **CueFusionNet** while keeping Astra fixed. For each four-second window,
CueFusionNet weighs Astra’s six ratings alongside 35 face, voice and gesture features
to produce the cue score.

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
| **Fine-tune** | `telltale_home_v1`, glasses-POV recording protocol for 120 participants × 24 answers |
| **Labels** | from the instruction card the participant drew, never from someone's guess |
| **Split** | subject-grouped 5-fold + **leave-one-dataset-out** for cross-dataset evaluation |
| **Calibration** | temperature scaling + MC-dropout band; `insufficient` → hidden |
| **Metrics** | AUC · balanced acc · **A′ / B″** (signal-detection, comparable to human studies) · ECE · per-group FPR gap |

```bash
telltale extract data/raw --out data/processed      # video → per-answer feature sequences
telltale train  data/processed/manifest.csv         # 5-fold CV, writes runs/latest/
```

Full walkthrough: **[docs/TRAINING.md](docs/TRAINING.md)**

<br>

## Data collection

The recording protocol covers everyday conversations at kitchen tables, on sofas and
in cafés. Friends, family members and other volunteers answer questions while the
interviewer records from the glasses’ point of view.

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

**Camera placement.** The glasses capture the conversation from the interviewer’s viewpoint.
The HUD keeps the readings in view while the interviewer looks at the speaker.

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

**Facial features.** TELLTALE tracks AU12 (zygomaticus) and AU4 (corrugator)
proxies, measured from a camera instead of electrodes. Individual differences in muscle activity motivate a separate baseline for each speaker.
The home interview rounds adapt the sender/receiver task to everyday conversation.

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

**Evaluation.**

* we report **A′ and B″**, not only accuracy, because a "lie-biased" model can look accurate
* posture openness is logged for **both** people as a confound
* ~54 % human accuracy (Bond & DePaulo) is the floor we must beat **across** datasets

</td>
</tr>
</table>

<sub>The figures above describe the cited studies. For TELLTALE’s evaluation protocol, see the model card. Research references are in <a href="CREDITS.md">CREDITS.md</a>.</sub>

<br>

## Hardware

<table>
<tr>
<td width="50%"><img src="docs/assets/img/real_diy_oled.jpg"><br><sub><b>OLED frame.</b> The micro OLED sits in front of the lens. The camera and flex cable run along the hinge, leaving the centre of the frame clear for the HUD.</sub></td>
<td width="50%"><img src="docs/assets/img/real_hud_bench.jpg"><br><sub><b>Display latency.</b> A wired waveguide setup for measuring the delay between a new reading and its appearance on the lens.</sub></td>
</tr>
</table>

### Inside Meta's glasses

The Ray-Ban Meta and Oakley Meta profiles use audio feedback. The Meta Ray-Ban
Display profile adds a visual channel in the right lens. Camera placement determines
the field of view, while battery capacity limits continuous streaming.

<table>
<tr>
<td width="50%"><img src="docs/assets/img/meta_oakley_teardown.jpg"><br><sub><b>Oakley Meta HSTN.</b> The arms house the camera, microphone array, speakers and battery.</sub></td>
<td width="50%"><img src="docs/assets/img/meta_oakley_boards.jpg"><br><sub><b>Processing boards.</b> Oakley Meta HSTN and Ray-Ban Meta share the Qualcomm AR1 Gen 1 platform.</sub></td>
</tr>
<tr>
<td width="50%"><img src="docs/assets/img/meta_display_teardown.jpg"><br><sub><b>Meta Ray-Ban Display.</b> The right lens houses a 600 × 600 monocular display.</sub></td>
<td width="50%"><img src="docs/assets/img/meta_display_projector.jpg"><br><sub><b>Light engine.</b> The lens, homogeniser and LCoS panel shape the image that enters the waveguide.</sub></td>
</tr>
<tr>
<td colspan="2"><img src="docs/assets/img/meta_display_waveguide.jpg"><br><sub><b>Geometric waveguide.</b> The optical layer directs the HUD image towards the wearer’s eye.</sub></td>
</tr>
</table>

The table lists hardware capabilities. Live capture uses a webcam or a phone stream. Vendor profiles describe the integration path for each device.

| | Device | Cam | Mic | HUD | Status |
|:-:|---|:-:|:-:|:-:|---|
|  | Any UVC webcam · phone WebRTC bridge | ✓ | ✓ | phone | **supported** |
|  | **Android XR** glasses (Google · Samsung & partners) | ✓ | ✓ | ✓ | via stream bridge |
|  | **Ray-Ban Meta / Oakley Meta** | ✓ | ✓ | audio | via stream bridge |
|  | Vuzix M400 / M4000 · XREAL One Pro + Eye · Brilliant Labs Frame | ✓ | ✓ | ✓ | via stream bridge |
|  | Google Glass Enterprise Edition 2 | ✓ | ✓ | ✓ | legacy |
|  | Meta Ray-Ban Display · Apple Vision Pro · Snap Spectacles · Rokid · RealWear | ✓ | ✓ | ✓ | on the roadmap |
|  | Even Realities G1 / G2 (no camera → voice-only mode) | - | ✓ | ✓ | on the roadmap |

**How sync works:** glasses → phone over the vendor SDK → WebRTC to the host. The host runs an
NTP-style 4-timestamp clock exchange every 10 s, restamps every packet, and only releases a
window when *both* audio and video covering it have arrived. Late streams are marked invalid and
never interpolated. Target glance-to-update: **≈ 2-2.5 s**.

Details, latency budget and how to add a device: **[docs/DEVICES.md](docs/DEVICES.md)**

<br>

## Quick start

For live scoring, set `fusion.checkpoint` in `configs/default.yaml` to your trained weights
(default `checkpoints/fusion.pt`). For glasses, replace the URL below with your phone’s stream address.

```bash
git clone https://github.com/GudevPatrik/telltale && cd telltale
python -m venv .venv && source .venv/bin/activate
pip install -e ".[server,dev]"
cp .env.example .env            # add OPENAI_API_KEY
# Export OPENAI_API_KEY in your shell before starting live analysis.

telltale devices                                     # what's supported
telltale live --device webcam --subject alex         # asks for consent, 60 s baseline, then live
telltale live --device meta_rayban --url rtmp://phone.local/live --subject sam
telltale serve                                       # API + WebSocket for the phone app
```

<details>
<summary>Reading the live session log</summary>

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
├── scripts/            card generation, synthetic data for pipeline checks
└── tests/
```

<br>

## Roadmap

We’re expanding TELLTALE into public speaking practice, negotiation role-play,
interview training for journalists and video-call review with consent. Other priorities
include behaviour coding for psychology labs, a party game and an accessibility mode
that describes expressions and tone for blind or autistic users without scoring deception.

**[ROADMAP.md](ROADMAP.md)**

<br>

## Limitations

* A pause or a change in gaze can have several explanations. Anxiety, cognitive load,
  neurodivergence and cultural differences can all affect the score.
* To check whether the model generalises to new recording conditions, the evaluation
  protocol holds out one entire dataset at a time.
* Glasses lose the face on every head turn; voice-only windows are less reliable.
* Our **95% accuracy target** concerns classification of labelled answers from participants
  excluded from training. The [evaluation results](docs/TRAINING.md#results) and
  [model card](MODEL_CARD.md) contain no published measurements confirming this target.
* Blocked in code: hiring, education, policing, border control. Covert use is not supported.

<br>

<div align="center">

**[Training](docs/TRAINING.md)** · **[Devices](docs/DEVICES.md)** · **[Protocol](docs/DATA_COLLECTION.md)** · **[Ethics](ETHICS.md)** · **[Model card](MODEL_CARD.md)** · **[Contributing](CONTRIBUTING.md)**

<sub>Apache-2.0 · Astra API integration</sub>

</div>
