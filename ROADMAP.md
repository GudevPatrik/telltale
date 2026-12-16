# Roadmap

```mermaid
gantt
    dateFormat  YYYY-MM
    title TELLTALE roadmap
    section Core
    Fusion head v1 + Astra integration      :done,    c1, 2026-10, 2026-12
    home_v1 data collection (120 people)    :active,  c2, 2026-12, 2027-03
    Public results + model card v1          :         c3, 2027-03, 2027-04
    On-device face/voice extractors (ONNX)  :         c4, 2027-03, 2027-05
    section Devices
    Android companion app (WebRTC bridge)   :active,  d1, 2026-12, 2027-02
    Android XR HUD tile                     :         d2, 2027-02, 2027-04
    Ray-Ban Meta audio-cue mode             :         d3, 2027-02, 2027-04
    Vision Pro / Spectacles lab mode        :         d4, 2027-05, 2027-07
    section Integrations
    Interview-skills coach                  :         i1, 2027-04, 2027-06
    Research SDK + annotation export        :         i2, 2027-04, 2027-06
```

## Where else we want to take this

TELLTALE's core is a calibrated, explainable *multimodal behaviour model*. Deception cues are
the first task; the same stack can serve several settings where everyone in the room knows it is
running.

| Direction | What it looks like | Status |
|---|---|---|
| **Self-training / public speaking** | Wear the glasses while rehearsing a pitch; get feedback on your own hedging, filler words, gaze aversion | next |
| **Negotiation & sales role-play** | Two trainees, both consenting, review the session timeline afterwards | next |
| **Psychology research toolkit** | Drop-in replacement for manual behaviour coding in deception, stress and cognitive-load studies | next |
| **Journalism / OSINT training** | Teach interviewers what cues do *and do not* mean, using the A′/B″ dashboards | exploring |
| **Party game mode** | "Two truths and a lie" with friends, everyone sees the same screen | exploring |
| **Video-call plug-in** | Zoom/Meet/Teams side panel for consented, recorded practice interviews | exploring |
| **Fraud-call research (consented)** | Bank or insurer call-centre studies where callers opt in, scores never shown to agents live | research only |
| **Accessibility** | Describing facial expressions and tone for blind or autistic users, without any deception scoring | exploring |

### Not on the roadmap — and blocked in code

Hiring, education/exams, policing, border control, insurance claims decisions, covert
recording of people who have not agreed. See [ETHICS.md](ETHICS.md).
