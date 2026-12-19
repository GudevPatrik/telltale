# Data collection protocol: `telltale_home_v1`

All sessions are recorded **at home** (a kitchen table, a sofa, a desk) with friends,
family and volunteers, because that is where smart glasses are actually worn. Lab-only data
(perfect lighting, frontal camera, silent room) does not transfer to glasses.

<p align="center">
  <img src="assets/img/real_hud_bench.jpg" width="49%">
  <img src="assets/img/real_dining.jpg" width="49%">
</p>

## Kit (≈ $150 + the glasses)

| Item | Purpose |
|---|---|
| Camera smart glasses worn by the interviewer | POV stream, the deployment viewpoint |
| Phone on a mini tripod, facing the participant | frontal reference stream |
| Clip-on lavalier mic on the participant | clean voice, separates them from the wearer |
| Laptop running `telltale record` | session clock, question prompts, card log |
| Optional: finger pulse clip, EDA wristband | physiology, research only, not used at inference |
| Printed question sheet + instruction cards | protocol |

## Session flow (≈ 35 min)

```mermaid
sequenceDiagram
    autonumber
    participant P as Participant
    participant I as Interviewer (glasses)
    participant L as Laptop (telltale record)
    I->>P: Explain study, read consent form
    P->>L: Sign consent (in-app), choose alias
    L->>L: Clap sync + 3 beeps (aligns all clocks)
    I->>P: Baseline: 8 neutral, verifiable questions (~60 s)
    loop 24 answers
        L->>P: Shows instruction card privately: TRUTH or LIE
        Note over L: card logged with timestamp = ground truth
        I->>P: Asks question from sheet (blind to card)
        P->>I: Answers (≤ 45 s)
        I->>L: Interviewer's own guess (for human baseline)
    end
    I->>P: Debrief, reveal, right to withdraw any clip
```

### Three paradigms (8 answers each)

1. **Autobiographical.** "Tell me about your last holiday." The card says whether to describe a
   real trip or invent one. Prepared lies (2 min prep) and spontaneous lies are mixed.
2. **Hidden envelope (mock theft).** Before the round, the participant is left alone with a
   dresser drawer. The card tells them whether to take the €5 note from the envelope. They then
   deny or admit taking it.
3. **Opinion.** The participant states their real opinion on a mild topic, or argues the opposite
   as if it were theirs.

**Stakes.** A small bonus (€5) if the interviewer fails to tell which answers were lies. That is enough to
create motivation without making anyone uncomfortable.

**Counterbalancing.** Card order is generated per participant (`scripts/make_cards.py`), with
truth/lie balanced within each paradigm, and the interviewer never sees the cards.

## Recording checklist

- [ ] Room lit by at least one lamp in front of the participant (not only a window behind)
- [ ] Glasses firmware clock synced (phone app shows `drift < 20 ms`)
- [ ] Clap sync recorded on all streams at start **and** end
- [ ] Lav mic gain: peaks at -12 dBFS
- [ ] No other people in frame without their own consent
- [ ] TV / music off

## File layout

```
data/raw/telltale_home_v1/<alias>/
    session.mp4            # merged, clap-aligned (glasses POV main track)
    phone.mp4              # frontal stream
    lav.wav
    answers.csv            # answer_id,t_start,t_end,label,question_end,paradigm,prep
    baseline.csv           # t_start,t_end
    meta.json              # device, lighting, language, consent id (no names)
```

## Data protection

* Aliases only; the alias ↔ name key stays on paper with the session lead.
* Raw video encrypted at rest; deleted 24 months after collection or on request.
* Participants can withdraw any single clip or the whole session at any time, including after
  the model is trained (we retrain without it).
