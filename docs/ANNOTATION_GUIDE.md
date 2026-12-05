# Annotation guide

Ground-truth labels (truth / lie) come **only** from the logged instruction cards. Human
annotation is used for three other things:

1. **Segment boundaries** — exact start/end of each answer, and the end of each question
   (needed for response-latency features).
2. **Quality flags** — face out of frame, crosstalk, someone walked in, laughter breaking the
   protocol.
3. **Behaviour codes** on a 20 % subset, to check that Astra's ratings agree with trained humans
   (target Cohen's κ ≥ 0.6 per dimension).


## Tool

Any tool that exports CSV works; we use ELAN or the TELLTALE annotation view. Tiers:

| Tier | Values |
|---|---|
| `question` | spans covering the interviewer's question |
| `answer` | spans covering the answer; id must match the card log |
| `quality` | `ok`, `face_lost`, `crosstalk`, `interruption`, `protocol_break` |
| `codes` | `AU4`, `AU12`, `AU14`, `AU24`, `self_touch`, `gaze_avert`, `filled_pause`, `hedge` |

## Rules

* Annotators are **blind** to the card. They see answers in random order.
* Mark behaviour you can see, not what you think it means. "Lip press at 3.2 s", not
  "nervous".
* If you recognise the participant personally, skip that session.
* Disagreements > 300 ms on a boundary go to a second annotator.

## Expression reference set

Annotators calibrate on a small set of posed expressions recorded by volunteers against a
plain wall at home before coding real sessions.
