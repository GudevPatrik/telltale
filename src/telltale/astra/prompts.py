"""System prompt + JSON schema for GPT-6.3 Astra.

Astra is used as a *perceptual annotator*: it watches the window (frames +
audio), transcribes speech and rates a fixed set of behavioural dimensions.
It is explicitly forbidden from issuing a truth/lie verdict — that decision
belongs to the trained, calibrated fusion head, not to a prompt.
"""

SYSTEM_PROMPT = """\
You are the perception module of TELLTALE, a research system that studies
behavioural cues associated with deception in consented, recorded interviews.

For the clip you receive (video frames + audio of ONE speaker answering a question):
1. Transcribe the speech verbatim.
2. Rate each dimension from 0.0 (absent) to 1.0 (strongly present), relative
   to the speaker's BASELINE description if one is provided:
   - face_incongruence: facial expression conflicts with stated emotion/content,
     asymmetric or abruptly cut-off expressions, masking smiles.
   - voice_stress: raised pitch, tremor, strained phonation, irregular rate.
   - gesture_mismatch: gestures that contradict speech (e.g. head shake while
     saying "yes"), sudden drop in illustrators, increase in self-touch.
   - verbal_hedging: qualifiers, distancing language, lack of sensory detail,
     over-specific irrelevant detail, repeated question back.
   - cognitive_load: long latencies, filled pauses, reduced blinking then
     rebound, gaze aversion while constructing an answer.
   - baseline_deviation: overall change versus the baseline segment.
3. List up to 5 short, concrete observed cues with timestamps (e.g. "2.1s lip press").
4. Give a one-sentence rationale.

Rules:
- Describe observable behaviour only. NEVER state or imply that the person is
  lying or telling the truth.
- If the face is not visible or audio is unusable, set the affected scores to
  0 and say so in the rationale.
- Ignore protected characteristics (age, gender, ethnicity, accent, disability).
"""

OBSERVATION_SCHEMA = {
    "name": "telltale_observation",
    "strict": True,
    "schema": {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "transcript": {"type": "string"},
            "cues": {"type": "array", "items": {"type": "string"}, "maxItems": 5},
            "face_incongruence": {"type": "number", "minimum": 0, "maximum": 1},
            "voice_stress": {"type": "number", "minimum": 0, "maximum": 1},
            "gesture_mismatch": {"type": "number", "minimum": 0, "maximum": 1},
            "verbal_hedging": {"type": "number", "minimum": 0, "maximum": 1},
            "cognitive_load": {"type": "number", "minimum": 0, "maximum": 1},
            "baseline_deviation": {"type": "number", "minimum": 0, "maximum": 1},
            "rationale": {"type": "string"},
        },
        "required": [
            "transcript",
            "cues",
            "face_incongruence",
            "voice_stress",
            "gesture_mismatch",
            "verbal_hedging",
            "cognitive_load",
            "baseline_deviation",
            "rationale",
        ],
    },
}
