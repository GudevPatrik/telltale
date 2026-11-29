# Ethics & responsible use

**There is no reliable lie detector — human or machine.** Behavioural cues of deception are
weak, context-dependent and overlap heavily with anxiety, cognitive load, culture and
neurodivergence. TELLTALE is built around that fact.

## What TELLTALE outputs

A **cue score**: how similar this window of behaviour is to the deceptive class in our training
data, relative to the speaker's own baseline, with an uncertainty band. It never outputs
"lie" or "truth", and the confidence scale stops at `moderate`.

## Hard rules (enforced in `src/telltale/safety`)

1. **Consent first.** The engine will not start without an active consent record for the person
   being analysed, and halts immediately if consent is withdrawn.
2. **Blocked contexts.** Sessions tagged `employment`, `education`, `law_enforcement` or
   `border_control` are refused.
3. **Visible recording.** On devices with a privacy LED, analysis stops if the LED is disabled.
4. **No raw-media storage by default** in live mode (`store_raw_media: false`).
5. **Low-confidence reports are suppressed**, not shown with a disclaimer.

## Legal context (non-exhaustive, not legal advice)

* **EU AI Act** — emotion-recognition systems are prohibited in workplaces and education
  (Art. 5(1)(f)); biometric categorisation and remote biometric identification are tightly
  restricted; most other uses are high-risk.
* **GDPR Art. 9** — facial and voice data processed to identify a person are special-category data.
* **US** — Employee Polygraph Protection Act (1988) restricts lie-detector use in employment;
  Illinois BIPA, Texas CUBI and similar state laws regulate face geometry.
* **Recording-consent laws** — many jurisdictions require all-party consent to record audio.

## Fairness

We report the false-positive rate on truthful answers per language, gender, age band and skin
tone band and refuse to release a checkpoint where the max gap exceeds 5 points.

## Report misuse

Open a confidential issue or email the maintainers. We will revoke API keys for hosted
deployments found violating these rules.
