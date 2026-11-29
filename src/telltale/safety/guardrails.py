"""Consent and use-context guardrails. These are enforced in code, not just docs."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from telltale.config import SafetyConfig
from telltale.schemas import CueReport


class ConsentError(PermissionError):
    pass


@dataclass
class ConsentRecord:
    subject_alias: str
    method: str  # "verbal_recorded" | "signed_form" | "in_app"
    context: str  # e.g. "research", "self_training", "game"
    granted_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    withdrawn: bool = False


class Guardrails:
    def __init__(self, cfg: SafetyConfig):
        self.cfg = cfg
        self.consent: ConsentRecord | None = None

    def register_consent(self, rec: ConsentRecord) -> None:
        if rec.context in self.cfg.blocked_contexts:
            raise ConsentError(
                f"Context '{rec.context}' is blocked: automated deception scoring must not be used "
                "for hiring, education, policing or border decisions."
            )
        self.consent = rec

    def withdraw(self) -> None:
        if self.consent:
            self.consent.withdrawn = True

    def check(self) -> None:
        if not self.cfg.require_consent:
            return
        if self.consent is None or self.consent.withdrawn:
            raise ConsentError("No active consent for the person being analysed. Session halted.")

    def filter(self, report: CueReport) -> CueReport | None:
        """Suppress reports that are too uncertain to show."""
        if report.confidence == "insufficient":
            return None
        if abs(report.cue_score - 0.5) < self.cfg.min_confidence_to_display:
            report.evidence = ["Behaviour within subject's normal range."]
        return report
