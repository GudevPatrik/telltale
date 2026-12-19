// Mirrors src/telltale/schemas.py. Keep in sync when the server schema changes.

export type Modality = "face" | "voice" | "gesture" | "language";
export type Confidence = "insufficient" | "low" | "moderate";

export interface ModalityScore {
  modality: Modality;
  score: number; // 0..1, Astra rating for this modality
  weight: number; // 0..1, how much the fusion model relied on it
}

export interface CueReport {
  t_start: number;
  t_end: number;
  cue_score: number;
  ci_low: number;
  ci_high: number;
  confidence: Confidence;
  modalities: ModalityScore[];
  evidence: string[];
  transcript: string;
  disclaimer: string;
}

export interface DeviceProfile {
  key: string;
  name: string;
  vendor: string;
  camera: boolean;
  microphone: boolean;
  display: boolean;
  transport: string;
  outputs: string[];
  status: "supported" | "experimental" | "planned" | "legacy";
  notes: string;
}

export interface SessionRequest {
  device: string;
  subject_alias: string;
  consent_method: "verbal_recorded" | "signed_form" | "in_app";
  context: string;
}

export type ServerMessage =
  | ({ kind?: undefined } & CueReport)
  | { kind: "pong"; t1: number; t2: number };

export function isCueReport(m: unknown): m is CueReport {
  return typeof m === "object" && m !== null && "cue_score" in m && "confidence" in m;
}
