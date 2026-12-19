import { test } from "node:test";
import assert from "node:assert/strict";
import { episodes, summarize, formatReport, LiveSession, CueReport } from "../src/index.js";

function rep(t: number, score: number, conf: CueReport["confidence"] = "moderate", ev: string[] = []): CueReport {
  return {
    t_start: t, t_end: t + 4, cue_score: score, ci_low: score - 0.1, ci_high: score + 0.1, confidence: conf,
    modalities: [
      { modality: "face", score: 0.5, weight: 0.5 },
      { modality: "voice", score: 0.4, weight: 0.3 },
      { modality: "gesture", score: 0.2, weight: 0.1 },
      { modality: "language", score: 0.3, weight: 0.1 },
    ],
    evidence: ev, transcript: "", disclaimer: "",
  };
}

test("consecutive confident high windows form one episode", () => {
  const r = [rep(0, 0.4), rep(1, 0.65, "moderate", ["lip press"]), rep(2, 0.7), rep(3, 0.68, "low", ["pause"]), rep(10, 0.3)];
  const e = episodes(r);
  assert.equal(e.length, 1);
  assert.equal(e[0].t_start, 1);
  assert.equal(e[0].peak, 0.7);
  assert.equal(e[0].dominant, "face");
  assert.deepEqual(e[0].evidence, ["lip press", "pause"]);
});

test("insufficient-confidence windows never create episodes", () => {
  assert.equal(episodes([rep(0, 0.9, "insufficient"), rep(1, 0.95, "insufficient")]).length, 0);
});

test("distant spikes are separate episodes", () => {
  assert.equal(episodes([rep(0, 0.8), rep(20, 0.8)]).length, 2);
});

test("summary shares sum to one and skip hidden windows", () => {
  const s = summarize([rep(0, 0.5), rep(1, 0.9, "insufficient")]);
  assert.equal(s.windows, 2);
  assert.equal(s.shown, 1);
  const sum = Object.values(s.modalityShare).reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(sum - 1) < 1e-9);
});

test("session collects reports from server messages and ignores pongs", () => {
  const s = new LiveSession("http://x", "id", fetch, WebSocket);
  let n = 0;
  s.onReport(() => n++);
  s.handle(JSON.stringify(rep(0, 0.5)));
  s.handle(JSON.stringify({ kind: "pong", t1: 1, t2: 1 }));
  assert.equal(n, 1);
  assert.equal(s.reports.length, 1);
});

test("formatReport renders a fixed-width bar", () => {
  assert.match(formatReport(rep(64, 0.5)), /^ {3}64\.0s {2}cue 0\.50 \[0\.40-0\.60\]/);
});
