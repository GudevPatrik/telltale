import { CueReport, Modality } from "./types.js";

/** A contiguous stretch where the cue score stayed outside the person's normal band. */
export interface Episode {
  t_start: number;
  t_end: number;
  peak: number;
  dominant: Modality;
  evidence: string[];
}

export interface SessionSummary {
  windows: number;
  shown: number; // windows with confidence >= low
  meanScore: number;
  episodes: Episode[];
  modalityShare: Record<Modality, number>;
}

/**
 * Groups consecutive confident reports whose score is above `threshold`
 * into episodes. Used by the phone app's after-conversation review.
 * Gaps up to `maxGap` seconds are bridged so one long answer isn't split.
 */
export function episodes(reports: CueReport[], threshold = 0.6, maxGap = 1.5): Episode[] {
  const sorted = [...reports].sort((a, b) => a.t_start - b.t_start);
  const out: Episode[] = [];
  let cur: { r: CueReport[] } | null = null;

  const flush = () => {
    if (!cur) return;
    const peak = Math.max(...cur.r.map((x) => x.cue_score));
    const weights = new Map<Modality, number>();
    for (const r of cur.r) for (const m of r.modalities) weights.set(m.modality, (weights.get(m.modality) ?? 0) + m.weight);
    const dominant = [...weights.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] ?? "face";
    const evidence = [...new Set(cur.r.flatMap((x) => x.evidence))].slice(0, 5);
    out.push({ t_start: cur.r[0].t_start, t_end: cur.r[cur.r.length - 1].t_end, peak, dominant, evidence });
    cur = null;
  };

  for (const r of sorted) {
    const hot = r.confidence !== "insufficient" && r.cue_score >= threshold;
    if (!hot) {
      if (cur && r.t_start - cur.r[cur.r.length - 1].t_end > maxGap) flush();
      continue;
    }
    if (cur && r.t_start - cur.r[cur.r.length - 1].t_end <= maxGap) cur.r.push(r);
    else {
      flush();
      cur = { r: [r] };
    }
  }
  flush();
  return out;
}

export function summarize(reports: CueReport[], threshold = 0.6): SessionSummary {
  const shown = reports.filter((r) => r.confidence !== "insufficient");
  const share: Record<Modality, number> = { face: 0, voice: 0, gesture: 0, language: 0 };
  let total = 0;
  for (const r of shown)
    for (const m of r.modalities) {
      share[m.modality] += m.weight;
      total += m.weight;
    }
  if (total > 0) for (const k of Object.keys(share) as Modality[]) share[k] = share[k] / total;
  return {
    windows: reports.length,
    shown: shown.length,
    meanScore: shown.length ? shown.reduce((s, r) => s + r.cue_score, 0) / shown.length : 0,
    episodes: episodes(reports, threshold),
    modalityShare: share,
  };
}

/** Plain-text line for logs and the CLI-style console view. */
export function formatReport(r: CueReport, width = 20): string {
  const bar = "█".repeat(Math.round(r.cue_score * width)).padEnd(width, " ");
  return `${r.t_start.toFixed(1).padStart(7)}s  cue ${r.cue_score.toFixed(2)} [${r.ci_low.toFixed(2)}-${r.ci_high.toFixed(2)}]  ${bar} ${r.confidence.padEnd(12)} ${r.evidence.slice(0, 2).join("; ")}`;
}
