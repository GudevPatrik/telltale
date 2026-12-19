import { CueReport, DeviceProfile, SessionRequest, isCueReport } from "./types.js";

export interface ClientOptions {
  baseUrl: string; // e.g. http://localhost:8080
  fetchImpl?: typeof fetch;
  WebSocketImpl?: typeof WebSocket;
}

export class ConsentRefusedError extends Error {}

/**
 * Thin client for the TELLTALE FastAPI server.
 * The server refuses sessions for blocked contexts (employment, education,
 * law enforcement, border control); that refusal surfaces as ConsentRefusedError.
 */
export class TelltaleClient {
  private readonly base: string;
  private readonly http: typeof globalThis.fetch;
  private readonly WS: typeof WebSocket;

  constructor(opts: ClientOptions) {
    this.base = opts.baseUrl.replace(/\/$/, "");
    this.http = opts.fetchImpl ?? globalThis.fetch.bind(globalThis);
    this.WS = opts.WebSocketImpl ?? globalThis.WebSocket;
  }

  async devices(): Promise<DeviceProfile[]> {
    const r = await this.http(`${this.base}/v1/devices`);
    if (!r.ok) throw new Error(`devices: HTTP ${r.status}`);
    return (await r.json()) as DeviceProfile[];
  }

  async createSession(req: SessionRequest): Promise<LiveSession> {
    const r = await this.http(`${this.base}/v1/sessions`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(req),
    });
    if (r.status === 403) throw new ConsentRefusedError((await r.json()).detail ?? "refused");
    if (!r.ok) throw new Error(`createSession: HTTP ${r.status}`);
    const { session_id } = (await r.json()) as { session_id: string };
    return new LiveSession(this.base, session_id, this.http, this.WS);
  }
}

export type ReportListener = (r: CueReport) => void;

export class LiveSession {
  private ws?: WebSocket;
  private listeners = new Set<ReportListener>();
  readonly reports: CueReport[] = [];

  constructor(
    private readonly base: string,
    readonly id: string,
    private readonly http: typeof globalThis.fetch,
    private readonly WS: typeof WebSocket,
  ) {}

  onReport(fn: ReportListener): () => void {
    this.listeners.add(fn);
    return () => this.listeners.delete(fn);
  }

  connect(): Promise<void> {
    const url = `${this.base.replace(/^http/, "ws")}/v1/sessions/${this.id}/stream`;
    return new Promise((resolve, reject) => {
      const ws = new this.WS(url);
      this.ws = ws;
      ws.onopen = () => resolve();
      ws.onerror = (e) => reject(e);
      ws.onmessage = (ev) => this.handle(String(ev.data));
    });
  }

  /** Exposed for tests and for transports other than WebSocket. */
  handle(raw: string): void {
    const msg = JSON.parse(raw);
    if (isCueReport(msg)) {
      this.reports.push(msg);
      this.listeners.forEach((fn) => fn(msg));
    }
  }

  /** Push one media packet (the phone bridge does this for each frame / audio chunk). */
  sendPacket(kind: "video" | "audio", tDevice: number, data: Uint8Array, w?: number, h?: number): void {
    this.ws?.send(JSON.stringify({ kind, t: tDevice, data: toBase64(data), w, h }));
  }

  async baselineDone(): Promise<void> {
    await this.http(`${this.base}/v1/sessions/${this.id}/baseline/done`, { method: "POST" });
  }

  /** Withdraws consent: the server stops analysis and discards buffered media. */
  async withdrawConsent(): Promise<void> {
    await this.http(`${this.base}/v1/sessions/${this.id}/consent/withdraw`, { method: "POST" });
    this.ws?.close();
  }

  close(): void {
    this.ws?.close();
  }
}

function toBase64(u8: Uint8Array): string {
  let s = "";
  for (let i = 0; i < u8.length; i += 0x8000) s += String.fromCharCode(...u8.subarray(i, i + 0x8000));
  return btoa(s);
}
