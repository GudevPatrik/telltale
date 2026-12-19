"""FastAPI server: the companion phone app / HUD client connects here.

    POST /v1/sessions               -> create session (requires consent record)
    WS   /v1/sessions/{id}/stream   -> client pushes media packets, receives CueReports
    POST /v1/sessions/{id}/baseline/done
    POST /v1/sessions/{id}/consent/withdraw
    GET  /v1/devices                -> supported device profiles
"""

from __future__ import annotations

import asyncio
import base64
import time
import uuid
from dataclasses import asdict

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from pydantic import BaseModel

from telltale.capture.sync import MediaPacket
from telltale.config import load_config
from telltale.devices import PROFILES
from telltale.devices.base import DeviceAdapter
from telltale.pipeline import TelltaleEngine
from telltale.safety import ConsentError, ConsentRecord, Guardrails

app = FastAPI(title="TELLTALE", version="0.4.0")
CFG = load_config()
SESSIONS: dict[str, dict] = {}


class SessionIn(BaseModel):
    device: str = "phone_bridge"
    subject_alias: str
    consent_method: str
    context: str


class QueueDevice(DeviceAdapter):
    """Device whose packets arrive over the WebSocket."""

    def __init__(self, key: str):
        self.profile = PROFILES[key]
        self.q: asyncio.Queue[MediaPacket] = asyncio.Queue(maxsize=1024)

    async def connect(self) -> None: ...

    async def stream(self):
        while True:
            yield await self.q.get()


@app.get("/v1/devices")
def devices():
    return [asdict(p) for p in PROFILES.values()]


@app.post("/v1/sessions")
def create_session(body: SessionIn):
    if body.device not in PROFILES:
        raise HTTPException(404, "unknown device")
    guard = Guardrails(CFG.safety)
    try:
        guard.register_consent(ConsentRecord(body.subject_alias, body.consent_method, body.context))
    except ConsentError as e:
        raise HTTPException(403, str(e)) from e
    dev = QueueDevice(body.device)
    sid = uuid.uuid4().hex
    SESSIONS[sid] = {"engine": TelltaleEngine(CFG, dev, guard), "device": dev, "guard": guard}
    return {"session_id": sid}


@app.post("/v1/sessions/{sid}/baseline/done")
def baseline_done(sid: str):
    SESSIONS[sid]["engine"].end_calibration()
    return {"ok": True}


@app.post("/v1/sessions/{sid}/consent/withdraw")
def withdraw(sid: str):
    SESSIONS[sid]["guard"].withdraw()
    return {"ok": True, "message": "Analysis stopped; buffered media discarded."}


@app.websocket("/v1/sessions/{sid}/stream")
async def stream(ws: WebSocket, sid: str):
    await ws.accept()
    s = SESSIONS.get(sid)
    if s is None:
        await ws.close(code=4404)
        return

    async def pump_out():
        async for report in s["engine"].run():
            await ws.send_json(report.model_dump())

    out_task = asyncio.create_task(pump_out())
    try:
        while True:
            msg = await ws.receive_json()
            if msg["kind"] == "ping":
                # host receive / reply times, so the client can estimate its clock offset
                t_host = time.monotonic()
                t0 = msg.get("t0", msg["t"])
                await ws.send_json({"kind": "pong", "t0": t0, "t1": t_host, "t2": t_host})
                continue
            raw = base64.b64decode(msg["data"])
            if msg["kind"] == "video":
                arr = np.frombuffer(raw, np.uint8).reshape(msg["h"], msg["w"], 3)
            else:
                arr = np.frombuffer(raw, np.float32)
            await s["device"].q.put(MediaPacket(msg["kind"], float(msg["t"]), arr))
    except (WebSocketDisconnect, ConsentError):
        pass
    finally:
        out_task.cancel()
        SESSIONS.pop(sid, None)
