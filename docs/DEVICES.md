# Devices & synchronisation

TELLTALE treats every wearable as the same thing: a timestamped stream of video, audio and
(optionally) motion packets, plus a control channel and an output sink.

<p align="center">
  <img src="assets/img/real_diy_oled.jpg" width="49%">
  <img src="assets/img/real_hud_bench.jpg" width="49%">
</p>

## 1. Topology

```mermaid
flowchart LR
    subgraph Wearable
        CAM[Camera 720p@15-30fps]
        MIC[Mic array / beamformer]
        IMU[IMU 200 Hz]
        HUD[Display / speaker / haptics]
    end
    subgraph Phone["Companion phone app"]
        SDK[Vendor SDK / live-stream API]
        TS[Re-timestamp with glasses clock]
        RTC[WebRTC uplink\nH.264 + Opus]
        BLE[BLE control:\nclock ping, consent LED, tiles]
    end
    subgraph Host["TELLTALE host (edge box or cloud)"]
        SYNC[ClockSync + WindowAligner]
        PER[Perception: face / voice / gesture]
        AST[GPT-6.3 Astra\nResponses API, fast tier]
        FUS[CueFusionNet]
    end
    CAM & MIC & IMU --> SDK --> TS --> RTC --> SYNC
    BLE <--> SYNC
    SYNC --> PER --> FUS
    SYNC --> AST --> FUS
    FUS -- CueReport JSON --> BLE --> HUD
```

**Why a phone in the middle?** Almost every consumer glasses vendor exposes camera and mic to
third parties *through the paired phone*, not directly. The phone also has the battery and
radio to sustain a WebRTC uplink; the glasses do not.

## 2. Clock synchronisation

Three clocks are involved: glasses, phone, host. Uncorrected, audio and video drift 50-300 ms
over a 30-minute session, which is enough to pin a lip press to the wrong word.

1. **Offset estimation.** Every 10 s the host sends a ping over the control channel and records
   four timestamps (NTP-style). The lowest-RTT quartile of the last 16 exchanges gives the offset;
   a linear fit over time gives drift. ([`capture/sync.py`](../src/telltale/capture/sync.py))
2. **Restamping.** Every packet's device timestamp is converted to host time.
3. **Jitter buffer.** `WindowAligner` releases a 4 s window only when both audio and video
   covering it have arrived, or after a 600 ms timeout. A late modality is marked *invalid*
   (the model has learnt to cope with that via modality dropout); it is never interpolated.
4. **Session anchors.** A clap at start and end of recorded sessions lets offline extraction
   verify residual offset < 1 frame.

<p align="center"><img src="assets/img/real_hud_bench.jpg" width="60%"></p>

## 3. Latency budget (target, Wi-Fi 6 + fast tier)

| Stage | Budget |
|---|---|
| Glasses → phone (BT/Wi-Fi Direct) | 40-80 ms |
| Phone → host (WebRTC) | 30-60 ms |
| Window fill (hop) | 1000 ms |
| Local perception (face/pose/prosody) | 60 ms on a laptop GPU |
| GPT-6.3 Astra call (8 frames + 4 s audio) | 600-1200 ms |
| Fusion + MC-dropout | 15 ms |
| HUD render | 30 ms |
| **Glance-to-update** | **≈ 2-2.5 s** |

Astra runs on every window but its result is allowed to arrive one hop late; the fusion head
uses the latest Astra vector it has, so a slow API call never blocks the HUD.

## 4. Device matrix

| Device | Cam | Mic | Display | Path | Status |
|---|:-:|:-:|:-:|---|---|
| Any UVC webcam | ✓ | ✓ | - | direct | **supported** |
| Companion-phone WebRTC bridge | ✓ | ✓ | phone | WebRTC/RTMP | **supported** |
| Android XR glasses (Google, Samsung & partners) | ✓ | ✓ | ✓ | Android XR SDK on phone | experimental |
| Google Glass Enterprise Edition 2 | ✓ | ✓ | ✓ | native Android 8.1 app | legacy (sales ended 2023) |
| Ray-Ban Meta / Oakley Meta | ✓ | ✓ | - | Meta wearables toolkit / live-stream | experimental |
| Meta Ray-Ban Display | ✓ | ✓ | ✓ | pending third-party access | planned |
| Vuzix M400 / M4000 | ✓ | ✓ | ✓ | native Android | experimental |
| XREAL One Pro + Eye | ✓ | ✓ | ✓ | USB-C tether | experimental |
| Apple Vision Pro | ✓ | ✓ | ✓ | enterprise camera entitlement | planned |
| Snap Spectacles (5th gen) | ✓ | ✓ | ✓ | Lens Studio | planned |
| Brilliant Labs Frame / Halo | ✓ | ✓ | ✓ | open firmware, BLE | experimental |
| Rokid AR / AI glasses | ✓ | ✓ | ✓ | Rokid SDK | planned |
| RealWear Navigator 520 | ✓ | ✓ | ✓ | native Android | planned |
| Even Realities G1 / G2 | - | ✓ | ✓ | BLE, voice-only mode | planned |

Run `telltale devices` for the live list from [`devices/registry.py`](../src/telltale/devices/registry.py).

> Vendor terms change. Several vendors restrict biometric or face analysis by third-party apps;
> every integration must be re-checked against the current developer agreement before release.

## 4b. Meta hardware notes

| | Ray-Ban Meta / Oakley Meta | Meta Ray-Ban Display |
|---|---|---|
| SoC | Qualcomm AR1 Gen 1 | same family (see iFixit teardown) |
| Camera | 12 MP ultra-wide | 12 MP |
| Mics | 5-mic array | multi-mic array |
| Display | none → audio cue / phone | 600×600 monocular, geometric waveguide |
| Our path | phone live-stream bridge → WebRTC | phone bridge + HUD tile when 3rd-party apps open |
| Constraint | small battery in the arms limits continuous streaming | glued frame; plan for thermal limits |

<p align="center">
  <img src="assets/img/meta_oakley_teardown.jpg" width="49%">
  <img src="assets/img/meta_display_teardown.jpg" width="49%">
</p>

<sub>Photos © iFixit, CC BY-NC-SA 3.0.</sub>

## 5. Output modes

| Device type | How a report is shown |
|---|---|
| HUD glasses | glanceable tile, bottom-right: three bars + score band, auto-hides after 4 s |
| Audio-only glasses | soft tone only when confidence ≥ `low` and score leaves the baseline band |
| Phone | full timeline with evidence and transcript, for review **after** the conversation |

<p align="center"><img src="assets/anim/lens_hud.gif" width="80%"></p>

## 6. Adding a device

1. Add a `DeviceProfile` to `registry.py`.
2. If it can stream to a URL, you are done: use `StreamBridgeAdapter(url=...)`.
3. Otherwise subclass `DeviceAdapter`, implement `connect`, `stream`, `ping`, `render`.
4. Add a fixture recording under `tests/fixtures/devices/<key>/` and a sync test.
