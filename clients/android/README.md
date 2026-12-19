# TELLTALE companion (Android, Kotlin)

Bridges smart glasses to the TELLTALE server and shows the HUD tile.

* `capture/GlassesSource.kt`: source interface; `PhoneCameraSource` uses CameraX and `AudioRecord`. Vendor glasses implement the same interface with their own SDK.
* `net/TelltaleSocket.kt`: session creation, WebSocket upstream of frames and audio, live `CueReport` flow, clock-sync pings.
* `sync/ClockSync.kt`: same offset/drift estimate as `edge/src/clock.rs`.
* `consent/ConsentGate.kt`: refuses blocked contexts, missing consent or a disabled recording light before the camera opens.
* `hud/HudTile.kt`: Jetpack Compose version of the lens tile.
* `Bridge.kt`: ties source, socket and pings together; stops and withdraws consent if the recording light goes off.

Open in Android Studio, or run `gradle testDebugUnitTest`. Set the server address in `app/build.gradle.kts` (`TELLTALE_SERVER`).
