"""Catalogue of target wearables.

`status` reflects what is tested: only `webcam` and the generic WebRTC/RTMP bridges are
implemented and tested in this repository today. Everything else is a
profile describing *how* we intend to integrate, tracked in ROADMAP.md.
Vendor SDK names are hints. Check each vendor's current developer terms,
some restrict camera access or third-party biometric processing.
"""

from __future__ import annotations

from telltale.devices.base import DeviceProfile

PROFILES: dict[str, DeviceProfile] = {
    p.key: p
    for p in [
        DeviceProfile("webcam", "Any UVC webcam + mic", "generic", True, True, False,
                      "usb_uvc", ("phone", "none"), "supported",
                      "Reference capture path used for data collection and tests."),
        DeviceProfile("phone_bridge", "Companion-phone WebRTC bridge", "TELLTALE", True, True, False,
                      "webrtc_bridge", ("phone", "audio", "haptic"), "supported",
                      "Any glasses that can live-stream to a phone app are relayed over WebRTC."),
        DeviceProfile("android_xr", "Android XR glasses (Google / Samsung & partners)", "Google",
                      True, True, True, "sdk_stream", ("hud", "audio"), "experimental",
                      "Primary HUD target. Camera frames via Android XR / Jetpack XR APIs on the "
                      "paired phone; results drawn as a glanceable tile.",
                      "Android XR SDK, Jetpack Compose for XR"),
        DeviceProfile("google_glass_ee2", "Google Glass Enterprise Edition 2", "Google",
                      True, True, True, "sdk_stream", ("hud", "audio"), "legacy",
                      "Sold until 2023, still deployed in enterprise fleets. Runs AOSP-based "
                      "Android, so the TELLTALE Android client side-loads directly.",
                      "Android 8.1 (AOSP), Camera2 API"),
        DeviceProfile("meta_rayban", "Ray-Ban Meta / Oakley Meta glasses", "Meta",
                      True, True, False, "sdk_stream", ("audio", "phone"), "experimental",
                      "No display: results are delivered as a discreet audio tone or on the phone. "
                      "Camera/mic access via Meta's wearables device-access toolkit where "
                      "available, else the phone live-stream bridge.",
                      "Meta Wearables Device Access Toolkit"),
        DeviceProfile("meta_display", "Meta Ray-Ban Display", "Meta", True, True, True,
                      "sdk_stream", ("hud", "haptic"), "planned",
                      "Monocular display + neural wristband; HUD tile once third-party apps open up."),
        DeviceProfile("vuzix_m400", "Vuzix M400 / M4000", "Vuzix", True, True, True,
                      "sdk_stream", ("hud", "audio"), "experimental",
                      "Enterprise Android monocular; native client like Glass EE2."),
        DeviceProfile("xreal", "XREAL One Pro + Eye camera", "XREAL", True, True, True,
                      "usb_uvc", ("hud",), "experimental",
                      "Tethered over USB-C; camera module exposed to the host device."),
        DeviceProfile("vision_pro", "Apple Vision Pro", "Apple", True, True, True,
                      "sdk_stream", ("hud",), "planned",
                      "Main-camera access requires Apple's enterprise entitlement; "
                      "intended for lab/interview-room use only."),
        DeviceProfile("snap_spectacles", "Snap Spectacles (5th gen)", "Snap", True, True, True,
                      "sdk_stream", ("hud",), "planned", "Lens Studio + Camera Kit pipeline."),
        DeviceProfile("brilliant_frame", "Brilliant Labs Frame / Halo", "Brilliant Labs",
                      True, True, True, "wifi_direct", ("hud",), "experimental",
                      "Open-source firmware; low-res camera, good for gesture + voice streams."),
        DeviceProfile("rokid", "Rokid AR / AI glasses", "Rokid", True, True, True,
                      "sdk_stream", ("hud", "audio"), "planned", ""),
        DeviceProfile("realwear", "RealWear Navigator 520", "RealWear", True, True, True,
                      "sdk_stream", ("hud", "audio"), "planned",
                      "Ruggedised Android HMD for industrial training scenarios."),
        DeviceProfile("even_g1", "Even Realities G1/G2", "Even Realities", False, True, True,
                      "sdk_stream", ("hud",), "planned",
                      "No camera: voice + language only, or paired with a phone/webcam video feed."),
    ]
}


def get_profile(key: str) -> DeviceProfile:
    try:
        return PROFILES[key]
    except KeyError as e:
        raise KeyError(f"Unknown device '{key}'. Known: {', '.join(PROFILES)}") from e
