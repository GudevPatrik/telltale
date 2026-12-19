# TelltaleKit (Swift)

Swift package for iPhone, iPad and Vision Pro.

* `TelltaleClient`: actor with `openSession`, an `AsyncStream<CueReport>` of live reports, media upload, `withdrawConsent()`.
* `ClockSync`: same offset/drift estimate as the Rust and Kotlin clients.
* `HUDCard`: SwiftUI tile, usable as a visionOS ornament.

```swift
let client = TelltaleClient(baseURL: URL(string: "http://192.168.1.20:8080")!)
_ = try await client.openSession(SessionRequest(subjectAlias: "p017"))
for await report in try await client.reports() {
    print(report.cueScore, report.confidence)
}
```

`swift test` runs the unit tests.
