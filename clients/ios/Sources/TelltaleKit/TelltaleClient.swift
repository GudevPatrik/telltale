import Foundation

public enum TelltaleError: Error, Sendable {
    case consentRefused(String)
    case http(Int)
    case notConnected
}

/// Async client for the TELLTALE server. Reports arrive as an AsyncStream,
/// so SwiftUI views can simply `for await` over them.
public actor TelltaleClient {
    private let baseURL: URL
    private let session: URLSession
    private var socket: URLSessionWebSocketTask?
    private var continuation: AsyncStream<CueReport>.Continuation?
    public private(set) var sessionID: String?
    public private(set) var clock = ClockSync()

    public init(baseURL: URL, session: URLSession = .shared) {
        self.baseURL = baseURL
        self.session = session
    }

    public func openSession(_ req: SessionRequest) async throws -> String {
        var r = URLRequest(url: baseURL.appendingPathComponent("v1/sessions"))
        r.httpMethod = "POST"
        r.setValue("application/json", forHTTPHeaderField: "Content-Type")
        r.httpBody = try JSONEncoder().encode(req)
        let (data, resp) = try await session.data(for: r)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        if code == 403 { throw TelltaleError.consentRefused(String(decoding: data, as: UTF8.self)) }
        guard (200..<300).contains(code) else { throw TelltaleError.http(code) }
        let id = try JSONDecoder().decode([String: String].self, from: data)["session_id"] ?? ""
        sessionID = id
        return id
    }

    /// Connects the WebSocket and returns the stream of live reports.
    public func reports() throws -> AsyncStream<CueReport> {
        guard let id = sessionID else { throw TelltaleError.notConnected }
        var comps = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)!
        comps.scheme = comps.scheme == "https" ? "wss" : "ws"
        comps.path = "/v1/sessions/\(id)/stream"
        let task = session.webSocketTask(with: comps.url!)
        socket = task
        task.resume()
        let (stream, cont) = AsyncStream<CueReport>.makeStream(bufferingPolicy: .bufferingNewest(64))
        continuation = cont
        Task { await receiveLoop() }
        return stream
    }

    private func receiveLoop() async {
        guard let task = socket else { return }
        while true {
            guard let msg = try? await task.receive() else { continuation?.finish(); return }
            guard case .string(let text) = msg, let data = text.data(using: .utf8) else { continue }
            if let pong = try? JSONDecoder().decode(Pong.self, from: data), pong.kind == "pong" {
                clock.addExchange(t0: pong.t0, t1: pong.t1, t2: pong.t2, t3: Self.now())
            } else if let report = try? JSONDecoder().decode(CueReport.self, from: data) {
                continuation?.yield(report)
            }
        }
    }

    public func ping() async {
        let t = Self.now()
        try? await socket?.send(.string(#"{"kind":"ping","t":\#(t),"t0":\#(t)}"#))
    }

    public func sendVideo(tDevice: Double, bgr: Data, width: Int, height: Int) async throws {
        try await send(["kind": "video", "t": tDevice, "data": bgr.base64EncodedString(), "w": width, "h": height])
    }

    public func sendAudio(tDevice: Double, pcmFloat32: Data) async throws {
        try await send(["kind": "audio", "t": tDevice, "data": pcmFloat32.base64EncodedString()])
    }

    private func send(_ obj: [String: Any]) async throws {
        guard let socket else { throw TelltaleError.notConnected }
        let data = try JSONSerialization.data(withJSONObject: obj)
        try await socket.send(.string(String(decoding: data, as: UTF8.self)))
    }

    public func baselineDone() async throws { try await post("baseline/done") }

    /// Stops analysis; the server discards buffered media.
    public func withdrawConsent() async throws {
        try await post("consent/withdraw")
        socket?.cancel(with: .normalClosure, reason: nil)
        continuation?.finish()
    }

    private func post(_ path: String) async throws {
        guard let id = sessionID else { throw TelltaleError.notConnected }
        var r = URLRequest(url: baseURL.appendingPathComponent("v1/sessions/\(id)/\(path)"))
        r.httpMethod = "POST"
        _ = try await session.data(for: r)
    }

    static func now() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e9 }

    private struct Pong: Decodable { let kind: String; let t0: Double; let t1: Double; let t2: Double }
}
