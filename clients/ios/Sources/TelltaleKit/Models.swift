import Foundation

// Mirrors src/telltale/schemas.py on the server.

public enum Confidence: String, Codable, Sendable {
    case insufficient, low, moderate
}

public struct ModalityScore: Codable, Sendable, Equatable {
    public let modality: String
    public let score: Double
    public let weight: Double
}

public struct CueReport: Codable, Sendable, Equatable, Identifiable {
    public var id: Double { tStart }
    public let tStart: Double
    public let tEnd: Double
    public let cueScore: Double
    public let ciLow: Double
    public let ciHigh: Double
    public let confidence: Confidence
    public let modalities: [ModalityScore]
    public let evidence: [String]
    public let transcript: String
    public let disclaimer: String

    enum CodingKeys: String, CodingKey {
        case tStart = "t_start", tEnd = "t_end", cueScore = "cue_score", ciLow = "ci_low", ciHigh = "ci_high"
        case confidence, modalities, evidence, transcript, disclaimer
    }

    /// The HUD never draws "insufficient" reports.
    public var isDisplayable: Bool { confidence != .insufficient }

    public func score(for modality: String) -> Double {
        modalities.first { $0.modality == modality }?.score ?? 0
    }
}

public struct SessionRequest: Codable, Sendable {
    public var device: String
    public var subjectAlias: String
    public var consentMethod: String
    public var context: String

    public init(device: String = "phone_bridge", subjectAlias: String, consentMethod: String = "in_app", context: String = "research") {
        self.device = device
        self.subjectAlias = subjectAlias
        self.consentMethod = consentMethod
        self.context = context
    }

    enum CodingKeys: String, CodingKey {
        case device, context
        case subjectAlias = "subject_alias", consentMethod = "consent_method"
    }
}
