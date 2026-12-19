#if canImport(SwiftUI)
import SwiftUI

/// The glanceable tile, same layout as docs/assets/anim/lens_hud.gif.
/// On visionOS it can be attached to a window ornament; on iPhone it mirrors
/// what HUD glasses show. Renders nothing for insufficient-confidence reports.
public struct HUDCard: View {
    let report: CueReport?

    public init(report: CueReport?) { self.report = report }

    public var body: some View {
        if let r = report, r.isDisplayable {
            VStack(alignment: .leading, spacing: 8) {
                HStack(spacing: 6) {
                    Circle().fill(.orange).frame(width: 8, height: 8)
                    Text("TELLTALE").font(.headline).foregroundStyle(.white)
                    Spacer()
                    Text("ASTRA 6.3").font(.caption2.bold())
                        .padding(.horizontal, 8).padding(.vertical, 3)
                        .background(.white.opacity(0.12), in: Capsule())
                        .foregroundStyle(Color(red: 0.82, green: 0.66, blue: 1))
                }
                bar("FACE", r.score(for: "face"), Color(red: 0.82, green: 0.66, blue: 1))
                bar("VOICE", r.score(for: "voice"), Color(red: 0.47, green: 0.75, blue: 1))
                bar("GESTURE", r.score(for: "gesture"), Color(red: 0.49, green: 0.91, blue: 0.53))
                HStack(alignment: .lastTextBaseline) {
                    Text(String(format: "%.2f", r.cueScore)).font(.system(size: 34, weight: .bold)).foregroundStyle(.white)
                    Text("cue score · \(r.confidence.rawValue)").font(.caption).foregroundStyle(.orange)
                }
                if !r.evidence.isEmpty {
                    Text(r.evidence.prefix(2).joined(separator: " · ")).font(.caption).foregroundStyle(.white.opacity(0.85))
                }
            }
            .padding(16)
            .frame(width: 260)
            .background(.ultraThinMaterial, in: RoundedRectangle(cornerRadius: 20))
            .animation(.easeOut(duration: 0.3), value: r)
        }
    }

    private func bar(_ label: String, _ value: Double, _ color: Color) -> some View {
        HStack {
            Text(label).font(.system(size: 10, weight: .semibold)).foregroundStyle(.white.opacity(0.8)).frame(width: 60, alignment: .leading)
            GeometryReader { g in
                ZStack(alignment: .leading) {
                    Capsule().fill(.white.opacity(0.12))
                    Capsule().fill(color).frame(width: g.size.width * min(max(value, 0), 1))
                }
            }.frame(height: 6)
        }
    }
}
#endif
