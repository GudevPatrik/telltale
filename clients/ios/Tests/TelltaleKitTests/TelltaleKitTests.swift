import XCTest
@testable import TelltaleKit

final class TelltaleKitTests: XCTestCase {
    func testClockSyncRecoversOffset() {
        var cs = ClockSync()
        let trueOff = 3.25
        for k in 0..<16 {
            let t0 = 100.0 + Double(k)
            let delay = 0.01 + 0.02 * Double(k % 3)
            let t1 = t0 - trueOff + delay
            let t2 = t1 + 0.001
            let t3 = t2 + trueOff + delay
            cs.addExchange(t0: t0, t1: t1, t2: t2, t3: t3)
        }
        XCTAssertEqual(cs.offset, trueOff, accuracy: 0.005)
    }

    func testDecodesServerReport() throws {
        let json = #"""
        {"t_start":64,"t_end":68,"cue_score":0.62,"ci_low":0.53,"ci_high":0.71,"confidence":"moderate",
         "modalities":[{"modality":"face","score":0.7,"weight":0.5}],
         "evidence":["lip press"],"transcript":"","disclaimer":""}
        """#
        let r = try JSONDecoder().decode(CueReport.self, from: Data(json.utf8))
        XCTAssertTrue(r.isDisplayable)
        XCTAssertEqual(r.score(for: "face"), 0.7)
        XCTAssertEqual(r.score(for: "voice"), 0)
    }
}
