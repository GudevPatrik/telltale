// swift-tools-version:5.10
import PackageDescription

let package = Package(
    name: "TelltaleKit",
    platforms: [.iOS(.v17), .macOS(.v14), .visionOS(.v1)],
    products: [.library(name: "TelltaleKit", targets: ["TelltaleKit"])],
    targets: [
        .target(name: "TelltaleKit"),
        .testTarget(name: "TelltaleKitTests", dependencies: ["TelltaleKit"]),
    ]
)
