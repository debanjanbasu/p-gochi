// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "GoChi",
    platforms: [.iOS(.v16)],
    products: [.library(name: "GoChi", targets: ["GoChi"])],
    targets: [
        .target(
            name: "GoChi",
            path: "Sources/GoChi",
            linkerSettings: [.unsafeFlags(["-L", "/Users/debanjanbasu/MyProjects/p-gochi/gochi-engine/target/aarch64-apple-ios/release", "-lgochi_engine"])]
        )
    ]
)
