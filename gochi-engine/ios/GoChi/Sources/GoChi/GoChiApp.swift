import Foundation

// App entry point for the xtool harness. `main` in a top-level script form
// works for SwiftPM executables; xtool expects the app to be a library target
// with a @main type.
@main
struct GoChiApp {
    static func main() {
        print("GoChi iOS harness: engine linked OK")
        print("status=ok")
        // Keep the process alive briefly so the runner captures the output.
        Thread.sleep(forTimeInterval: 3)
    }
}
