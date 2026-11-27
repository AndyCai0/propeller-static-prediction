import SwiftUI
import UIKit
import PropScanCore

@main
struct PropScanApp: App {
    var body: some Scene {
        WindowGroup {
            RootView()
                .environmentObject(AppSettings.shared)
        }
    }
}

/// iPad 是标记板显示端：启动直接显示标记板，左上角的按钮进采集主界面（iPad 也有摄像头，采集功能照样能用）。
/// iPhone 启动进采集主界面，主界面里有“标记板显示”入口，方便在手机上看界面。
struct RootView: View {
    @State private var fixtureDismissed = false
    @State private var showBoard = UIDevice.current.userInterfaceIdiom == .pad

    var body: some View {
        #if targetEnvironment(simulator)
        if let mode = CaptureFinishFixture.launchMode, !fixtureDismissed {
            CaptureFinishFixture(mode: mode, onDone: { fixtureDismissed = true })
        } else { normalContent }
        #else
        normalContent
        #endif
    }

    @ViewBuilder private var normalContent: some View {
        if showBoard {
            BoardDisplayView(onExit: { showBoard = false })
        } else {
            HomeView(openBoard: { showBoard = true })
        }
    }
}
