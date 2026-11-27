import SwiftUI
import PropScanCore

@main
struct PropScanMacApp: App {
    @StateObject private var model = AppModel()

    var body: some Scene {
        WindowGroup {
            ContentView()
                .environmentObject(model)
                .frame(minWidth: 1100, minHeight: 700)
                .onAppear { Preview3DAutoshot.startIfRequested(model) }   // 只在设了 PROPSCAN_PREVIEW3D_OPEN 时打开（核对、截图用）
        }
        .commands {
            CommandGroup(after: .newItem) {
                Button("重新扫描会话") { model.scanSessions() }
                    .keyboardShortcut("r", modifiers: [.command])
                Button("导入会话文件夹…") { model.importFolders() }
                    .keyboardShortcut("i", modifiers: [.command])
            }
        }
        Settings {
            SettingsView().environmentObject(model)
        }
    }
}
