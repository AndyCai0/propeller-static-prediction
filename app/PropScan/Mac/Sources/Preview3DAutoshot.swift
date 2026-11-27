import AppKit
import SwiftUI

/// 三维预览的自动打开（2026-10-11 加，只供核对与截图）：启动时有环境变量 PROPSCAN_PREVIEW3D_OPEN 才做，平时不起作用。
///   PROPSCAN_PREVIEW3D_OPEN    会话文件夹名：启动后另开一个窗口显示它的三维预览
///   PROPSCAN_PREVIEW3D_OTHER   “另一面”的会话文件夹名（可缺）
///   PROPSCAN_PREVIEW3D_SELECT  一开始选中的站位 r/R（可缺）
///   PROPSCAN_PREVIEW3D_BACK    1 = 这一次是反面朝上，0 = 正面朝上（可缺，缺时按 meta.json 备注猜）
///   PROPSCAN_PREVIEW3D_BACKFILL  1 = 打开后立刻对这个会话做“补算三维点”（与界面上的按钮调同一个函数；型号用 PROPSCAN_PREVIEW3D_MODEL，可缺）
/// 截图在外面用 screencapture -l <窗口号> 做；窗口标题固定为“三维预览（自动打开）”，便于找窗口号。
@MainActor
enum Preview3DAutoshot {
    private static var window: NSWindow?

    static func startIfRequested(_ model: AppModel) {
        let env = ProcessInfo.processInfo.environment
        guard window == nil, let name = env["PROPSCAN_PREVIEW3D_OPEN"], !name.isEmpty else { return }
        guard let s = model.sessions.first(where: { $0.name == name }) else {
            NSLog("PropScanMac 三维预览自动打开：没有会话 %@", name)
            return
        }
        let other = env["PROPSCAN_PREVIEW3D_OTHER"].flatMap { o in model.sessions.first { $0.name == o }?.id }
        let sel = env["PROPSCAN_PREVIEW3D_SELECT"].flatMap(Double.init)
        let back = env["PROPSCAN_PREVIEW3D_BACK"].map { $0 == "1" }
        let view = Preview3DView(session: s, initialOther: other, initialSelect: sel, initialBack: back).environmentObject(model)
        let w = NSWindow(contentRect: NSRect(x: 80, y: 80, width: 1500, height: 940), styleMask: [.titled, .closable, .resizable, .miniaturizable],
                         backing: .buffered, defer: false)
        w.title = "三维预览（自动打开）"
        w.contentView = NSHostingView(rootView: view)
        w.isReleasedWhenClosed = false
        w.makeKeyAndOrderFront(nil)
        window = w
        if env["PROPSCAN_PREVIEW3D_BACKFILL"] == "1" {
            Preview3DView.backfillRunner.start(session: s, model: env["PROPSCAN_PREVIEW3D_MODEL"] ?? "", pe0Root: model.pe0Root,
                                               uiucRoot: model.uiucRoot) { NSLog("PropScanMac 补算三维点：%@", Preview3DView.backfillRunner.status) }
        }
    }
}
