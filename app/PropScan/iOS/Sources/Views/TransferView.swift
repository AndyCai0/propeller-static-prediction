import SwiftUI
import PropScanCore

/// 把一个会话传到 Mac 端，或只测速。传的过程中 App 要留在前台：切到后台后系统会暂停网络传输。
struct TransferView: View {
    let job: TransferController.Job
    let title: String
    @EnvironmentObject var settings: AppSettings
    @Environment(\.dismiss) private var dismiss
    @StateObject private var controller = TransferController()
    @State private var wiredOnly = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    Toggle("只用数据线（不走 Wi-Fi）", isOn: $wiredOnly)
                        .disabled(controller.running)
                    Text("关着时由系统选通路，两条都通时不一定选数据线。要量数据线的速度就打开它；也可以直接关掉手机的 Wi-Fi。实际用的接口显示在下面。")
                        .font(.caption).foregroundStyle(.secondary)
                }
                Section("进度") {
                    let p = controller.progress
                    Text(p.stateText.isEmpty ? "未开始" : p.stateText)
                    if p.bytesTotal > 0 {
                        ProgressView(value: p.fraction)
                        row("已传", "\(ByteCountFormatter.string(fromByteCount: p.bytesDone, countStyle: .file)) / \(ByteCountFormatter.string(fromByteCount: p.bytesTotal, countStyle: .file))")
                        row("文件", "\(p.filesDone) / \(p.filesTotal)")
                        row("最近一秒", TransferProgress.rateText(p.recentBytesPerSecond))
                        row("平均", TransferProgress.rateText(p.averageBytesPerSecond))
                        row("网络接口", p.interface.isEmpty ? "—" : p.interface)
                    }
                }
                if !controller.resultText.isEmpty {
                    Section("结果") {
                        Text(controller.resultText).foregroundStyle(controller.failed ? .red : .primary)
                    }
                }
                Section {
                    if controller.running {
                        Button("取消", role: .destructive) { controller.cancel() }
                    } else {
                        Button(controller.resultText.isEmpty ? "开始" : "再来一次") {
                            controller.start(job, manualHost: settings.manualHost.trimmingCharacters(in: .whitespaces), manualPort: settings.manualPort, wiredOnly: wiredOnly)
                        }
                    }
                    Text("Mac 端先打开 PropScanMac。传的过程中这个画面要留在前台。无压缩 4K 30 fps 需要约 373 MB/s，可以拿这里的平均速度去比。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .navigationTitle(title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button("关闭") { dismiss() }.disabled(controller.running)
                }
            }
            .interactiveDismissDisabled(controller.running)
        }
    }

    private func row(_ k: String, _ v: String) -> some View {
        HStack { Text(k).foregroundStyle(.secondary); Spacer(); Text(v).monospacedDigit() }
    }
}
