import SwiftUI
import PropScanCore

/// A separate page inside the capture cover. Only the user dismisses the finished session.
struct CaptureFinishView: View {
    let rows: [CaptureFinishPipeline.Row]
    let complete: Bool
    let sessionName: String
    var fixture = false
    let onDone: () -> Void

    private var failures: Int {
        rows.filter { if case .finished(.failed) = $0.state { return true }; return false }.count
    }
    private var title: String {
        complete ? (failures == 0 ? "采集收尾完成" : "收尾已结束，有事项未完成") : "正在完成采集"
    }
    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 24) {
                    VStack(alignment: .leading, spacing: 8) {
                        Text(title).font(.title2.bold()).accessibilityIdentifier("captureFinish.title")
                        Text(complete ? "请查看各步结果，点“完成”返回。" : "请保持 App 在前台，等待文件保存和传输收尾。")
                            .font(.subheadline).foregroundStyle(.secondary)
                        if !sessionName.isEmpty {
                            Text(sessionName).font(.caption).foregroundStyle(.secondary).textSelection(.enabled)
                        }
                        if fixture {
                            Text("模拟器演示 · 不使用相机，不写入会话")
                                .font(.caption).foregroundStyle(.orange)
                        }
                    }
                    VStack(spacing: 0) {
                        ForEach(Array(rows.enumerated()), id: \.element.id) { index, row in
                            stepRow(row, last: index == rows.count - 1)
                        }
                    }
                    Text("Mac 接收确认不表示重建完成，重建进度请在 Mac 查看。")
                        .font(.footnote).foregroundStyle(.secondary)
                }
                .padding(24)
                .frame(maxWidth: 680, alignment: .leading)
                .frame(maxWidth: .infinity)
            }
            .safeAreaInset(edge: .bottom) {
                Button("完成", action: onDone)
                    .font(.headline)
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
                    .buttonStyle(.borderedProminent)
                    .disabled(!complete)
                    .accessibilityIdentifier("captureFinish.done")
                    .padding(.horizontal, 24).padding(.vertical, 12)
                    .background(.bar)
            }
            .navigationTitle("结束采集")
            .navigationBarTitleDisplayMode(.inline)
        }
        .interactiveDismissDisabled()
    }

    private func stepRow(_ row: CaptureFinishPipeline.Row, last: Bool) -> some View {
        HStack(alignment: .top, spacing: 14) {
            VStack(spacing: 6) {
                stateIcon(row.state).frame(width: 28, height: 28)
                if !last { Rectangle().fill(.quaternary).frame(width: 2).frame(minHeight: 34) }
            }
            VStack(alignment: .leading, spacing: 5) {
                Text(row.title).font(.headline)
                Text(detail(row.state)).font(.subheadline)
                    .foregroundStyle(isFailure(row.state) ? Color.red : Color.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.bottom, last ? 0 : 24)
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
        .accessibilityIdentifier("captureFinish.step.\(row.id)")
    }

    @ViewBuilder private func stateIcon(_ state: CaptureFinishPipeline.State) -> some View {
        switch state {
        case .pending: Image(systemName: "circle").foregroundStyle(.tertiary)
        case .running: ProgressView().controlSize(.regular)
        case .finished(.completed): Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
        case .finished(.skipped): Image(systemName: "minus.circle").foregroundStyle(.secondary)
        case .finished(.failed): Image(systemName: "xmark.circle.fill").foregroundStyle(.red)
        }
    }
    private func isFailure(_ state: CaptureFinishPipeline.State) -> Bool {
        if case .finished(.failed) = state { return true }; return false
    }
    private func detail(_ state: CaptureFinishPipeline.State) -> String {
        switch state {
        case .pending: return "等待前一步完成"
        case .running: return "正在处理…"
        case .finished(.completed(let text)), .finished(.failed(let text)): return text
        case .finished(.skipped(let text)): return "已跳过 · " + text
        }
    }
}

#if targetEnvironment(simulator)
/// Explicit launch fixture only; no timer advances and no camera/network/session creation.
/// -PropScanFinishCheck running|success|failure|offline
struct CaptureFinishFixture: View {
    let mode: String
    let onDone: () -> Void
    var body: some View {
        CaptureFinishView(rows: rows, complete: mode != "running", sessionName: "APC 11x5 · 界面检查", fixture: true, onDone: onDone)
    }
    private var rows: [CaptureFinishPipeline.Row] {
        let steps = [("source", "停止采集并接收最后一帧"), ("frames", "保存普通帧与深度"),
                     ("raw", "完成原始视频、深度与运动记录"), ("coverage", "保存最终视角覆盖"),
                     ("live", "补发实时数据并等待 Mac 确认"), ("jpeg", "完成普通实时流发送"),
                     ("manifest", "记录本次收尾结果")]
        return steps.enumerated().map { i, step in
            var state: CaptureFinishPipeline.State = .finished(.completed("此步骤已完成（演示）"))
            if mode == "running", i >= 2 { state = i == 2 ? .running : .pending }
            else if mode == "failure", i == 2 { state = .finished(.failed("视频收尾失败：存储空间不足（演示）")) }
            else if mode == "offline", i == 4 { state = .finished(.failed("未连接 Mac，未取得接收确认；本地文件保留，可稍后传输")) }
            else if i == 4 { state = .finished(.completed("接收端已确认；重建进度请在 Mac 查看")) }
            else if i == 5 { state = .finished(.skipped("本次未启用普通实时流")) }
            return .init(id: step.0, title: step.1, state: state)
        }
    }
    static var launchMode: String? {
        let args = ProcessInfo.processInfo.arguments
        guard let i = args.firstIndex(of: "-PropScanFinishCheck"), args.indices.contains(i + 1),
              ["running", "success", "failure", "offline"].contains(args[i + 1]) else { return nil }
        return args[i + 1]
    }
}
#endif
