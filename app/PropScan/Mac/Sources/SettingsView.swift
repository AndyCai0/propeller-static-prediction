import SwiftUI
import PropScanCore

struct SettingsView: View {
    @EnvironmentObject var model: AppModel
    /// 实时建模的 Vision 输入（LiveRecon.Keys.visionJPEG）：默认先把裁剪图编成内存 JPEG，与流水线的做法一致
    @AppStorage("ps.liveReconVisionJPEG") private var reconVisionJPEG = true

    var body: some View {
        Form {
            pathRow("导入文件夹（接收与会话列表）", text: $model.importDir, dirOnly: true)
            pathRow("流水线文件夹（含 reconstruct.py 与 .venv）", text: $model.pipelineDir, dirOnly: true)
            pathRow("APC PE0 目录", text: $model.pe0Root, dirOnly: true)
            pathRow("UIUC propDB 目录（含 volume-*）", text: $model.uiucRoot, dirOnly: true)
            Section("实时建模") {
                Toggle("Vision 先把裁剪图编成内存 JPEG 再分割（与流水线一致；关掉则直接交像素，每个视角快约 25 ms）", isOn: $reconVisionJPEG)
                Text("下一次采集起生效。开关“边收边算”在实时接收页面。").font(.caption).foregroundStyle(.secondary)
            }
            Section {
                Text("接收端口固定 \(FrameReceiver.port)，Bonjour 服务 \(FrameReceiver.serviceType)。流水线 python：\(model.pythonURL.path)")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding()
        .frame(width: 640)
    }

    @ViewBuilder
    private func pathRow(_ label: String, text: Binding<String>, dirOnly: Bool) -> some View {
        HStack {
            TextField(label, text: text).textFieldStyle(.roundedBorder)
            Button("选择…") { model.chooseFile(title: label, dirOnly: dirOnly) { text.wrappedValue = $0 } }
        }
    }
}
