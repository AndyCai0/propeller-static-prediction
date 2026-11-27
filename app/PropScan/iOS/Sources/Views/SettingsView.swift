import SwiftUI
import PropScanCore

/// I8 设置。
struct SettingsView: View {
    @EnvironmentObject var settings: AppSettings
    @State private var portText = ""

    var body: some View {
        Form {
            Section("采集") {
                Picker("目标帧率", selection: $settings.targetFPS) {
                    Text("10 fps").tag(10)
                    Text("15 fps").tag(15)
                }
                Toggle("后置路在手机上另存 JPEG 帧（frames/）", isOn: $settings.rearJPEG)
                Text("默认关。关掉时手机只存原始记录（raw/）并实时发给 Mac，每秒 10 帧的 JPEG 由 Mac 实时接收时生成；没有连上 Mac 的会话，在 Mac 上用 pipeline/tools/extract_raw.py --mac-rule 从 raw/ 生成。打开会在每次抽帧时多做一次 4K JPEG 编码。前置路总是存 JPEG。")
                    .font(.caption)
                VStack(alignment: .leading) {
                    Text(String(format: "JPEG 质量 %.2f", settings.jpegQuality))
                    Slider(value: $settings.jpegQuality, in: 0.3...0.95, step: 0.05)
                }
                Toggle("保存置信度（后置路）", isOn: $settings.saveConfidence)
                Toggle("屏幕预览", isOn: $settings.previewEnabled)
            }
            Section("原始记录") {
                Toggle("保存全部视频帧与深度（调试用）", isOn: $settings.rawRecording)
                Toggle("后置路用 4K 视频", isOn: $settings.prefer4K)
                Toggle("采集时把全部数据实时发到 Mac", isOn: $settings.liveRawStreaming)
                Toggle("实时发送的视频先压缩（HEVC）", isOn: $settings.liveCompressed)
                    .disabled(!settings.liveRawStreaming)
                Text("压缩后 4K 30 fps 约 10 MB/s，数据线和 Wi-Fi 都能传，Mac 端把收到的视频原样存盘。关掉压缩则发未压缩画面，约 380 MB/s，只能走数据线，Mac 端存成 ProRes。")
                    .font(.caption)
                Text("打开后每次采集另存 raw/：不抽稀的 HEVC 视频、每份深度、IMU 与操作事件，供 Mac 端离线重放。帧率取设备在该格式下支持的最高值。4K 60 fps 每分钟约 1 GB，用数据线从「文件」或访达拷到 Mac，不要走压缩导出。4K 是 16:9，视场比 4:3 的 1920×1440 窄。")
                    .font(.caption)
            }
            Section("前置路方式") {
                Picker("前置路", selection: $settings.frontMode) {
                    ForEach(AppSettings.FrontMode.allCases) { m in Text(m.displayName).tag(m) }
                }
                .pickerStyle(.inline)
                .labelsHidden()
                Text("首选 ARKit 人脸追踪配置，能同时给出位姿。若采集时提示 capturedDepthData 为空，切换到 AVFoundation 备用路径；备用路径没有位姿，pose_arkit 写 null，由 Mac 端按标记解算。")
                    .font(.caption)
            }
            Section("Mac 端连接") {
                Toggle("实时流", isOn: $settings.streamingEnabled)
                TextField("Mac 地址（留空则 Bonjour 自动发现）", text: $settings.manualHost)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                TextField("端口", text: $portText)
                    .keyboardType(.numberPad)
                    .onChange(of: portText) { _, v in
                        if let p = Int(v), p > 0, p < 65536 { settings.manualPort = p }
                    }
                Text("Bonjour 服务类型 _propscan._tcp。手动地址只在同一 Wi-Fi 下 Bonjour 找不到时用，端口要与 Mac 端一致。")
                    .font(.caption)
            }
        }
        .navigationTitle("设置")
        .onAppear { portText = String(settings.manualPort) }
    }
}
