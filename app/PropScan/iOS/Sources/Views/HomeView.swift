import SwiftUI
import PropScanCore

struct HomeView: View {
    @EnvironmentObject var settings: AppSettings
    /// 切到标记板显示界面（由 RootView 提供）。
    var openBoard: () -> Void = {}

    var body: some View {
        NavigationStack {
            List {
                Section("采集") {
                    NavigationLink("新建会话") { NewSessionView() }
                }
                Section {
                    Button("标记板显示") { openBoard() }
                } header: {
                    Text("标记板")
                } footer: {
                    Text("iPad 平放在桨下面当标记板用：全屏按物理尺寸显示 8×6 个 22 mm 的 ArUco 标记（含白边 230×174 mm）。iPad 上 App 启动时直接进这个界面；在 iPhone 上屏幕放不下整块板，只用来看界面。")
                }
                Section("已录制会话") {
                    NavigationLink("会话列表") { SessionListView() }
                }
                Section("设置") {
                    NavigationLink("设置") { SettingsView() }
                }
                Section("设备检查") {
                    availabilityRow("后置路（ARKit + LiDAR）", RearARSource.availability())
                    availabilityRow("前置路（ARKit 人脸追踪配置）", FrontARSource.availability())
                    availabilityRow("前置路（AVFoundation TrueDepth）", FrontAVSource.availability())
                    LabeledContent("设备", value: DeviceInfo.hardwareIdentifier)
                    LabeledContent("系统", value: DeviceInfo.osVersion)
                }
            }
            .navigationTitle("PropScan")
        }
    }

    private func availabilityRow(_ title: String, _ a: SourceAvailability) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
            Text(a.message ?? "可用")
                .font(.caption)
                .foregroundStyle(a.message == nil ? Color.green : Color.red)
        }
    }
}
