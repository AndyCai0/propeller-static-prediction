import SwiftUI
import PropScanCore

/// I6 会话列表与导出：把会话文件夹压成 zip 后用系统共享面板发出（AirDrop、文件、邮件），或直接传到 Mac 端 PropScanMac。
struct SessionListView: View {
    @State private var entries: [SessionStore.Entry] = []
    @State private var zipURL: URL?
    @State private var showShare = false
    @State private var working: String?
    @State private var error: String?
    @State private var transfer: TransferItem?

    struct TransferItem: Identifiable {
        let id = UUID()
        let job: TransferController.Job
        let title: String
    }

    var body: some View {
        List {
            if entries.isEmpty {
                Text("还没有会话。").foregroundStyle(.secondary)
            }
            ForEach(entries) { e in
                VStack(alignment: .leading, spacing: 4) {
                    Text(e.id).font(.headline)
                    if let m = e.meta {
                        Text("\(m.prop_model.isEmpty ? "未填型号" : m.prop_model)，\(m.route == "rear" ? "后置路" : "前置路")，\(m.device)，\(m.os_version)")
                            .font(.caption)
                        if !m.notes.isEmpty { Text(m.notes).font(.caption).foregroundStyle(.secondary) }
                    }
                    Text("\(e.frameCount) 帧，\(SessionStore.formatBytes(e.bytes))")
                        .font(.caption)
                    HStack {
                        Button("传到 Mac") { transfer = TransferItem(job: .session(e.url), title: e.id) }
                            .buttonStyle(.borderedProminent)
                            .disabled(working != nil)
                        Button(working == e.id ? "打包中" : "导出 zip") { export(e) }
                            .buttonStyle(.bordered)
                            .disabled(working != nil)
                        Button("删除", role: .destructive) {
                            SessionStore.delete(e)
                            reload()
                        }
                        .buttonStyle(.bordered)
                    }
                }
                .padding(.vertical, 4)
            }
            if let error {
                Text(error).foregroundStyle(.red)
            }
            Section("测速") {
                Button("只测速：向 Mac 发送 4 GB 空数据（Mac 端不保存）") {
                    transfer = TransferItem(job: .speedTest(bytes: 4 << 30), title: "测速")
                }
            }
            Section("说明") {
                Text("会话文件夹也可以在「文件」App 的「我的 iPhone › PropScan › Sessions」里看到，或用 Mac 访达连接 iPhone 后拷出。")
                    .font(.caption)
            }
        }
        .navigationTitle("会话列表")
        .onAppear(perform: reload)
        .sheet(isPresented: $showShare) {
            if let zipURL { ActivityView(items: [zipURL]) }
        }
        .sheet(item: $transfer) { t in
            TransferView(job: t.job, title: t.title)
        }
    }

    private func reload() { entries = SessionStore.list() }

    private func export(_ e: SessionStore.Entry) {
        working = e.id
        error = nil
        DispatchQueue.global(qos: .userInitiated).async {
            do {
                let url = try SessionStore.makeZip(of: e.url)
                DispatchQueue.main.async {
                    zipURL = url
                    working = nil
                    showShare = true
                }
            } catch {
                DispatchQueue.main.async {
                    self.error = "打包失败：\(error.localizedDescription)"
                    working = nil
                }
            }
        }
    }
}

struct ActivityView: UIViewControllerRepresentable {
    let items: [Any]
    func makeUIViewController(context: Context) -> UIActivityViewController {
        UIActivityViewController(activityItems: items, applicationActivities: nil)
    }
    func updateUIViewController(_ uiViewController: UIActivityViewController, context: Context) {}
}
