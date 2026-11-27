import AppKit
import Foundation
import PropScanCore
import UniformTypeIdentifiers

/// 全局状态：设置、接收器、会话列表、流水线。
@MainActor
final class AppModel: ObservableObject {
    enum Keys {
        static let importDir = "ps.importDir"
        static let pipelineDir = "ps.pipelineDir"
        static let pe0Root = "ps.pe0Root"
        static let uiucRoot = "ps.uiucRoot"
    }

    static let defaultRepo = NSString(string: "~/Desktop/Study/2026S2C/AERO2711").expandingTildeInPath
    static let defaultImportDir = NSString(string: "~/Documents/PropScan/sessions").expandingTildeInPath

    @Published var importDir: String { didSet { UserDefaults.standard.set(importDir, forKey: Keys.importDir); receiver.importRoot = URL(fileURLWithPath: importDir); transfer.root = URL(fileURLWithPath: importDir); live.importRoot = URL(fileURLWithPath: importDir); scanSessions() } }
    @Published var pipelineDir: String { didSet { UserDefaults.standard.set(pipelineDir, forKey: Keys.pipelineDir) } }
    @Published var pe0Root: String { didSet { UserDefaults.standard.set(pe0Root, forKey: Keys.pe0Root) } }
    @Published var uiucRoot: String { didSet { UserDefaults.standard.set(uiucRoot, forKey: Keys.uiucRoot) } }

    @Published var sessions: [SessionInfo] = []
    @Published var selection: NavItem? = .live
    @Published var scanError: String?
    @Published var compareWith: SessionInfo?

    let receiver: FrameReceiver
    let pipeline = PipelineRunner()

    // 文件传输（采集结束后 iPhone 把会话文件夹传过来）。收发协议在 PropScanCore 的 SessionTransfer.swift。
    let transfer: TransferReceiver
    /// 实时采集：iPhone 经数据线实时发来全部数据，Mac 端存盘、找桨、统计覆盖（LiveCapture.swift）。
    let live: LiveCapture
    @Published var transferState = "未启动"
    @Published var transferProgress: TransferProgress?
    @Published var transferHistory: [String] = []

    enum NavItem: Hashable {
        case live
        case session(String)
    }

    init() {
        let ud = UserDefaults.standard
        let env = ProcessInfo.processInfo.environment
        let imp = ud.string(forKey: Keys.importDir) ?? Self.defaultImportDir
        importDir = imp
        pipelineDir = env["PROPSCAN_PIPELINE_DIR"] ?? ud.string(forKey: Keys.pipelineDir) ?? (Self.defaultRepo + "/app/PropScan/pipeline")
        pe0Root = ud.string(forKey: Keys.pe0Root) ?? (Self.defaultRepo + "/notes/datasets/APC_official/PE0-FILES_WEB")
        uiucRoot = ud.string(forKey: Keys.uiucRoot) ?? (Self.defaultRepo + "/notes/datasets/UIUC_propDB/UIUC-propDB")
        receiver = FrameReceiver(importRoot: URL(fileURLWithPath: imp))
        transfer = TransferReceiver(root: URL(fileURLWithPath: imp))
        live = LiveCapture(importRoot: URL(fileURLWithPath: imp))
        try? FileManager.default.createDirectory(atPath: imp, withIntermediateDirectories: true)
        receiver.onSessionEnded = { [weak self] in self?.scanSessions() }
        receiver.start()
        startTransferReceiver()
        scanSessions()
    }

    private func startTransferReceiver() {
        transfer.onState = { [weak self] s in
            NSLog("PropScanMac transfer: %@", s)
            Task { @MainActor in self?.transferState = s }
        }
        transfer.onProgress = { [weak self] p in Task { @MainActor in self?.transferProgress = p } }
        transfer.onFinished = { [weak self] ack, url in
            Task { @MainActor in
                guard let self else { return }
                let rate = ack.seconds > 0 ? Double(ack.bytes) / ack.seconds : 0
                let time = DateFormatter.localizedString(from: Date(), dateStyle: .none, timeStyle: .medium)
                let what = url.map { "会话 \($0.lastPathComponent)" } ?? "测速"
                let size = ByteCountFormatter.string(fromByteCount: ack.bytes, countStyle: .file)
                var line = "\(time)  \(what)：\(size)，\(ack.files) 个文件，\(String(format: "%.1f", ack.seconds)) 秒，平均 \(TransferProgress.rateText(rate))，经 \(self.transferProgress?.interface ?? "—")"
                line += ack.ok ? (url == nil ? "，字节数相符" : "，逐文件校验通过") : "，有错误：\(ack.errors.joined(separator: "；"))"
                self.transferHistory.append(line)
                FrameReceiver.appendToFile("文件传输 " + line)
                if url != nil { self.scanSessions() }
            }
        }
        // 不另开端口：实时流的监听端口上，开头是 "PSXF" 的连接由 FrameReceiver 交过来。
        receiver.transferReceiver = transfer
        live.attach(to: transfer)
        live.onSessionSaved = { [weak self] in self?.scanSessions() }
        transferState = "与实时流共用端口 \(PropScanStream.port)"
    }

    /// 本机各网络接口的 IPv4 地址。Bonjour 找不到 Mac 时，把其中一个填到手机的设置里。
    static func localAddresses() -> [String] {
        var out: [String] = []
        var ifaddr: UnsafeMutablePointer<ifaddrs>?
        guard getifaddrs(&ifaddr) == 0, let first = ifaddr else { return out }
        defer { freeifaddrs(ifaddr) }
        for p in sequence(first: first, next: { $0.pointee.ifa_next }) {
            let a = p.pointee
            guard let sa = a.ifa_addr, sa.pointee.sa_family == UInt8(AF_INET), (a.ifa_flags & UInt32(IFF_UP)) != 0,
                  (a.ifa_flags & UInt32(IFF_LOOPBACK)) == 0 else { continue }
            var host = [CChar](repeating: 0, count: Int(NI_MAXHOST))
            if getnameinfo(sa, socklen_t(sa.pointee.sa_len), &host, socklen_t(host.count), nil, 0, NI_NUMERICHOST) == 0 {
                out.append("\(String(cString: a.ifa_name)) \(String(cString: host))")
            }
        }
        return out
    }

    var pythonURL: URL { URL(fileURLWithPath: pipelineDir).appendingPathComponent(".venv/bin/python") }
    var scriptURL: URL { URL(fileURLWithPath: pipelineDir).appendingPathComponent("reconstruct.py") }
    var pipelineReady: Bool {
        FileManager.default.isExecutableFile(atPath: pythonURL.path) && FileManager.default.fileExists(atPath: scriptURL.path)
    }

    // MARK: M3 会话列表

    func scanSessions() {
        let root = URL(fileURLWithPath: importDir)
        guard FileManager.default.fileExists(atPath: root.path) else {
            sessions = []
            scanError = "无法读取导入文件夹 \(importDir)"
            return
        }
        scanError = nil
        let fm = FileManager.default
        let out = SessionFolder.scan(root: root, requireMeta: true).map { f in
            SessionInfo(dir: f.url,
                        meta: f.meta ?? SessionMeta.placeholder(sessionID: f.name),
                        frameCount: f.frameCount,
                        hasResult: fm.fileExists(atPath: f.url.appendingPathComponent("out/compare.json").path),
                        modified: f.modified)
        }
        sessions = out.sorted { $0.modified > $1.modified }
        if let cw = compareWith, !sessions.contains(cw) { compareWith = nil }
    }

    func session(for item: NavItem?) -> SessionInfo? {
        if case .session(let id)? = item { return sessions.first { $0.id == id } }
        return nil
    }

    /// 导入 AirDrop 传来的会话文件夹：选中的文件夹本身含 meta.json，或它下面的子文件夹含 meta.json。复制进导入文件夹。
    func importFolders() {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = true
        panel.prompt = "导入"
        panel.message = "选择 iPhone 传来的会话文件夹（含 meta.json），或装有多个会话的文件夹"
        guard panel.runModal() == .OK else { return }
        let fm = FileManager.default
        let root = URL(fileURLWithPath: importDir)
        var candidates: [URL] = []
        for url in panel.urls {
            if fm.fileExists(atPath: url.appendingPathComponent("meta.json").path) {
                candidates.append(url)
            } else if let subs = try? fm.contentsOfDirectory(at: url, includingPropertiesForKeys: nil) {
                candidates += subs.filter { fm.fileExists(atPath: $0.appendingPathComponent("meta.json").path) }
            }
        }
        var errors: [String] = []
        for src in candidates {
            if src.deletingLastPathComponent().standardizedFileURL == root.standardizedFileURL { continue }
            var dst = root.appendingPathComponent(src.lastPathComponent)
            var n = 1
            while fm.fileExists(atPath: dst.path) {
                n += 1
                dst = root.appendingPathComponent(src.lastPathComponent + "_\(n)")
            }
            do { try fm.copyItem(at: src, to: dst) } catch { errors.append("\(src.lastPathComponent)：\(error.localizedDescription)") }
        }
        scanSessions()
        if !errors.isEmpty { scanError = "导入出错：" + errors.joined(separator: "；") }
        else if candidates.isEmpty { scanError = "所选文件夹里没有 meta.json" }
    }

    func revealInFinder(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    func openFolder(_ url: URL) {
        NSWorkspace.shared.open(url)
    }

    // MARK: M4 重建

    func reconstruct(_ s: SessionInfo, refPE0: String, refUIUC: String, extra: String) {
        let extraArgs = extra.split(separator: " ").map(String.init).filter { !$0.isEmpty }
        pipeline.run(.init(python: pythonURL, script: scriptURL, session: s.dir, outDir: s.outDir,
                           refPE0: refPE0, refUIUC: refUIUC, pe0Root: pe0Root, uiucRoot: uiucRoot,
                           extraArgs: extraArgs))
    }

    // MARK: M6 导出

    /// 把 out/ 里的 PLY、CSV、JSON、PNG 复制到用户选的文件夹。
    func exportResults(_ s: SessionInfo) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.prompt = "导出到这里"
        panel.message = "选择导出文件夹；会新建子文件夹 \(s.name)_out"
        guard panel.runModal() == .OK, let dst = panel.url else { return }
        let fm = FileManager.default
        let target = dst.appendingPathComponent("\(s.name)_out")
        do {
            if fm.fileExists(atPath: target.path) { try fm.removeItem(at: target) }
            try fm.copyItem(at: s.outDir, to: target)
            NSWorkspace.shared.activateFileViewerSelecting([target])
        } catch {
            scanError = "导出失败：\(error.localizedDescription)"
        }
    }

    func chooseFile(title: String, dirOnly: Bool = false, completion: @escaping (String) -> Void) {
        let panel = NSOpenPanel()
        panel.canChooseDirectories = dirOnly
        panel.canChooseFiles = !dirOnly
        panel.allowsMultipleSelection = false
        panel.message = title
        if panel.runModal() == .OK, let u = panel.url { completion(u.path) }
    }
}
