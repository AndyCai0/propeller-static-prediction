import AppKit
import Foundation
import Network
import PropScanCore

/// M1 + M2：Bonjour 服务、接收、写会话文件夹、实时画面。
/// 帧格式解析在 PropScanCore.StreamParser，会话文件夹写入在 PropScanCore.SessionFolderWriter。
@MainActor
final class FrameReceiver: ObservableObject {
    static let port: UInt16 = PropScanStream.port
    static let serviceType = PropScanStream.serviceType

    @Published var listenerState = "未启动"
    @Published var serviceName = ""
    @Published var connections = 0
    @Published var currentSessionName: String?
    @Published var currentSessionDir: URL?
    @Published var frameCount = 0
    @Published var bytesReceived: Int64 = 0
    @Published var fps: Double = 0
    @Published var colorImage: NSImage?
    @Published var depthImage: NSImage?
    @Published var validRatio: Double = 0
    @Published var depthStats = ""
    @Published var lastFrameInfo = ""
    @Published var lastError: String?
    @Published var log: [String] = []

    var importRoot: URL
    var onSessionEnded: (() -> Void)?
    /// 文件传输与实时流共用这个端口：连接开头是 "PSXF" 时交给它（见 PropScanCore 的 SessionTransfer.swift）。
    nonisolated(unsafe) var transferReceiver: TransferReceiver?

    private var listener: NWListener?
    private let netQueue = DispatchQueue(label: "propscan.net", autoreleaseFrequency: .workItem)
    private let diskQueue = DispatchQueue(label: "propscan.disk", qos: .utility)
    private let imageQueue = DispatchQueue(label: "propscan.image", qos: .userInitiated)
    private var writer: SessionFolderWriter?
    private var frameTimes: [Date] = []
    private var rendering = false
    private var conns: [ObjectIdentifier: NWConnection] = [:]

    init(importRoot: URL) {
        self.importRoot = importRoot
    }

    func start() {
        guard listener == nil else { return }
        do {
            let params = NWParameters.tcp
            params.allowLocalEndpointReuse = true
            let l = try NWListener(using: params, on: NWEndpoint.Port(rawValue: Self.port)!)
            l.service = NWListener.Service(name: nil, type: Self.serviceType)
            l.stateUpdateHandler = { [weak self] st in
                Task { @MainActor in
                    guard let self else { return }
                    switch st {
                    case .setup: self.listenerState = "准备中"
                    case .waiting(let e): self.listenerState = "等待：\(e.localizedDescription)"
                    case .ready: self.listenerState = "监听端口 \(Self.port)，Bonjour \(Self.serviceType)"
                    case .failed(let e): self.listenerState = "失败：\(e.localizedDescription)"; self.lastError = e.localizedDescription
                    case .cancelled: self.listenerState = "已停止"
                    @unknown default: self.listenerState = "未知状态"
                    }
                }
            }
            l.serviceRegistrationUpdateHandler = { [weak self] change in
                Task { @MainActor in
                    guard let self else { return }
                    switch change {
                    case .add(let ep):
                        if case .service(let name, _, _, _) = ep { self.serviceName = name }
                        self.appendLog("Bonjour 已发布 \(self.serviceName)")
                    case .remove: self.serviceName = ""; self.appendLog("Bonjour 已撤销")
                    @unknown default: break
                    }
                }
            }
            l.newConnectionHandler = { [weak self] c in self?.accept(c) }
            l.start(queue: netQueue)
            listener = l
        } catch {
            listenerState = "无法启动：\(error.localizedDescription)"
            lastError = error.localizedDescription
        }
    }

    func stop() {
        listener?.cancel()
        listener = nil
        for c in conns.values { c.cancel() }
        conns.removeAll()
        connections = 0
        listenerState = "已停止"
    }

    nonisolated private func accept(_ c: NWConnection) {
        let parser = StreamParser()
        let key = ObjectIdentifier(c)
        c.stateUpdateHandler = { [weak self] st in
            Task { @MainActor in
                guard let self else { return }
                switch st {
                case .ready:
                    self.conns[key] = c
                    self.connections = self.conns.count
                    self.appendLog("iPhone 已连接：\(c.endpoint)")
                case .failed(let e):
                    self.conns[key] = nil
                    self.connections = self.conns.count
                    self.appendLog("连接失败：\(e.localizedDescription)")
                case .cancelled:
                    self.conns[key] = nil
                    self.connections = self.conns.count
                    self.appendLog("连接断开")
                default: break
                }
            }
        }
        c.start(queue: netQueue)
        // 先读开头 4 个字节，分清是实时流还是文件传输。
        c.receive(minimumIncompleteLength: 4, maximumLength: 1 << 20) { [weak self] data, _, complete, error in
            guard let self else { return }
            if let data, data.count >= 4, data.prefix(4).elementsEqual(SessionTransfer.magic), let t = self.transferReceiver {
                Task { @MainActor in
                    self.conns[key] = nil
                    self.connections = self.conns.count
                    self.appendLog("文件传输连接：\(c.endpoint)")
                }
                t.adopt(c, initialData: data)
                return
            }
            if let data, !data.isEmpty {
                let packets = parser.append(data)
                let n = data.count
                Task { @MainActor in
                    self.bytesReceived += Int64(n)
                    for p in packets { self.handle(p) }
                }
            }
            if error != nil || complete {
                c.cancel()
                return
            }
            self.receiveLoop(c, parser)
        }
    }

    nonisolated private func receiveLoop(_ c: NWConnection, _ parser: StreamParser) {
        c.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, complete, error in
            guard let self else { return }
            if let data, !data.isEmpty {
                let packets = parser.append(data)
                let n = data.count
                Task { @MainActor in
                    self.bytesReceived += Int64(n)
                    for p in packets { self.handle(p) }
                }
            }
            if error != nil || complete {
                c.cancel()
                return
            }
            self.receiveLoop(c, parser)
        }
    }

    private func handle(_ p: StreamPacket) {
        switch p {
        case .sessionStart(let meta):
            startSession(meta: meta)
        case .sessionEnd:
            appendLog("会话结束：\(currentSessionName ?? "-")，共 \(frameCount) 帧")
            writer = nil
            currentSessionName = nil
            currentSessionDir = nil
            onSessionEnded?()
        case .frame(let f):
            if writer == nil {
                // 没有 session_start 就来帧：自动建 unnamed_<时间> 会话。
                startSession(meta: SessionMeta.placeholder(
                    sessionID: SessionMeta.autoName(), route: CaptureRoute.rear.rawValue,
                    notes: "auto-created by PropScanMac: frames arrived without session_start"))
            }
            frameCount += 1
            let w = writer
            diskQueue.async {
                do { try w?.write(f) } catch {
                    Task { @MainActor in self.lastError = "写帧失败：\(error.localizedDescription)" }
                }
            }
            updateLive(f)
        case .unknown(let type):
            appendLog("忽略未知包类型 \(type)")
        }
    }

    private func startSession(meta: SessionMeta) {
        do {
            let w = try SessionFolderWriter(root: importRoot, meta: meta)
            writer = w
            frameCount = 0
            currentSessionName = w.folderURL.lastPathComponent
            currentSessionDir = w.folderURL
            appendLog("会话开始：\(w.folderURL.lastPathComponent)（\(meta.prop_model.isEmpty ? "?" : meta.prop_model) / \(meta.route.isEmpty ? "?" : meta.route)）")
        } catch {
            lastError = "无法创建会话文件夹：\(error.localizedDescription)"
            appendLog(lastError!)
        }
    }

    private func updateLive(_ f: CapturedFrame) {
        let now = Date()
        frameTimes.append(now)
        frameTimes.removeAll { now.timeIntervalSince($0) > 2.0 }
        fps = Double(frameTimes.count) / 2.0
        let h = f.header
        let rs = h.rgb_size.count == 2 ? h.rgb_size : [0, 0]
        lastFrameInfo = "帧 \(h.index)  t=\(String(format: "%.2f", h.t_sec)) s  彩色 \(rs[0])×\(rs[1])  深度 \(h.depthWidth)×\(h.depthHeight)  置信度 \(f.conf == nil ? "无" : "有")  ARKit 位姿 \(h.hasPose ? "有" : "无")"
        guard !rendering, h.depthWidth > 0 else { return }
        rendering = true
        let jpg = f.jpg, depth = f.depth, w = h.depthWidth, hh = h.depthHeight
        imageQueue.async {
            let color = jpg.isEmpty ? nil : NSImage(data: jpg)
            let dr = DepthImage.render(depth: depth, width: w, height: hh)
            Task { @MainActor in
                self.colorImage = color
                self.depthImage = dr.image
                self.validRatio = dr.stats.validRatio
                self.depthStats = String(format: "有效 %.1f%%  最近 %.3f m  中位 %.3f m  最远 %.3f m",
                                         dr.stats.validRatio * 100, dr.stats.minM, dr.stats.median ?? 0, dr.stats.maxM)
                self.rendering = false
            }
        }
    }

    private func appendLog(_ s: String) {
        let f = DateFormatter()
        f.dateFormat = "HH:mm:ss"
        let line = "[\(f.string(from: Date()))] \(s)"
        log.append(line)
        if log.count > 500 { log.removeFirst(log.count - 500) }
        Self.appendToFile(line)
    }

    /// 接收日志同时写到导入文件夹上一级的 PropScanMac.log，排查连接问题时不用看界面也能读到。
    nonisolated static func appendToFile(_ line: String) {
        let url = URL(fileURLWithPath: NSString(string: "~/Documents/PropScan/PropScanMac.log").expandingTildeInPath)
        let fm = FileManager.default
        try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int, size > 1_000_000 { try? fm.removeItem(at: url) }
        if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
        guard let h = try? FileHandle(forWritingTo: url) else { return }
        _ = try? h.seekToEnd()
        let day = ISO8601DateFormatter().string(from: Date()).prefix(10)
        try? h.write(contentsOf: Data("\(day) \(line)\n".utf8))
        try? h.close()
    }
}
