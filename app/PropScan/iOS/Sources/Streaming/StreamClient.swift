import Foundation
import PropScanCore
import Network

/// I5 实时流：Bonjour 发现 `_propscan._tcp`，或手动地址；TCP 发送 §3 帧格式；断线自动重连。
/// 发送在独立串行队列；排队超过上限时丢掉新帧（写盘不受影响）。
final class StreamClient {
    enum State: Equatable {
        case idle
        case searching
        case connecting(String)
        case connected(String)
        case failed(String)

        var text: String {
            switch self {
            case .idle: return "未启用"
            case .searching: return "正在查找 Mac 端"
            case .connecting(let n): return "连接中：\(n)"
            case .connected(let n): return "已连接：\(n)"
            case .failed(let m): return "断开：\(m)"
            }
        }
        var isConnected: Bool { if case .connected = self { return true } else { return false } }
    }

    var onState: ((State) -> Void)?
    var onDropped: ((Int) -> Void)?

    private let queue = DispatchQueue(label: "propscan.stream", qos: .userInitiated)
    private var browser: NWBrowser?
    private var connection: NWConnection?
    private var endpoint: NWEndpoint?
    private var endpointName = ""
    private var active = false
    private var inFlight = 0
    private var pendingSends = 0
    private var finishing = false
    private var finishResult: CaptureFinishPipeline.Outcome?
    private var finishCallbacks: [(CaptureFinishPipeline.Outcome) -> Void] = []
    private var sendFailure: String?
    private let maxInFlight = 2
    private(set) var droppedFrames = 0
    private var sessionStartPacket: Data?
    private var reconnectScheduled = false
    /// Bonjour 结果里 Mac 端可见的有线接口（数据线）。几条通路都可用时系统会自己选 Wi-Fi（2026-09-21 真机日志），
    /// 所以有有线接口时先指定它去连，5 秒连不上再退回由系统选。
    private var wiredInterface: NWInterface?
    private var wiredFailed = false
    private let manualHost: String
    private let manualPort: Int
    private(set) var state: State = .idle {
        didSet {
            if state != oldValue { DiagnosticsLog.write("stream", state.text) }
            onState?(state)
        }
    }

    init(manualHost: String, manualPort: Int) {
        self.manualHost = manualHost
        self.manualPort = manualPort
    }

    // MARK: 生命周期

    func start() {
        queue.async { [self] in
            active = true
            if !manualHost.isEmpty, let port = NWEndpoint.Port(rawValue: UInt16(clamping: manualPort)) {
                endpoint = .hostPort(host: NWEndpoint.Host(manualHost), port: port)
                endpointName = "\(manualHost):\(manualPort)"
                connect()
            } else {
                startBrowsing()
            }
        }
    }

    func stop() {
        queue.async { [self] in
            active = false
            browser?.cancel()
            browser = nil
            connection?.cancel()
            connection = nil
            state = .idle
        }
    }

    private func startBrowsing() {
        state = .searching
        let params = NWParameters.tcp
        params.includePeerToPeer = true
        let b = NWBrowser(for: .bonjour(type: PropScanStream.serviceType, domain: nil), using: params)
        b.stateUpdateHandler = { [weak self] st in
            DiagnosticsLog.write("stream", "查找状态：\(st)")
            guard let self, self.active, self.browser === b else { return }
            if case .failed(let e) = st {
                self.state = .failed("Bonjour 查找失败：\(e.localizedDescription)")
                self.scheduleReconnect()
            }
        }
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self, self.active, self.browser === b, self.connection == nil else { return }
            guard let first = results.first else { return }
            self.endpoint = first.endpoint
            self.wiredInterface = first.interfaces.filter { $0.type == .wiredEthernet }
                .sorted { ($0.name.hasPrefix("en") ? 0 : 1, $0.name) < ($1.name.hasPrefix("en") ? 0 : 1, $1.name) }.first
            DiagnosticsLog.write("stream", "Bonjour 结果：\(first.endpoint)，接口 \(first.interfaces.map { "\($0.name)/\($0.type)" })")
            if case .service(let name, _, _, _) = first.endpoint {
                self.endpointName = name
            } else {
                self.endpointName = "\(first.endpoint)"
            }
            self.connect()
        }
        b.start(queue: queue)
        browser = b
    }

    private func connect() {
        guard active, let endpoint else { return }
        connection?.cancel()
        let params = NWParameters.tcp
        let useWired = wiredInterface != nil && !wiredFailed
        if useWired { params.requiredInterface = wiredInterface } else { params.includePeerToPeer = true }
        if let tcp = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcp.noDelay = true
            tcp.connectionTimeout = 5
        }
        let c = NWConnection(to: endpoint, using: params)
        DiagnosticsLog.write("stream", "连接到 \(endpoint)" + (useWired ? "，指定有线接口 \(wiredInterface!.name)" : "，由系统选通路"))
        if useWired {
            queue.asyncAfter(deadline: .now() + 5) { [weak self, weak c] in
                guard let self, let c, self.active, self.connection === c, !self.state.isConnected else { return }
                DiagnosticsLog.write("stream", "有线接口 5 秒没有连上，退回由系统选通路")
                self.wiredFailed = true
                c.cancel()
                self.connection = nil
                self.connect()
            }
        }
        state = .connecting(endpointName)
        c.stateUpdateHandler = { [weak self, weak c] st in
            guard let self, let c, self.connection === c else { return }
            switch st {
            case .ready:
                self.inFlight = 0
                self.pendingSends = 0
                self.state = .connected(self.endpointName + "，经 " + SessionTransfer.describe(c.currentPath))
                // 重连后先补发会话开始包，Mac 端才能建会话。
                if let pkt = self.sessionStartPacket { self.rawSend(pkt, countInFlight: false) }
            case .failed(let e):
                self.sendFailure = e.localizedDescription
                self.state = .failed(e.localizedDescription)
                if self.finishing { self.completeFinish(.failed("普通实时流发送失败：\(e.localizedDescription)")); return }
                c.cancel()
                self.connection = nil
                self.scheduleReconnect()
            case .waiting(let e):
                self.state = .connecting("\(self.endpointName)（等待：\(e.localizedDescription)）")
            case .cancelled:
                self.connection = nil
            default:
                break
            }
        }
        connection = c
        c.start(queue: queue)
    }

    private func scheduleReconnect() {
        guard active, !reconnectScheduled else { return }
        reconnectScheduled = true
        queue.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self else { return }
            self.reconnectScheduled = false
            guard self.active, self.connection == nil else { return }
            if self.endpoint != nil { self.connect() } else if self.browser == nil { self.startBrowsing() }
        }
    }

    // MARK: 发送（帧格式在 PropScanCore.StreamEncoder）

    /// 会话开始包：header 含 type=session_start 与 meta.json 全部字段，三段长度为 0。
    func sendSessionStart(meta: SessionMeta) {
        guard let pkt = try? StreamEncoder.sessionStart(meta) else { return }
        queue.async { [self] in
            sessionStartPacket = pkt
            rawSend(pkt, countInFlight: false)
        }
    }

    /// JPEG protocol has no receiver ACK. Success only means Network.framework consumed all sends.
    func finish(meta: SessionMeta, completion: @escaping (CaptureFinishPipeline.Outcome) -> Void) {
        queue.async { [self] in
            if let result = finishResult { completion(result); return }
            finishCallbacks.append(completion)
            guard !finishing else { return }
            finishing = true
            active = false
            browser?.cancel(); browser = nil
            sessionStartPacket = nil
            guard state.isConnected, connection != nil else {
                completeFinish(.failed("普通实时流未连接 Mac；本地文件保留，可稍后传输"))
                return
            }
            do { rawSend(try StreamEncoder.sessionEnd(meta), countInFlight: false) }
            catch { completeFinish(.failed("无法生成结束包：\(error.localizedDescription)")); return }
            finishIfDrained()
            queue.asyncAfter(deadline: .now() + 15) { [self] in
                guard finishResult == nil else { return }
                completeFinish(.failed("普通实时流发送超时；未确认 Mac 接收，本地文件保留"))
            }
        }
    }

    private func finishIfDrained() {
        guard finishing, finishResult == nil, pendingSends == 0 else { return }
        if let sendFailure { completeFinish(.failed("普通实时流曾发生发送错误：\(sendFailure)；可稍后传输本地会话")) }
        else { completeFinish(.completed("普通实时流发送队列已完成；此协议没有 Mac 接收确认。发送时丢 \(droppedFrames) 帧")) }
    }

    private func completeFinish(_ result: CaptureFinishPipeline.Outcome) {
        guard finishResult == nil else { return }
        finishResult = result
        connection?.cancel(); connection = nil
        browser?.cancel(); browser = nil
        active = false
        let callbacks = finishCallbacks; finishCallbacks.removeAll()
        callbacks.forEach { $0(result) }
    }

    /// 帧包：header 与 frames/NNNNNN.json 相同，另加 type=frame 与三段长度。网络忙时丢帧。
    func send(_ frame: CapturedFrame) {
        queue.async { [self] in
            guard state.isConnected, !finishing else { return }
            if inFlight >= maxInFlight {
                droppedFrames += 1
                onDropped?(droppedFrames)
                return
            }
            guard let pkt = try? StreamEncoder.frame(frame) else { return }
            rawSend(pkt, countInFlight: true)
        }
    }

    private func rawSend(_ data: Data, countInFlight: Bool) {
        guard let connection, state.isConnected else { return }
        if countInFlight { inFlight += 1 }
        pendingSends += 1
        connection.send(content: data, completion: .contentProcessed { [weak self, weak connection] error in
            guard let self, let connection, self.connection === connection else { return }
            self.pendingSends = max(0, self.pendingSends - 1)
            if countInFlight { self.inFlight = max(0, self.inFlight - 1) }
            if let error {
                self.sendFailure = error.localizedDescription
                self.state = .failed(error.localizedDescription)
                if self.finishing { self.completeFinish(.failed("普通实时流发送失败：\(error.localizedDescription)")); return }
                connection.cancel()
                self.connection = nil
                self.scheduleReconnect()
            } else { self.finishIfDrained() }
        })
    }
}
