import Foundation
import Network
import CryptoKit

// 会话文件夹从 iPhone 传到 Mac（采集结束之后传，不是实时流），顺带测出这条通路的实际速度。
//
// 为什么不复用实时流的帧格式：StreamParser 每解析一个包都要搬动整块缓冲，包大、速度高时它自己就是瓶颈，
// 测出来的会是解析速度而不是线路速度。这里的接收端按流处理：文件内容一到就写盘，不在内存里拼整包。
//
// 线路：与实时流共用同一个 TCP 端口 47015 和同一个 Bonjour 服务 _propscan._tcp，Mac 端按连接开头的 4 个字节区分：
// "PSCN" 是实时流，"PSXF" 是文件传输（FrameReceiver 把后者交给 TransferReceiver.adopt）。
// 原来另开过端口 47016 和服务 _propscanxfer._tcp，Mac App 里发布第二个服务时被系统拒绝（NWError -65555 NoAuth，
// Info.plist 里已声明也一样），所以改成共用；start(port:advertise:) 只留给自测和单独运行用。
// 走 Wi-Fi 还是数据线由系统的网络通路决定，发送端可以要求"只用有线"，两端都显示实际用的网络接口。
//
// 发送端 → 接收端，每个包：magic "PSXF"(4B) | kind(1B) | header_len uint32 LE | payload_len uint64 LE | header JSON | payload
//   kind 1 开始：{name, files, bytes, discard}          payload 无
//   kind 2 文件：{path, size}                          payload = 文件内容（按流写盘，边写边算 SHA-256）
//   kind 3 校验：{path, sha256}                        payload 无；接收端与自己算的比较
//   kind 4 结束：{}                                    payload 无
// 接收端 → 发送端，只在结束时回一次：uint32 LE 长度 | TransferAck 的 JSON。
// discard 为 true 时是纯测速：内容是全 0，接收端不写盘、不校验。
//
// 同一套包格式还用来实时传采集数据（2026-09-21 Andy 定：视频和全部信息实时传到 Mac，由 Mac 计算和存盘）：
//   kind 5 实时开始：LiveBegin{name, width, height, fps, pixel_format, meta_json}     payload 无
//   kind 6 实时帧：  每帧信息的 JSON（与 raw/video_frames.jsonl 的一行同样的键，另加 y_len、cbcr_len、depth_len、conf_len、
//                    depth_w、depth_h、dropped_before）   payload = Y 平面 | CbCr 平面 | 深度 float32 | 置信度 uint8，行间无填充
//                    2026-10-03 起（LiveBegin.live_protocol = 2）：信息里有 depth_codec 为 "zlib" 时深度这一段是压缩后的字节
//                    （不带头的 DEFLATE，与 raw/depth.bin 相同），depth_raw_len 是解压后的长度；置信度同理（conf_codec、conf_raw_len）。
//                    depth_len、conf_len 仍是这一段在 payload 里的实际长度。没有 depth_codec 的帧（旧版手机）按未压缩处理。
//                    信息里还可能有 timing：手机最近一秒回调计时的简要（FrameTiming.brief），约每秒一次。
//   之后可以跟 kind 2 文件包（imu.csv、events.jsonl、coverage.json 这类小文件）和 kind 4 结束包。
// 实时帧的内容在接收端先在内存里拼齐（4K 每帧 12.4 MB），再整帧交给 onLiveFrame；不落盘、不校验，由上层决定怎么存。

public enum SessionTransfer {
    /// 与实时流共用的端口与 Bonjour 服务。
    public static let port: UInt16 = PropScanStream.port
    public static let serviceType = PropScanStream.serviceType
    public static let magic: [UInt8] = [0x50, 0x53, 0x58, 0x46]     // "PSXF"
    public static let chunkSize = 4 << 20
    static let fixedHeaderLength = 17
    static let maxJSONLength = 1 << 20

    enum Kind: UInt8 { case begin = 1, file = 2, fileHash = 3, end = 4, liveBegin = 5, liveFrame = 6 }

    struct Begin: Codable { var name: String; var files: Int; var bytes: Int64; var discard: Bool }
    struct FileHeader: Codable { var path: String; var size: Int64 }
    struct FileHash: Codable { var path: String; var sha256: String }
    struct Empty: Codable {}

    static func frameHeader(kind: Kind, json: Data, payloadLength: Int64) -> Data {
        var out = Data(magic)
        out.append(kind.rawValue)
        var hl = UInt32(json.count).littleEndian
        withUnsafeBytes(of: &hl) { out.append(contentsOf: $0) }
        var pl = UInt64(payloadLength).littleEndian
        withUnsafeBytes(of: &pl) { out.append(contentsOf: $0) }
        out.append(json)
        return out
    }

    /// 相对路径拆成安全的各级名字：不允许绝对路径、空段、"."、".."、反斜杠，最多 8 级。不安全时返回 nil。
    public static func safeComponents(_ path: String) -> [String]? {
        guard !path.isEmpty, !path.hasPrefix("/"), !path.contains("\\"), !path.contains("\0") else { return nil }
        let parts = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
        guard parts.count <= 8 else { return nil }
        for p in parts where p.isEmpty || p == "." || p == ".." || p.hasPrefix("~") { return nil }
        return parts
    }

    /// 连接实际用的网络接口，给界面显示：名字加类型。
    public static func describe(_ path: NWPath?) -> String {
        guard let path, let i = path.availableInterfaces.first(where: { path.usesInterfaceType($0.type) }) ?? path.availableInterfaces.first else {
            return "未知"
        }
        let kind: String
        switch i.type {
        case .wifi: kind = "Wi-Fi"
        case .wiredEthernet: kind = "有线"
        case .cellular: kind = "蜂窝"
        case .loopback: kind = "本机回环"
        default: kind = "其他"
        }
        return "\(i.name)（\(kind)）"
    }

    static func hex(_ digest: SHA256.Digest) -> String { digest.map { String(format: "%02x", $0) }.joined() }
}

/// 实时传采集数据的开始包。
public struct LiveBegin: Codable, Equatable {
    public var name: String
    public var width: Int
    public var height: Int
    public var fps: Double
    public var pixel_format: String
    /// meta.json 的原文，接收端原样写盘。
    public var meta_json: String
    /// 协议版本：没有（旧版手机）为 1；2 表示帧里的深度可能是压缩后的（见文件开头 kind 6 的说明）。只供接收端记日志，
    /// 是否压缩以每帧信息里的 depth_codec 为准。旧版 Mac 解码时忽略这个键。
    public var live_protocol: Int?
    public init(name: String, width: Int, height: Int, fps: Double, pixel_format: String, meta_json: String, live_protocol: Int? = nil) {
        self.name = name; self.width = width; self.height = height; self.fps = fps
        self.pixel_format = pixel_format; self.meta_json = meta_json; self.live_protocol = live_protocol
    }
}

/// 接收端在结束时回给发送端的结果。
public struct TransferAck: Codable, Equatable {
    public var ok: Bool
    public var files: Int
    public var bytes: Int64
    public var seconds: Double
    public var errors: [String]
}

/// 进度，两端通用。
public struct TransferProgress {
    public var name = ""
    public var stateText = ""
    public var bytesDone: Int64 = 0
    public var bytesTotal: Int64 = 0
    public var filesDone = 0
    public var filesTotal = 0
    public var seconds: Double = 0
    public var recentBytesPerSecond: Double = 0
    public var interface = ""
    public var currentFile = ""
    public var discard = false

    public init() {}

    public var averageBytesPerSecond: Double { seconds > 0 ? Double(bytesDone) / seconds : 0 }
    public var fraction: Double { bytesTotal > 0 ? min(1, Double(bytesDone) / Double(bytesTotal)) : 0 }

    public static func rateText(_ bytesPerSecond: Double) -> String {
        String(format: "%.0f MB/s（%.2f Gb/s）", bytesPerSecond / 1e6, bytesPerSecond * 8 / 1e9)
    }
}

public struct TransferError: Error, LocalizedError {
    public var message: String
    /// 连接从来没有建立起来（还没发出任何数据）。调用方可以据此换一条通路再试。
    public var neverConnected = false
    public init(_ message: String, neverConnected: Bool = false) {
        self.message = message
        self.neverConnected = neverConnected
    }
    public var errorDescription: String? { message }
}

/// 最近一秒的速度：记下（时间，累计字节），取窗口两端之差。
struct RateWindow {
    private var samples: [(t: Double, bytes: Int64)] = []
    mutating func add(t: Double, bytes: Int64) -> Double {
        samples.append((t, bytes))
        while let f = samples.first, t - f.t > 1.0, samples.count > 2 { samples.removeFirst() }
        guard let f = samples.first, t > f.t else { return 0 }
        return Double(bytes - f.bytes) / (t - f.t)
    }
}

// MARK: - 发送端

public final class TransferSender {
    public enum Source {
        case folder(URL)
        /// 纯测速：发送这么多字节的 0，接收端不保存。
        case zeros(Int64)
    }

    public var onProgress: ((TransferProgress) -> Void)?
    public var onFinished: ((Result<TransferAck, TransferError>) -> Void)?
    /// 诊断用：连接状态与网络通路的每一次变化。
    public var onLog: ((String) -> Void)?

    private let connection: NWConnection
    private let readyTimeout: Double
    private let source: Source
    private let name: String
    private let queue = DispatchQueue(label: "propscan.transfer.send", autoreleaseFrequency: .workItem)
    private let lock = NSLock()
    private var progress = TransferProgress()
    private var window = RateWindow()
    private var startTime = Date()
    private var lastEmit = Date.distantPast
    private var finished = false
    private var started = false
    private var failure: TransferError?
    /// 初值为 0、在 init 里放进 4 个名额：信号量销毁时的值低于初值会被系统当成错误，发送中途取消时就是这种情况。
    private let inFlight = DispatchSemaphore(value: 0)

    /// wiredOnly：不允许走 Wi-Fi 和蜂窝。requiredInterface：指定只走这一个网络接口（由 Bonjour 结果给出）。
    /// 这两种限制下通路可能一直建立不起来，所以有 readyTimeout：到时还没连上就按"没有连上"结束，调用方可以换一条通路。
    public init(endpoint: NWEndpoint, wiredOnly: Bool, requiredInterface: NWInterface? = nil, readyTimeout: Double = 8,
                source: Source, name: String) {
        let params = NWParameters.tcp
        if let requiredInterface {
            params.requiredInterface = requiredInterface
        } else if wiredOnly {
            params.prohibitedInterfaceTypes = [.wifi, .cellular]
        } else {
            params.includePeerToPeer = true
        }
        self.readyTimeout = readyTimeout
        if let tcp = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options {
            tcp.connectionTimeout = 10
        }
        connection = NWConnection(to: endpoint, using: params)
        self.source = source
        self.name = name
        for _ in 0..<4 { inFlight.signal() }
        progress.name = name
        progress.stateText = "正在连接"
    }

    public func start() {
        connection.pathUpdateHandler = { [weak self] path in
            var text = "通路：\(path.status)，接口 \(path.availableInterfaces.map { "\($0.name)/\($0.type)" })"
            if path.status != .satisfied { text += "，原因 \(path.unsatisfiedReason)" }
            self?.onLog?(text)
        }
        queue.asyncAfter(deadline: .now() + readyTimeout) { [weak self] in
            guard let self else { return }
            self.lock.lock()
            let connected = self.started
            self.lock.unlock()
            if !connected {
                self.finish(.failure(TransferError("\(Int(self.readyTimeout)) 秒内没有连上", neverConnected: true)))
            }
        }
        connection.stateUpdateHandler = { [weak self] st in
            guard let self else { return }
            self.onLog?("连接状态：\(st)")
            switch st {
            case .ready:
                self.lock.lock()
                let first = !self.started
                self.started = true
                self.progress.interface = SessionTransfer.describe(self.connection.currentPath)
                self.lock.unlock()
                if first { DispatchQueue.global(qos: .userInitiated).async { self.run() } }
            case .waiting(let e):
                self.update { $0.stateText = "等待通路：\(e.localizedDescription)" }
            case .failed(let e):
                self.lock.lock()
                let connected = self.started
                self.lock.unlock()
                self.finish(.failure(TransferError("连接失败：\(e.localizedDescription)", neverConnected: !connected)))
            default: break
            }
        }
        connection.start(queue: queue)
        emit(force: true)
    }

    public func cancel() {
        finish(.failure(TransferError("已取消")))
    }

    // MARK: 发送过程（在后台线程上，按顺序阻塞执行）

    private func run() {
        do {
            var files: [(path: String, url: URL?, size: Int64)] = []
            var discard = false
            switch source {
            case .folder(let root):
                files = try Self.listFiles(root)
            case .zeros(let n):
                files = [("speedtest.bin", nil, n)]
                discard = true
            }
            let total = files.reduce(Int64(0)) { $0 + $1.size }
            lock.lock()
            startTime = Date()
            progress.bytesTotal = total
            progress.filesTotal = files.count
            progress.discard = discard
            progress.stateText = discard ? "正在测速" : "正在发送"
            lock.unlock()
            try sendFrame(.begin, SessionTransfer.Begin(name: name, files: files.count, bytes: total, discard: discard), payloadLength: 0)

            let zeroChunk = Data(count: SessionTransfer.chunkSize)
            for f in files {
                try checkFailure()
                update { $0.currentFile = f.path }
                try sendFrame(.file, SessionTransfer.FileHeader(path: f.path, size: f.size), payloadLength: f.size)
                var hasher = SHA256()
                var remaining = f.size
                let handle = try f.url.map { try FileHandle(forReadingFrom: $0) }
                defer { try? handle?.close() }
                while remaining > 0 {
                    try checkFailure()
                    // 每块单独一个自动释放池：FileHandle 读出来的数据是延迟释放的，这个循环所在的线程在整次传输结束前
                    // 不会自己清理，不加的话已发送的数据全部留在内存里。2026-09-21 真机上传 5 GB 会话，到 3.42 GB 时 App 被系统终止。
                    try autoreleasepool {
                        let want = Int(min(Int64(SessionTransfer.chunkSize), remaining))
                        let chunk: Data
                        if let handle {
                            guard let d = try handle.read(upToCount: want), !d.isEmpty else {
                                throw TransferError("文件比开始时短：\(f.path)")
                            }
                            chunk = d
                            hasher.update(data: d)
                        } else {
                            chunk = want == zeroChunk.count ? zeroChunk : zeroChunk.prefix(want)
                        }
                        remaining -= Int64(chunk.count)
                        sendChunk(chunk)
                    }
                }
                if !discard {
                    try sendFrame(.fileHash, SessionTransfer.FileHash(path: f.path, sha256: SessionTransfer.hex(hasher.finalize())), payloadLength: 0)
                }
                update { $0.filesDone += 1 }
            }
            try sendFrame(.end, SessionTransfer.Empty(), payloadLength: 0)
            update { $0.stateText = "等待 Mac 端确认" }
            let ack = try receiveAck()
            update { $0.stateText = ack.ok ? "完成" : "Mac 端报告有错误"; $0.seconds = Date().timeIntervalSince(self.startTime) }
            finish(.success(ack))
        } catch let e as TransferError {
            finish(.failure(e))
        } catch {
            finish(.failure(TransferError(error.localizedDescription)))
        }
    }

    static func listFiles(_ root: URL) throws -> [(path: String, url: URL?, size: Int64)] {
        let fm = FileManager.default
        let base = root.standardizedFileURL.path
        guard let en = fm.enumerator(at: root, includingPropertiesForKeys: [.isRegularFileKey, .fileSizeKey], options: [.skipsHiddenFiles]) else {
            throw TransferError("读不了文件夹 \(root.path)")
        }
        var out: [(String, URL?, Int64)] = []
        for case let u as URL in en {
            let v = try u.resourceValues(forKeys: [.isRegularFileKey, .fileSizeKey])
            guard v.isRegularFile == true else { continue }
            let full = u.standardizedFileURL.path
            guard full.hasPrefix(base + "/") else { continue }
            out.append((String(full.dropFirst(base.count + 1)), u, Int64(v.fileSize ?? 0)))
        }
        return out.sorted { $0.0 < $1.0 }
    }

    private func checkFailure() throws {
        lock.lock(); defer { lock.unlock() }
        if let f = failure { throw f }
        if finished { throw TransferError("已取消") }
    }

    private func sendFrame<T: Encodable>(_ kind: SessionTransfer.Kind, _ header: T, payloadLength: Int64) throws {
        let json = try JSONEncoder().encode(header)
        let data = SessionTransfer.frameHeader(kind: kind, json: json, payloadLength: payloadLength)
        inFlight.wait()
        connection.send(content: data, completion: .contentProcessed { [weak self] err in
            if let err { self?.setFailure("发送失败：\(err.localizedDescription)") }
            self?.inFlight.signal()
        })
    }

    /// 同时最多 4 块在发送中：第 5 块在这里等，系统发出一块才放行。这样既不堆内存，也不让线路空等。
    private func sendChunk(_ chunk: Data) {
        inFlight.wait()
        let n = Int64(chunk.count)
        connection.send(content: chunk, completion: .contentProcessed { [weak self] err in
            guard let self else { return }
            if let err { self.setFailure("发送失败：\(err.localizedDescription)") }
            self.lock.lock()
            self.progress.bytesDone += n
            let t = Date().timeIntervalSince(self.startTime)
            self.progress.seconds = t
            self.progress.recentBytesPerSecond = self.window.add(t: t, bytes: self.progress.bytesDone)
            self.lock.unlock()
            self.inFlight.signal()
            self.emit(force: false)
        })
    }

    private func receiveAck() throws -> TransferAck {
        func receive(_ n: Int) throws -> Data {
            let sem = DispatchSemaphore(value: 0)
            var result: Result<Data, TransferError> = .failure(TransferError("没有收到 Mac 端的确认"))
            connection.receive(minimumIncompleteLength: n, maximumLength: n) { data, _, _, err in
                if let data, data.count == n { result = .success(data) }
                else if let err { result = .failure(TransferError("等待确认时出错：\(err.localizedDescription)")) }
                sem.signal()
            }
            if sem.wait(timeout: .now() + 120) == .timedOut { throw TransferError("等 Mac 端确认超时") }
            return try result.get()
        }
        let lenData = try receive(4)
        let len = Int(lenData.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
        guard len > 0, len < SessionTransfer.maxJSONLength else { throw TransferError("Mac 端的确认格式不对") }
        return try JSONDecoder().decode(TransferAck.self, from: try receive(len))
    }

    private func setFailure(_ message: String) {
        lock.lock()
        if failure == nil { failure = TransferError(message) }
        lock.unlock()
    }

    private func update(_ change: (inout TransferProgress) -> Void) {
        lock.lock()
        change(&progress)
        lock.unlock()
        emit(force: true)
    }

    private func emit(force: Bool) {
        lock.lock()
        let now = Date()
        guard force || now.timeIntervalSince(lastEmit) >= 0.2 else { lock.unlock(); return }
        lastEmit = now
        let p = progress
        lock.unlock()
        onProgress?(p)
    }

    private func finish(_ result: Result<TransferAck, TransferError>) {
        lock.lock()
        let first = !finished
        finished = true
        if case .failure(let e) = result { progress.stateText = e.message }
        let p = progress
        lock.unlock()
        guard first else { return }
        onProgress?(p)
        onFinished?(result)
        // 确认已经收到，或已经失败：关连接。留一点时间让最后的数据发完。
        queue.asyncAfter(deadline: .now() + 0.3) { [connection] in connection.cancel() }
    }
}

// MARK: - 接收端

public final class TransferReceiver {
    /// 会话存到这个文件夹下面，子文件夹名取发送端给的会话名。
    public var root: URL
    public var onState: ((String) -> Void)?
    public var onProgress: ((TransferProgress) -> Void)?
    /// 一次传输结束：结果，以及存到了哪里（纯测速时为 nil）。
    public var onFinished: ((TransferAck, URL?) -> Void)?
    /// 实时采集：开始（会话文件夹已建好）、每一帧（信息 JSON 与拼齐的内容）。在连接所在的队列上调用，要尽快返回。
    public var onLiveBegin: ((LiveBegin, URL) -> Void)?
    public var onLiveFrame: ((Data, Data) -> Void)?
    /// 实时采集结束（正常结束或连接中断）。上层在这里收尾视频文件。
    public var onLiveEnd: (() -> Void)?
    public private(set) var actualPort: UInt16?

    private var listener: NWListener?
    private let queue = DispatchQueue(label: "propscan.transfer.recv", autoreleaseFrequency: .workItem)
    private var incoming: [ObjectIdentifier: Incoming] = [:]
    private let incomingLock = NSLock()

    public init(root: URL) { self.root = root }

    /// 接手一条已经建立、已经在某个队列上启动的连接。initialData 是对方已经发来、被调用方读走的开头字节。
    /// Mac App 用它把实时流端口上以 "PSXF" 开头的连接交过来。之后这条连接的回调都在它原来的队列上。
    public func adopt(_ connection: NWConnection, initialData: Data) {
        let inc = Incoming(connection: connection, receiver: self)
        incomingLock.lock(); incoming[ObjectIdentifier(connection)] = inc; incomingLock.unlock()
        inc.attach(initialData: initialData)
    }

    /// 单独监听一个端口（自测和单独运行用；Mac App 不调用它，见文件开头）。port 传 0 时由系统选端口，选到的端口在 actualPort。
    public func start(port: UInt16, advertise: Bool = false) throws {
        guard listener == nil else { return }
        let params = NWParameters.tcp
        params.allowLocalEndpointReuse = true
        let l = try NWListener(using: params, on: port == 0 ? .any : NWEndpoint.Port(rawValue: port)!)
        if advertise { l.service = NWListener.Service(name: nil, type: SessionTransfer.serviceType) }
        l.stateUpdateHandler = { [weak self] st in
            guard let self else { return }
            switch st {
            case .ready:
                self.actualPort = l.port?.rawValue
                self.onState?("文件传输：监听端口 \(l.port?.rawValue ?? 0)")
            case .failed(let e): self.onState?("文件传输监听失败：\(e.localizedDescription)")
            case .waiting(let e): self.onState?("文件传输监听等待：\(e.localizedDescription)")
            default: break
            }
        }
        l.newConnectionHandler = { [weak self] c in
            guard let self else { return }
            let inc = Incoming(connection: c, receiver: self)
            self.incomingLock.lock(); self.incoming[ObjectIdentifier(c)] = inc; self.incomingLock.unlock()
            inc.start(queue: self.queue)
        }
        l.start(queue: queue)
        listener = l
    }

    public func stop() {
        listener?.cancel()
        listener = nil
        incomingLock.lock()
        let all = Array(incoming.values)
        incoming.removeAll()
        incomingLock.unlock()
        for i in all { i.connection.cancel() }
    }

    fileprivate func remove(_ c: NWConnection) {
        incomingLock.lock(); incoming[ObjectIdentifier(c)] = nil; incomingLock.unlock()
    }

    /// 一条连接上的接收状态机。全部在 receiver.queue 上运行：写盘是同步的，没写完不再收下一块，发送端自然被压住。
    fileprivate final class Incoming {
        let connection: NWConnection
        private weak var receiver: TransferReceiver?
        private enum State { case header, json(kind: UInt8, jsonLength: Int, payloadLength: Int64), payload(remaining: Int64) }
        private var state = State.header
        private var pending = Data()
        private var begin: SessionTransfer.Begin?
        private var destination: URL?
        private var handle: FileHandle?
        private var hasher = SHA256()
        private var currentPath = ""
        private var digests: [String: String] = [:]
        private var live = false
        private var liveInfo: Data?
        private var livePayload = Data()
        private var errors: [String] = []
        private var progress = TransferProgress()
        private var window = RateWindow()
        private var startTime = Date()
        private var lastEmit = Date.distantPast
        private var done = false
        /// 对方的 App 被系统终止时，这条连接不一定会收到断开的通知（2026-09-21 真机上遇到过：手机 App 被终止后 Mac 端一直显示在接收）。
        /// 所以另设一个定时检查：传输开始后连续 20 秒没有收到任何数据，就主动断开，按中断处理。
        private var watchdog: DispatchSourceTimer?
        private let activityLock = NSLock()
        private var lastActivity = Date()

        init(connection: NWConnection, receiver: TransferReceiver) {
            self.connection = connection
            self.receiver = receiver
        }

        private func startWatchdog() {
            let t = DispatchSource.makeTimerSource(queue: .global(qos: .utility))
            t.schedule(deadline: .now() + 5, repeating: 5)
            t.setEventHandler { [weak self] in
                guard let self else { return }
                self.activityLock.lock()
                let idle = Date().timeIntervalSince(self.lastActivity)
                self.activityLock.unlock()
                if idle > 20 { self.connection.cancel() }
            }
            t.resume()
            watchdog = t
        }

        private func touch() {
            activityLock.lock(); lastActivity = Date(); activityLock.unlock()
        }

        func attach(initialData: Data) {
            connection.stateUpdateHandler = { [weak self] st in
                if case .failed = st { self?.abandon("连接中断") }
                if case .cancelled = st { self?.abandon("连接中断") }
            }
            progress.interface = SessionTransfer.describe(connection.currentPath)
            if !initialData.isEmpty { consume(initialData) }
            if !done { receive() }
        }

        func start(queue: DispatchQueue) {
            connection.stateUpdateHandler = { [weak self] st in
                guard let self else { return }
                switch st {
                case .ready:
                    self.progress.interface = SessionTransfer.describe(self.connection.currentPath)
                case .failed, .cancelled:
                    self.abandon("连接中断")
                default: break
                }
            }
            connection.start(queue: queue)
            receive()
        }

        private func receive() {
            connection.receive(minimumIncompleteLength: 1, maximumLength: SessionTransfer.chunkSize) { [weak self] data, _, complete, error in
                guard let self, !self.done else { return }
                if let data, !data.isEmpty { autoreleasepool { self.consume(data) } }
                if self.done { return }
                if error != nil || complete {
                    self.abandon("连接在传输结束前断开")
                    return
                }
                self.receive()
            }
        }

        private func consume(_ d: Data) {
            touch()
            if watchdog == nil { startWatchdog() }
            var cursor = d.startIndex
            while cursor < d.endIndex, !done {
                switch state {
                case .header:
                    let take = min(SessionTransfer.fixedHeaderLength - pending.count, d.endIndex - cursor)
                    pending.append(d[cursor..<(cursor + take)])
                    cursor += take
                    guard pending.count == SessionTransfer.fixedHeaderLength else { continue }
                    let h = pending
                    pending = Data()
                    guard h.prefix(4).elementsEqual(SessionTransfer.magic) else { return fail("收到的数据不是文件传输格式") }
                    let kind = h[h.startIndex + 4]
                    let jl = Int(h.subdata(in: 5..<9).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
                    let pl = Int64(h.subdata(in: 9..<17).withUnsafeBytes { UInt64(littleEndian: $0.loadUnaligned(as: UInt64.self)) })
                    guard jl > 0, jl < SessionTransfer.maxJSONLength, pl >= 0 else { return fail("包头长度不合理") }
                    state = .json(kind: kind, jsonLength: jl, payloadLength: pl)
                case .json(let kind, let jl, let pl):
                    let take = min(jl - pending.count, d.endIndex - cursor)
                    pending.append(d[cursor..<(cursor + take)])
                    cursor += take
                    guard pending.count == jl else { continue }
                    let json = pending
                    pending = Data()
                    guard handleHeader(kind: kind, json: json, payloadLength: pl) else { return }
                    if pl > 0 { state = .payload(remaining: pl) } else { finishPayload(); state = .header }
                case .payload(let remaining):
                    let take = Int(min(remaining, Int64(d.endIndex - cursor)))
                    let slice = d[cursor..<(cursor + take)]
                    cursor += take
                    write(slice)
                    let left = remaining - Int64(take)
                    if left == 0 { finishPayload(); state = .header } else { state = .payload(remaining: left) }
                }
            }
        }

        /// 返回 false 表示已经出错并结束。
        private func handleHeader(kind: UInt8, json: Data, payloadLength: Int64) -> Bool {
            let dec = JSONDecoder()
            switch SessionTransfer.Kind(rawValue: kind) {
            case .begin:
                guard let b = try? dec.decode(SessionTransfer.Begin.self, from: json) else { fail("开始包解析不了"); return false }
                begin = b
                startTime = Date()
                progress.name = b.name
                progress.bytesTotal = b.bytes
                progress.filesTotal = b.files
                progress.discard = b.discard
                progress.stateText = b.discard ? "正在测速（不保存）" : "正在接收"
                if !b.discard {
                    guard let parts = SessionTransfer.safeComponents(b.name), parts.count == 1 else { fail("会话名不安全：\(b.name)"); return false }
                    guard let root = receiver?.root else { fail("接收端已停止"); return false }
                    let dst = root.appendingPathComponent(parts[0], isDirectory: true)
                    do { try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true) }
                    catch { fail("建不了文件夹：\(error.localizedDescription)"); return false }
                    destination = dst
                }
                emit(force: true)
            case .file:
                guard let b = begin, let f = try? dec.decode(SessionTransfer.FileHeader.self, from: json), f.size == payloadLength else {
                    fail("文件包解析不了，或者没有先收到开始包"); return false
                }
                currentPath = f.path
                progress.currentFile = f.path
                hasher = SHA256()
                handle = nil
                if !b.discard {
                    guard let parts = SessionTransfer.safeComponents(f.path), let dst = destination else { fail("文件路径不安全：\(f.path)"); return false }
                    let url = parts.reduce(dst) { $0.appendingPathComponent($1) }
                    do {
                        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                        FileManager.default.createFile(atPath: url.path, contents: nil)
                        handle = try FileHandle(forWritingTo: url)
                    } catch { fail("写不了 \(f.path)：\(error.localizedDescription)"); return false }
                }
            case .liveBegin:
                guard let b = try? dec.decode(LiveBegin.self, from: json) else { fail("实时开始包解析不了"); return false }
                guard let parts = SessionTransfer.safeComponents(b.name), parts.count == 1, let root = receiver?.root else {
                    fail("会话名不安全：\(b.name)"); return false
                }
                let dst = root.appendingPathComponent(parts[0], isDirectory: true)
                do { try FileManager.default.createDirectory(at: dst, withIntermediateDirectories: true) }
                catch { fail("建不了文件夹：\(error.localizedDescription)"); return false }
                begin = SessionTransfer.Begin(name: b.name, files: 0, bytes: 0, discard: false)
                destination = dst
                live = true
                startTime = Date()
                progress.name = b.name
                progress.stateText = "正在实时接收"
                emit(force: true)
                receiver?.onLiveBegin?(b, dst)
            case .liveFrame:
                guard live else { fail("没有先收到实时开始包"); return false }
                liveInfo = json
                livePayload = Data()
                livePayload.reserveCapacity(Int(payloadLength))
                currentPath = ""
            case .fileHash:
                guard let h = try? dec.decode(SessionTransfer.FileHash.self, from: json) else { fail("校验包解析不了"); return false }
                if digests[h.path] != h.sha256 { errors.append("校验不一致：\(h.path)") }
            case .end:
                complete()
                return false
            case nil:
                fail("未知的包类型 \(kind)")
                return false
            }
            return true
        }

        private func write(_ slice: Data) {
            if liveInfo != nil {
                livePayload.append(slice)
            } else if let handle {
                do { try handle.write(contentsOf: slice) } catch {
                    errors.append("写 \(currentPath) 出错：\(error.localizedDescription)")
                    try? handle.close()
                    self.handle = nil
                }
                hasher.update(data: slice)
            }
            progress.bytesDone += Int64(slice.count)
            let t = Date().timeIntervalSince(startTime)
            progress.seconds = t
            progress.recentBytesPerSecond = window.add(t: t, bytes: progress.bytesDone)
            emit(force: false)
        }

        /// 一个包的内容收完。文件包：关文件、记下校验值；实时帧：整帧交给上层。
        private func finishPayload() {
            if let info = liveInfo {
                liveInfo = nil
                progress.filesDone += 1
                let payload = livePayload
                livePayload = Data()
                receiver?.onLiveFrame?(info, payload)
                return
            }
            guard !currentPath.isEmpty else { return }
            if begin?.discard == false {
                try? handle?.close()
                handle = nil
                digests[currentPath] = SessionTransfer.hex(hasher.finalize())
            }
            progress.filesDone += 1
            currentPath = ""
        }

        private func complete() {
            let seconds = Date().timeIntervalSince(startTime)
            if let b = begin, !live, progress.bytesDone != b.bytes { errors.append("字节数不符：应为 \(b.bytes)，收到 \(progress.bytesDone)") }
            let ack = TransferAck(ok: errors.isEmpty, files: progress.filesDone, bytes: progress.bytesDone, seconds: seconds, errors: errors)
            progress.seconds = seconds
            progress.stateText = ack.ok ? "完成" : "完成，但有错误"
            emit(force: true)
            sendAck(ack)
            finish(ack)
        }

        private func fail(_ message: String) {
            errors.append(message)
            let ack = TransferAck(ok: false, files: progress.filesDone, bytes: progress.bytesDone,
                                  seconds: Date().timeIntervalSince(startTime), errors: errors)
            progress.stateText = message
            emit(force: true)
            sendAck(ack)
            finish(ack)
        }

        private func abandon(_ message: String) {
            guard !done else { return }
            try? handle?.close()
            if begin != nil {
                errors.append(message)
                progress.stateText = message
                emit(force: true)
                finish(TransferAck(ok: false, files: progress.filesDone, bytes: progress.bytesDone,
                                   seconds: Date().timeIntervalSince(startTime), errors: errors))
            } else {
                done = true
                watchdog?.cancel()
                watchdog = nil
                receiver?.remove(connection)
            }
        }

        private func sendAck(_ ack: TransferAck) {
            guard let json = try? JSONEncoder().encode(ack) else { return }
            var out = Data()
            var len = UInt32(json.count).littleEndian
            withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
            out.append(json)
            let c = connection
            c.send(content: out, completion: .contentProcessed { _ in
                // 让发送端先读到确认，再关连接。
                DispatchQueue.global().asyncAfter(deadline: .now() + 1.0) { c.cancel() }
            })
        }

        private func finish(_ ack: TransferAck) {
            guard !done else { return }
            done = true
            watchdog?.cancel()
            watchdog = nil
            if live { receiver?.onLiveEnd?() }
            try? handle?.close()
            receiver?.onFinished?(ack, begin?.discard == false ? destination : nil)
            receiver?.remove(connection)
        }

        private func emit(force: Bool) {
            let now = Date()
            guard force || now.timeIntervalSince(lastEmit) >= 0.2 else { return }
            lastEmit = now
            receiver?.onProgress?(progress)
        }
    }
}

// MARK: - 实时发送端

/// 采集时把每一帧实时发给接收端。不阻塞调用方：在途的帧数到上限时 canAccept 为 false，调用方丢掉这一帧并调 noteDropped。
/// 发未压缩画面时只走指定的网络接口（数据线）：4K 30 fps 约 373 MB/s，Wi-Fi 实测只有 39 MB/s，走不了。
/// 发压缩后的视频（LiveBegin.pixel_format = "hevc"，见 LiveVideoCodec.swift）时约 10 MB/s，可以不限定接口。
public final class LiveSender {
    public struct Stats {
        public var connected = false
        public var sent = 0
        public var dropped = 0
        public var bytes: Int64 = 0
        public var interface = ""
        public var failure: String?
    }

    public var onStats: ((Stats) -> Void)?
    public var onLog: ((String) -> Void)?

    private let connection: NWConnection
    private let queue = DispatchQueue(label: "propscan.live.send", autoreleaseFrequency: .workItem)
    private let lock = NSLock()
    private var stats = Stats()
    private var inFlight = 0
    private var droppedSinceLast = 0
    private let maxInFlight: Int
    private var lastEmit = Date.distantPast

    public init(endpoint: NWEndpoint, requiredInterface: NWInterface?, maxInFlight: Int = 6) {
        let params = NWParameters.tcp
        if let requiredInterface { params.requiredInterface = requiredInterface }
        if let tcp = params.defaultProtocolStack.transportProtocol as? NWProtocolTCP.Options { tcp.connectionTimeout = 5 }
        connection = NWConnection(to: endpoint, using: params)
        self.maxInFlight = maxInFlight
    }

    public var current: Stats { lock.lock(); defer { lock.unlock() }; return stats }

    /// 连接并发送开始包。连不上时 stats.failure 有值，canAccept 一直为 false。
    public func start(_ begin: LiveBegin) {
        connection.stateUpdateHandler = { [weak self] st in
            guard let self else { return }
            self.onLog?("实时发送连接状态：\(st)")
            switch st {
            case .ready:
                if let json = try? JSONEncoder().encode(begin) {
                    self.connection.send(content: SessionTransfer.frameHeader(kind: .liveBegin, json: json, payloadLength: 0),
                                         completion: .contentProcessed { _ in })
                }
                self.update { $0.connected = true; $0.interface = SessionTransfer.describe(self.connection.currentPath) }
            case .failed(let e):
                self.update { $0.connected = false; $0.failure = "连接失败：\(e.localizedDescription)" }
            case .waiting(let e):
                self.update { $0.failure = "等待通路：\(e.localizedDescription)" }
            case .cancelled:
                self.update { $0.connected = false }
            default: break
            }
        }
        connection.start(queue: queue)
    }

    public var canAccept: Bool {
        lock.lock(); defer { lock.unlock() }
        return stats.connected && inFlight < maxInFlight
    }

    public func noteDropped() {
        lock.lock(); stats.dropped += 1; droppedSinceLast += 1; lock.unlock()
    }

    /// info 里要有各段长度。未压缩：y_len、cbcr_len、depth_len、conf_len，planes 依次是 Y、CbCr、深度、置信度。
    /// 压缩：video_len、key、nal_len、关键帧另带 params（base64 的 VPS、SPS、PPS）、depth_len、conf_len，planes 依次是视频、深度、置信度。
    public func send(info: [String: Any], planes: [Data]) {
        send(planes: planes) { dropped in
            var line = info
            line["dropped_before"] = dropped
            guard JSONSerialization.isValidJSONObject(line) else { return nil }
            return try? JSONSerialization.data(withJSONObject: line)
        }
    }

    /// 同上，但每帧信息的主体用与本地原始记录共用的那一份 JSON（只序列化一次，见 FramePayload.swift），
    /// 这里只把 extra（各段长度等）与 dropped_before 另外序列化后拼上。
    public func send(common: SharedJSONObject, extra: [String: Any], planes: [Data]) {
        send(planes: planes) { dropped in
            var e = extra
            e["dropped_before"] = dropped
            return common.data(adding: e)
        }
    }

    private func send(planes: [Data], json makeJSON: (Int) -> Data?) {
        lock.lock()
        let dropped = droppedSinceLast
        droppedSinceLast = 0
        inFlight += 1
        lock.unlock()
        guard let json = makeJSON(dropped) else {
            lock.lock(); inFlight -= 1; lock.unlock()
            return
        }
        let total = planes.reduce(0) { $0 + $1.count }
        let header = SessionTransfer.frameHeader(kind: .liveFrame, json: json, payloadLength: Int64(total))
        connection.batch {
            connection.send(content: header, completion: .contentProcessed { _ in })
            for (i, p) in planes.enumerated() {
                let last = i == planes.count - 1
                connection.send(content: p, completion: .contentProcessed { [weak self] err in
                    guard let self, last else { return }
                    self.lock.lock()
                    self.inFlight -= 1
                    if err == nil { self.stats.sent += 1; self.stats.bytes += Int64(total) } else { self.stats.failure = "发送失败：\(err!.localizedDescription)" }
                    self.lock.unlock()
                    self.emit()
                })
            }
        }
    }

    /// 采集结束后补发的小文件（imu.csv、events.jsonl、coverage.json）。
    public func sendFile(path: String, data: Data) {
        guard let json = try? JSONEncoder().encode(SessionTransfer.FileHeader(path: path, size: Int64(data.count))),
              let hj = try? JSONEncoder().encode(SessionTransfer.FileHash(path: path, sha256: SessionTransfer.hex(SHA256.hash(data: data)))) else { return }
        connection.send(content: SessionTransfer.frameHeader(kind: .file, json: json, payloadLength: Int64(data.count)) + data,
                        completion: .contentProcessed { _ in })
        connection.send(content: SessionTransfer.frameHeader(kind: .fileHash, json: hj, payloadLength: 0), completion: .contentProcessed { _ in })
    }

    /// Stop discovery/fallback owners can release an unsuccessful connection without sending an end packet.
    public func cancel() { connection.cancel() }

    /// 发结束包，等接收端确认（最多 timeout 秒），然后关连接。
    public func finish(timeout: Double = 15, completion: @escaping (TransferAck?) -> Void) {
        guard current.connected, let json = try? JSONEncoder().encode(SessionTransfer.Empty()) else {
            connection.cancel(); completion(nil); return
        }
        var done = false
        let finishOnce: (TransferAck?) -> Void = { [weak self] ack in
            guard let self else { return }
            self.lock.lock(); let first = !done; done = true; self.lock.unlock()
            guard first else { return }
            self.connection.cancel()
            completion(ack)
        }
        connection.send(content: SessionTransfer.frameHeader(kind: .end, json: json, payloadLength: 0), completion: .contentProcessed { _ in })
        connection.receive(minimumIncompleteLength: 4, maximumLength: 4) { [weak self] data, _, _, _ in
            guard let self, let data, data.count == 4 else { finishOnce(nil); return }
            let len = Int(data.withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
            self.connection.receive(minimumIncompleteLength: len, maximumLength: len) { body, _, _, _ in
                finishOnce(body.flatMap { try? JSONDecoder().decode(TransferAck.self, from: $0) })
            }
        }
        queue.asyncAfter(deadline: .now() + timeout) { finishOnce(nil) }
    }

    private func update(_ change: (inout Stats) -> Void) {
        lock.lock(); change(&stats); let s = stats; lock.unlock()
        onStats?(s)
    }

    private func emit() {
        lock.lock()
        let now = Date()
        guard now.timeIntervalSince(lastEmit) >= 0.25 else { lock.unlock(); return }
        lastEmit = now
        let s = stats
        lock.unlock()
        onStats?(s)
    }
}

