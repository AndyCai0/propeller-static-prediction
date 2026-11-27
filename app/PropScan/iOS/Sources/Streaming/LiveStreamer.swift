import Foundation
import Network
import CoreVideo
import PropScanCore

/// 采集时把每一帧的画面、深度和每帧信息实时发到 Mac（2026-09-21 Andy 定）。收发协议与发送端在 PropScanCore 的
/// SessionTransfer.swift（LiveSender）。两种发法：
///   压缩（默认，Andy 2026-09-21 晚定）：画面压成 HEVC。2026-10-03 起与本地原始记录共用一次编码（SharedVideoEncoder），
///     深度也发压缩后的；4K 30 fps 连深度约 7 MB/s（假手机实测）。优先走数据线，2 秒内没有数据线就走 Wi-Fi。
///   未压缩：每帧 12.6 MB，4K 30 fps 约 380 MB/s，只能走数据线（Wi-Fi 实测 39 MB/s）。
///     2026-09-21 第一次真机实时采集用的是这种，手机平均只有 23.3 帧每秒。
/// 6 秒内没有连上 Mac 就放弃，调用 onUnavailable，采集照常在手机本地进行。
/// 压缩发送未经真机验证：编码、Mac 端接收存盘和找桨用"假手机"在 Mac 上检验过（Core/Tests/run_live_replay.sh … hevc）。
final class LiveStreamer {
    var onText: ((String) -> Void)?
    var onConnected: ((Bool) -> Void)?
    var onUnavailable: (() -> Void)?

    private let meta: SessionMeta
    private let compressed: Bool
    /// 压缩发送时用的编码会话：与本地原始记录共用（2026-10-03 起只编一遍，SharedVideoEncode.swift），由来源在第一帧时设好。
    /// 推流只在编码器的输出队列上收压好的帧（deliver）；结束时 finish 里等它压完。
    var sharedEncoder: SharedVideoEncoder?
    /// 压好的帧中途少发了一帧之后等关键帧（只在编码器的输出队列上用）。
    private var gate = KeyGate()
    private var colourSent = false
    /// 手机端最新的覆盖状态，随下一帧发给 Mac（Andy 2026-09-21：手机上的覆盖图要和 Mac 上的同步）。
    /// Mac 直接显示这一份，两边看到的完全相同；Mac 自己算的那一份只存进 coverage_mac.json 作对照。
    private let guideLock = NSLock()
    private var pendingGuide: Any?
    /// 手机端回调计时的简要（FrameTiming.brief），约每秒一次，随下一帧发给 Mac 显示（2026-10-03）。与 pendingGuide 同一把锁。
    private var pendingTiming: Any?
    private var browser: NWBrowser?
    private let senderLock = NSLock()
    private var storedSender: LiveSender?
    private var sender: LiveSender? {
        get { senderLock.lock(); defer { senderLock.unlock() }; return storedSender }
        set { senderLock.lock(); storedSender = newValue; senderLock.unlock() }
    }
    // Control state belongs to queue; encoder is only finished after the source barrier.
    private var finishing = false
    private var finishResult: CaptureFinishPipeline.Outcome?
    private var finishCallbacks: [(CaptureFinishPipeline.Outcome) -> Void] = []
    private var gaveUp = false
    private let queue = DispatchQueue(label: "propscan.live.control")
    /// 画面的拷贝与发送不在 ARKit 的回调里做：2026-09-21 第一次真机实时采集平均只有 23.3 帧每秒，
    /// 当时每帧在回调里同步拷出 12.6 MB。现在回调里只把画面缓冲留住，交给这个队列去拷和发；
    /// 同时留住的缓冲最多 2 个，多了就丢这一帧，免得占满 ARKit 的缓冲池让它停止送帧。
    private let copyQueue = DispatchQueue(label: "propscan.live.copy", qos: .userInitiated, autoreleaseFrequency: .workItem)
    private let pendingLock = NSLock()
    private var pendingCopies = 0

    init(meta: SessionMeta, compressed: Bool) { self.meta = meta; self.compressed = compressed }

    var canAccept: Bool { sender?.canAccept ?? false }
    var isConnected: Bool { sender?.current.connected ?? false }
    func noteDropped() { if isConnected { sender?.noteDropped() } }

    /// 视频格式定下来之后调用。
    func start(width: Int, height: Int, fps: Double) {
        guard let metaJSON = (try? JSONCoding.metaEncoder.encode(meta)).flatMap({ String(data: $0, encoding: .utf8) }) else { return }
        let hevc = compressed
        let begin = LiveBegin(name: meta.session_id, width: width, height: height, fps: fps, pixel_format: hevc ? "hevc" : "420f", meta_json: metaJSON,
                              live_protocol: 2)
        DiagnosticsLog.write("live", hevc ? "发送方式：HEVC（与本地记录共用一次编码），码率 \(LiveHEVCEncoder.defaultBitrate(width: width, height: height, fps: fps) / 1_000_000) Mbps"
                                          : "发送方式：未压缩画面")
        onText?(hevc ? "实时传到 Mac：正在找 Mac" : "实时传到 Mac：正在经数据线找 Mac")
        let b = NWBrowser(for: .bonjour(type: PropScanStream.serviceType, domain: nil), using: .tcp)
        var firstSeen: NWEndpoint?
        b.browseResultsChangedHandler = { [weak self] results, _ in
            guard let self, self.sender == nil, !self.gaveUp, !self.finishing else { return }
            for r in results {
                let wired = r.interfaces.filter { $0.type == .wiredEthernet }
                    .sorted { ($0.name.hasPrefix("en") ? 0 : 1, $0.name) < ($1.name.hasPrefix("en") ? 0 : 1, $1.name) }
                DiagnosticsLog.write("live", "Bonjour 结果：\(r.endpoint)，接口 \(r.interfaces.map { "\($0.name)/\($0.type)" })")
                if firstSeen == nil { firstSeen = r.endpoint }
                guard let iface = wired.first else { continue }
                self.connect(r.endpoint, iface, begin)
                return
            }
        }
        b.start(queue: queue)
        browser = b
        if hevc {
            // 压缩后的数据量 Wi-Fi 也传得动：2 秒内没有在数据线上找到 Mac，就不限定接口去连。
            queue.asyncAfter(deadline: .now() + 2) { [weak self] in
                guard let self, self.sender == nil, !self.gaveUp, !self.finishing, let ep = firstSeen else { return }
                self.connect(ep, nil, begin)
            }
        }
        queue.asyncAfter(deadline: .now() + 6) { [weak self] in
            guard let self, !self.isConnected, !self.gaveUp, !self.finishing else { return }
            self.giveUp(hevc ? "实时传到 Mac：6 秒内没有连上，未启用（数据照常存在手机里）"
                             : "实时传到 Mac：6 秒内没有经数据线连上，未启用（数据照常存在手机里）")
        }
    }

    private func connect(_ endpoint: NWEndpoint, _ iface: NWInterface?, _ begin: LiveBegin) {
        browser?.cancel(); browser = nil
        DiagnosticsLog.write("live", iface.map { "连接到 \(endpoint)，指定有线接口 \($0.name)" } ?? "连接到 \(endpoint)，不限定接口")
        // 压缩后的帧每帧约 0.3 MB，在途的帧数可以放宽；未压缩每帧 12.6 MB，只留 6 帧。
        let s = LiveSender(endpoint: endpoint, requiredInterface: iface, maxInFlight: compressed ? 90 : 6)
        s.onLog = { DiagnosticsLog.write("live", $0) }
        var wasConnected = false
        s.onStats = { [weak self, weak s] st in
            guard let self else { return }
            self.queue.async {
                guard let s, self.sender === s, !self.finishing else { return }
                if st.connected != wasConnected {
                    wasConnected = st.connected
                    self.onConnected?(st.connected)
                }
                let mb = Double(st.bytes) / 1e6
                self.onText?(st.connected
                    ? String(format: "实时传到 Mac：已发 %d 帧（%.0f MB），丢 %d 帧，经 %@", st.sent, mb, st.dropped, st.interface)
                    : "实时传到 Mac：\(st.failure ?? "未连接")")
            }
        }
        sender = s
        s.start(begin)
    }

    private func giveUp(_ text: String) {
        gaveUp = true
        browser?.cancel(); browser = nil
        sender?.cancel()
        sender = nil
        DiagnosticsLog.write("live", text)
        onText?(text)
        onUnavailable?()
    }

    /// 覆盖状态更新时调用（约每 0.2 秒一次）。
    func updateGuide(_ status: GuideStatus) {
        guard let data = try? JSONEncoder().encode(status), let obj = try? JSONSerialization.jsonObject(with: data) else { return }
        guideLock.lock(); pendingGuide = obj; guideLock.unlock()
    }

    /// 手机端回调计时的一秒汇总（完整汇总，这里只取简要发给 Mac）。
    func updateTiming(_ summary: [String: Any]) {
        let b = FrameTiming.brief(summary)
        guideLock.lock(); pendingTiming = b; guideLock.unlock()
    }

    /// 压缩发送（默认）：画面与本地原始记录共用一次编码，推流只收压好的帧。
    var sharesEncoder: Bool { compressed }

    /// 在 ARKit 的回调里、这一帧能发（canAccept）时调用：取出随这一帧发的覆盖状态、计时简要与（第一帧的）颜色标注。
    func takeExtras(_ pb: CVPixelBuffer) -> [String: Any] {
        var extra: [String: Any] = [:]
        guideLock.lock()
        if let g = pendingGuide { extra["guide"] = g; pendingGuide = nil }
        if let tm = pendingTiming { extra["timing"] = tm; pendingTiming = nil }
        guideLock.unlock()
        if !colourSent {
            // 第一帧带上画面缓冲的颜色标注：Mac 端存 JPEG 时要按同样的标注换算颜色，结果才与手机存的一致。
            colourSent = true
            let colour = PixelBufferColour.read(pb)
            extra["colour"] = colour
            DiagnosticsLog.write("live", "画面缓冲的颜色标注：\(colour)")
        }
        return extra
    }

    /// 压好的一帧（共用编码器的输出队列上，按顺序）。wanted：提交这一帧时推流能收（canAccept）；不能收的帧在回调里已经记过丢帧。
    /// frame 为 nil 是编码器自己丢的帧，不在码流里，不影响后面的帧。中途少发一帧后要等关键帧，并请编码器尽快出一个。
    /// 每帧信息的 JSON 与深度的压缩结果在这里取（多半已在别的队列上做好），与本地原始记录共用。
    func deliver(_ frame: EncodedVideoFrame?, wanted: Bool, depth: DepthPacket?, common: SharedJSONObject, extra: [String: Any]) {
        guard let sender else { return }
        guard let frame else { if wanted { sender.noteDropped() }; return }
        let (pass, req) = gate.admit(isKey: frame.isKey, wanted: wanted)
        if req { sharedEncoder?.requestKeyFrame() }
        guard pass else { if wanted { sender.noteDropped() }; return }
        var line = extra
        line["video_len"] = frame.data.count
        line["key"] = frame.isKey
        line["nal_len"] = frame.nalLength
        if frame.isKey { line["params"] = frame.parameterSets.map { $0.base64EncodedString() } }
        var parts = [frame.data]
        if let depth {
            let p = depth.packed
            line["depth_len"] = p.depth.count; line["depth_codec"] = p.depthCodec; line["depth_raw_len"] = p.depthRawLength
            parts.append(p.depth)
            if let c = p.conf, let cc = p.confCodec {
                line["conf_len"] = c.count; line["conf_codec"] = cc; line["conf_raw_len"] = p.confRawLength
                parts.append(c)
            } else { line["conf_len"] = 0 }
            line["depth_w"] = depth.width; line["depth_h"] = depth.height
        } else {
            line["depth_len"] = 0; line["conf_len"] = 0; line["depth_w"] = 0; line["depth_h"] = 0
        }
        sender.send(common: common, extra: line, planes: parts)
    }

    /// 未压缩画面（设置里关掉“实时发送的视频先压缩”，只走数据线的旧发法）：在 ARKit 的回调里调用，先问 canAccept。
    /// 画面的拷贝、深度的压缩与 JSON 的序列化都在 copyQueue 上做；深度照样发压缩后的。
    func send(pixelBuffer pb: CVPixelBuffer, depth: DepthPacket?, common: SharedJSONObject) {
        guard let sender, !compressed, CVPixelBufferGetPlaneCount(pb) >= 2 else { return }
        let extra = takeExtras(pb)
        pendingLock.lock()
        if pendingCopies >= 2 {
            pendingLock.unlock()
            sender.noteDropped()
            return
        }
        pendingCopies += 1
        pendingLock.unlock()
        copyQueue.async { [self] in
            copyAndSend(sender, pb, depth, common, extra)
            pendingLock.lock(); pendingCopies -= 1; pendingLock.unlock()
        }
    }

    private func copyAndSend(_ sender: LiveSender, _ pb: CVPixelBuffer, _ depth: DepthPacket?, _ common: SharedJSONObject, _ extra: [String: Any]) {
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        guard let y = Self.tightPlane(pb, 0, rowBytes: w, rows: h), let c = Self.tightPlane(pb, 1, rowBytes: w, rows: h / 2) else { return }
        var line = extra
        line["y_len"] = y.count; line["cbcr_len"] = c.count
        var planes = [y, c]
        if let depth {
            let p = depth.packed
            line["depth_len"] = p.depth.count; line["depth_codec"] = p.depthCodec; line["depth_raw_len"] = p.depthRawLength
            planes.append(p.depth)
            if let cb = p.conf, let cc = p.confCodec {
                line["conf_len"] = cb.count; line["conf_codec"] = cc; line["conf_raw_len"] = p.confRawLength
                planes.append(cb)
            } else { line["conf_len"] = 0 }
            line["depth_w"] = depth.width; line["depth_h"] = depth.height
        } else {
            line["depth_len"] = 0; line["conf_len"] = 0; line["depth_w"] = 0; line["depth_h"] = 0
        }
        sender.send(common: common, extra: line, planes: planes)
    }

    /// 把一个平面拷成行间没有填充的字节。
    private static func tightPlane(_ pb: CVPixelBuffer, _ plane: Int, rowBytes: Int, rows: Int) -> Data? {
        guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, plane) else { return nil }
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, plane)
        if stride == rowBytes { return Data(bytes: base, count: rowBytes * rows) }
        var out = Data(count: rowBytes * rows)
        out.withUnsafeMutableBytes { dst in
            for r in 0..<rows { memcpy(dst.baseAddress! + r * rowBytes, base + r * stride, rowBytes) }
        }
        return out
    }

    /// 采集结束：补发小文件，等 Mac 端确认。
    func finish(files: [(path: String, url: URL)], completion: @escaping (CaptureFinishPipeline.Outcome) -> Void) {
        queue.async { [self] in
            if let result = finishResult { completion(result); return }
            finishCallbacks.append(completion)
            guard !finishing else { return }
            finishing = true
            browser?.cancel(); browser = nil
            // Source has stopped. Drain retained pixel copies, then all HEVC callbacks, before end.
            copyQueue.async { [self] in
                sharedEncoder?.finish()
                queue.async { [self] in
                    guard let sender, sender.current.connected else {
                        self.sender?.cancel()
                        completeFinish(.failed("未连接 Mac，未取得接收确认；本地文件保留，可稍后传输"))
                        return
                    }
                    var fileError: String?
                    for f in files {
                        do { sender.sendFile(path: f.path, data: try Data(contentsOf: f.url)) }
                        catch { fileError = "补发 \(f.path) 失败：\(error.localizedDescription)" }
                    }
                    let readError = fileError
                    sender.finish { [self] ack in
                        queue.async {
                            let result: CaptureFinishPipeline.Outcome
                            if let readError { result = .failed(readError) }
                            else if let ack, ack.ok {
                                result = .completed("接收端已确认 \(ack.files) 项；发送时丢 \(sender.current.dropped) 帧。重建进度请在 Mac 查看")
                            } else if let ack { result = .failed("Mac 接收报告错误：" + ack.errors.joined(separator: "；")) }
                            else { result = .failed("结束时未收到 Mac 确认；本地文件保留，可稍后传输") }
                            self.completeFinish(result)
                        }
                    }
                }
            }
        }
    }

    private func completeFinish(_ result: CaptureFinishPipeline.Outcome) {
        finishResult = result
        let callbacks = finishCallbacks
        finishCallbacks.removeAll()
        callbacks.forEach { $0(result) }
    }
}
