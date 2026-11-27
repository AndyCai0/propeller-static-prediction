import AppKit
import AVFoundation
import CoreImage
import Foundation
import PropScanCore
import simd

/// 实时采集的 Mac 端（2026-09-21 Andy 定）：iPhone 把每一帧的画面、深度和每帧信息发过来，
/// 这里做三件事：存盘、找桨并统计视角覆盖、给界面出预览。
/// 存盘的格式与 iPhone 本地写的会话相同（meta.json、frames/ 每秒约 10 帧、raw/ 全部帧），所以流水线不用改。
/// 画面有两种来法（LiveBegin.pixel_format）：
///   "hevc"（默认，Andy 2026-09-21 晚定）：iPhone 压好的 HEVC。收到的压缩数据原样写进 raw/video.mov，不再压一遍；
///     另外每帧解码一次，给找桨、frames/ 的 JPEG 和预览用。中途少了一帧时，后面的帧要等到下一个关键帧才接着写。
///   "420f"：未压缩画面，raw/video.mov 由 Mac 压成 ProRes 422 HQ。
/// 找桨与覆盖统计用的是 PropScanCore 里与 iPhone 端同一份 GuideEngine。
/// 深度（2026-10-03 起）：新版手机发来的深度与置信度是压缩后的字节（帧信息里 depth_codec 为 "zlib"，与 raw/depth.bin 的存法相同），
///   这里原样写进 raw/depth.bin，只为找桨、frames/ 与实时建模解压一次；旧版手机发未压缩的，照旧由这里压缩后写入。
///   两种情况下 depth.bin 与 depth_index.jsonl 的格式都与之前相同。
@MainActor
final class LiveCapture: ObservableObject {
    @Published var active = false
    @Published var sessionName = ""
    @Published var framesReceived = 0
    @Published var droppedByPhone = 0
    @Published var droppedOnMac = 0
    @Published var rateText = ""
    @Published var trackingText = ""
    @Published var motionWarning = ""
    @Published var motionBlurText = ""
    /// 闪光灯交替（2026-09-28）：meta.json 里开了这个选项时显示设置与最近一帧的命令状态；没开时为空。只显示，不改重建。
    @Published var torchText = ""
    /// 手机端最近一秒的回调计时（2026-10-03，手机随帧发来 timing）；旧版手机不发，为空。
    @Published var phoneTimingText = ""
    /// 界面上显示的覆盖状态。手机随帧发来自己的那一份时就用手机的（两边显示完全相同，Andy 2026-09-21 定）；
    /// 手机没有发（旧版手机端）时用 Mac 自己算的。
    @Published var guide = GuideStatus()
    @Published var guideFromPhone = false
    @Published var preview: NSImage?
    /// 预览画面上的框线：8 个角在画面里的位置（0 到 1 的比例坐标），顺序同 GuideLogic.boxCorners；没有找到桨时为空。
    @Published var previewBox: [CGPoint] = []
    @Published var previewBoxQualifies = false
    /// 板模式：预览画面上的标记板外形（0 到 1 的比例坐标，按顺序连成闭合折线）；没有时为空。
    @Published var previewBoard: [CGPoint] = []
    @Published var lastError: String?
    /// 实时建模（LiveRecon.swift）的状态；开关存在 UserDefaults（LiveRecon.Keys.enabled，默认开）
    @Published var recon = LiveRecon.State()
    @Published var reconEnabled = LiveRecon.enabledSetting

    var importRoot: URL
    var onSessionSaved: (() -> Void)?

    private let workQueue = DispatchQueue(label: "propscan.live.record", qos: .userInitiated, autoreleaseFrequency: .workItem)
    nonisolated(unsafe) private var worker: Worker?
    nonisolated(unsafe) private var backlog = 0
    nonisolated(unsafe) private var backlogLimit = 8
    private let backlogLock = NSLock()

    init(importRoot: URL) { self.importRoot = importRoot }

    /// 实时建模的开关。关掉时正在进行的会话后面的帧不再计算、不做收尾；打开只对下一次采集起作用。
    func setReconEnabled(_ on: Bool) {
        UserDefaults.standard.set(on, forKey: LiveRecon.Keys.enabled)
        reconEnabled = on
        if !on { workQueue.async { [self] in worker?.cancelRecon() } }
    }

    /// 接到 TransferReceiver 的三个回调上。回调在网络队列上来，这里只排队，不做重活。
    nonisolated func attach(to receiver: TransferReceiver) {
        receiver.onLiveBegin = { [weak self] begin, _ in self?.begin(begin) }
        receiver.onLiveFrame = { [weak self] info, payload in self?.frame(info, payload) }
        receiver.onLiveEnd = { [weak self] in self?.end() }
    }

    nonisolated private func begin(_ b: LiveBegin) {
        // 未压缩每帧 12.6 MB，只让 8 帧排队；压缩后每帧约 0.3 MB，放宽到 90 帧。
        backlogLock.lock(); backlogLimit = b.pixel_format == "hevc" ? 90 : 8; backlogLock.unlock()
        workQueue.async { [self] in
            let root = MainActor.assumeIsolatedOrRead { self.importRoot }
            do {
                let w = try Worker(root: root, begin: b)
                w.onStatus = { [weak self] st in Task { @MainActor in if self?.guideFromPhone != true { self?.guide = st } } }
                w.onPhoneStatus = { [weak self] st in Task { @MainActor in self?.guideFromPhone = true; self?.guide = st } }
                w.onRecon = { [weak self] st in Task { @MainActor in self?.recon = st } }
                worker = w
                Task { @MainActor in
                    self.active = true
                    self.sessionName = b.name
                    self.framesReceived = 0; self.droppedByPhone = 0; self.droppedOnMac = 0
                    self.guide = GuideStatus(); self.guideFromPhone = false; self.lastError = nil
                    self.torchText = w.torchSpec.map { $0.summary + "（等手机开始）" } ?? ""
                    self.phoneTimingText = ""
                    self.recon = LiveRecon.State()
                    self.recon.enabled = w.reconActive
                    if !w.reconActive { self.recon.status = LiveRecon.enabledSetting ? "这个会话不做实时建模（不是板模式，或建不起来，见接收日志）" : "实时建模已关掉" }
                }
            } catch {
                Task { @MainActor in self.lastError = "实时采集无法开始：\(error.localizedDescription)" }
            }
        }
    }

    nonisolated private func frame(_ info: Data, _ payload: Data) {
        backlogLock.lock()
        if backlog >= backlogLimit {               // 存盘跟不上时丢帧，不让内存无限增长
            backlogLock.unlock()
            workQueue.async { [self] in worker?.frameLost() }
            Task { @MainActor in self.droppedOnMac += 1 }
            return
        }
        backlog += 1
        backlogLock.unlock()
        workQueue.async { [self] in
            defer { backlogLock.lock(); backlog -= 1; backlogLock.unlock() }
            guard let w = worker else { return }
            let r = w.append(infoJSON: info, payload: payload)
            if r.publish {
                let snap = w.snapshot
                Task { @MainActor in
                    self.framesReceived = snap.frames
                    self.droppedByPhone = snap.droppedByPhone
                    self.droppedOnMac += snap.encoderDropsDelta
                    self.rateText = snap.rateText
                    self.trackingText = snap.tracking
                    self.motionWarning = snap.motionWarning
                    self.motionBlurText = snap.motionBlurText
                    if !snap.torchText.isEmpty { self.torchText = snap.torchText }
                    if !snap.timingText.isEmpty { self.phoneTimingText = snap.timingText }
                    if let img = snap.preview {
                        self.preview = img; self.previewBox = snap.previewBox; self.previewBoxQualifies = snap.previewBoxQualifies
                        self.previewBoard = snap.previewBoard
                    }
                    if let e = snap.error { self.lastError = e }
                }
            }
        }
    }

    nonisolated private func end() {
        workQueue.async { [self] in
            guard let w = worker else { return }
            worker = nil
            w.finish {
                Task { @MainActor in
                    self.active = false
                    self.onSessionSaved?()
                }
            }
        }
    }
}

extension MainActor {
    /// importRoot 只在主线程上改；这里在后台读一个 URL 值，读到旧值也无妨。
    nonisolated static func assumeIsolatedOrRead<T>(_ body: @MainActor () -> T) -> T {
        if Thread.isMainThread { return MainActor.assumeIsolated(body) }
        return DispatchQueue.main.sync { MainActor.assumeIsolated(body) }
    }
}

/// 一个实时会话的存盘与计算。只在 LiveCapture.workQueue 上用。
private final class Worker {
    struct Snapshot {
        var frames = 0
        var droppedByPhone = 0
        var encoderDropsDelta = 0
        var rateText = ""
        var tracking = ""
        var motionWarning = ""
        var motionBlurText = ""
        var torchText = ""
        var timingText = ""
        var preview: NSImage?
        var previewBox: [CGPoint] = []
        var previewBoxQualifies = false
        var previewBoard: [CGPoint] = []
        var error: String?
    }

    var onStatus: ((GuideStatus) -> Void)?
    /// 手机随帧发来的覆盖状态。
    var onPhoneStatus: ((GuideStatus) -> Void)?
    /// 实时建模的状态（在重建队列上回调）
    var onRecon: ((LiveRecon.State) -> Void)? { didSet { liveRecon?.onState = onRecon } }
    /// 实时建模（板模式、开关开着时才有）
    private var liveRecon: LiveRecon?
    var reconActive: Bool { liveRecon != nil }
    private var lastPhoneHeightCheck = Date.distantPast
    private var phoneHeightSent: (Double, Double)?
    private(set) var snapshot = Snapshot()
    /// meta.json 的 torch_strobe（闪光灯交替）；没开时为 nil。
    let torchSpec: TorchStrobeSpec?
    private var torchFramesOn = 0
    private var torchFramesOff = 0

    private let folder: SessionFolderWriter
    private let rawURL: URL
    private let width: Int
    private let height: Int
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var framesHandle: FileHandle?
    private var depthHandle: FileHandle?
    private var depthIndexHandle: FileHandle?
    private var depthOffset: Int64 = 0
    private var depthIndex = 0
    private var videoIndex = 0
    private var framesIndex = 0
    private var firstT: Double?
    private var lastFramesT = -1.0
    private var lastPublish = Date.distantPast
    private var lastPreview = Date.distantPast
    private var bytesWindow: [(Date, Int)] = []
    private var lastPoseT = 0.0
    private let guide: GuideEngine
    private let hevc: Bool
    private let decoder = LiveHEVCDecoder()
    private var waitingForKey = true
    private var lastWrittenPTS = -1.0
    private var lastLoggedError: String?
    private var sawPhoneStatus = false
    private var sawPhoneTiming = false
    /// 发送端第一帧带来的颜色标注，标到这里的画面缓冲上，存 JPEG 时 Core Image 按它换算颜色。
    private var colour: [String: String] = [:]
    private var lastCamera: GuideCamera?
    /// 手机发来的桨的位置，画框线用；手机没发时用 Mac 自己找到的。
    private var phoneBox: (location: PropLocation, radius: Float, qualifies: Bool)?
    /// 手机发来的板外形（板模式，状态里有 step 时）：两边画同一份；手机是旧版、没有这一项时用 Mac 自己认出的。
    private var phoneBoard: [SIMD3<Float>]?
    private var phoneSendsBoard = false
    private let ci = CIContext(options: [.cacheIntermediates: false])
    private let srgb = CGColorSpace(name: CGColorSpace.sRGB)!

    init(root: URL, begin: LiveBegin) throws {
        let meta = try JSONCoding.decoder.decode(SessionMeta.self, from: Data(begin.meta_json.utf8))
        folder = try SessionFolderWriter(root: root, meta: meta)
        rawURL = folder.folderURL.appendingPathComponent("raw", isDirectory: true)
        if let mj = try? JSONSerialization.jsonObject(with: Data(begin.meta_json.utf8)) as? [String: Any] {
            liveRecon = LiveRecon(folder: folder.folderURL, metaJSON: mj)
        }
        width = begin.width; height = begin.height
        hevc = begin.pixel_format == "hevc"
        FrameReceiver.appendToFile("实时采集 协议版本 \(begin.live_protocol ?? 1)（2 起深度可能压缩后发送）")
        // 与手机端相同：meta.json 的 pose_source 为 board（桌面上有 iPad 标记板）时用板模式找桨。
        guide = GuideEngine(meta: meta)
        // 板模式重新锚定（2026-10-04，DESIGN.md §13.37）：与手机端相同，每 0.25 秒在 1/4 灰度图上解 ArUco 板位姿
        if guide.boardMode, let solver = BoardAnchorSolver(board: meta.board) {
            guide.boardAnchorSolver = { luma, w, h, cam, t in solver.solve(luma: luma, width: w, height: h, camera: cam, time: t) }
        }
        // 覆盖图只认本身按 board_gate_v1 判定合格的帧（2026-11-20，与手机端、流水线相同）
        if guide.boardMode, let gate = BoardGateV1(board: meta.board) {
            guide.boardGateSolver = { luma, w, h, cam in gate.evaluate(luma: luma, width: w, height: h, camera: cam) }
        }
        torchSpec = meta.torch_strobe
        let fm = FileManager.default
        try fm.createDirectory(at: rawURL, withIntermediateDirectories: true)
        func open(_ name: String) throws -> FileHandle {
            let u = rawURL.appendingPathComponent(name)
            fm.createFile(atPath: u.path, contents: nil)
            return try FileHandle(forWritingTo: u)
        }
        framesHandle = try open("video_frames.jsonl")
        depthHandle = try open("depth.bin")
        depthIndexHandle = try open("depth_index.jsonl")

        if !hevc { try startWriter(format: nil) }          // 压缩的要等第一个关键帧带来格式信息

        let rawMeta: [String: Any] = [
            "recorded_by": hevc ? "PropScanMac（实时接收，iPhone 压好的 HEVC 原样写入）" : "PropScanMac（实时接收，无压缩帧经数据线传来）",
            "video": ["file": "video.mov", "codec": hevc ? "hevc" : "prores422hq", "width": width, "height": height, "nominal_fps": begin.fps,
                      "source_pixel_format": begin.pixel_format, "pts": "sensor timestamp minus first frame timestamp, seconds"],
            "depth": ["file": "depth.bin", "index": "depth_index.jsonl", "codec": "zlib (raw DEFLATE, RFC 1951)",
                      "depth_format": "float32_le_meters", "conf_format": "uint8"],
            "timebase": "seconds since boot on the iPhone (ARKit)"]
        if let d = try? JSONSerialization.data(withJSONObject: rawMeta, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: rawURL.appendingPathComponent("raw_meta.json"))
        }
        guide.onStatus = { [weak self] st in self?.onStatus?(st) }
    }

    /// format 为 nil：未压缩画面，压成 ProRes。否则把 iPhone 压好的数据原样写入。
    private func startWriter(format: CMVideoFormatDescription?) throws {
        let videoURL = rawURL.appendingPathComponent("video.mov")
        try? FileManager.default.removeItem(at: videoURL)
        let w = try AVAssetWriter(outputURL: videoURL, fileType: .mov)
        let inp: AVAssetWriterInput
        if let format {
            inp = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: format)
        } else {
            inp = AVAssetWriterInput(mediaType: .video, outputSettings: [
                AVVideoCodecKey: AVVideoCodecType.proRes422HQ, AVVideoWidthKey: width, AVVideoHeightKey: height])
            adaptor = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey as String: width, kCVPixelBufferHeightKey as String: height])
        }
        inp.expectsMediaDataInRealTime = true
        guard w.canAdd(inp) else { throw NSError(domain: "PropScanMac", code: 1, userInfo: [NSLocalizedDescriptionKey: "无法建立视频写入"]) }
        w.add(inp)
        guard w.startWriting() else { throw w.error ?? NSError(domain: "PropScanMac", code: 2) }
        w.startSession(atSourceTime: .zero)
        writer = w; input = inp
    }

    /// 有一帧没有到这里（排队太长被丢掉）。压缩的视频少了一帧，后面的帧解不出来，要等下一个关键帧。
    func frameLost() { if hevc { waitingForKey = true } }

    /// 压缩的一帧：原样写进视频文件，并解码出画面。
    private func appendCompressed(_ video: Data, info: [String: Any], pts: Double) -> (pixelBuffer: CVPixelBuffer?, written: Int?) {
        let isKey = (info["key"] as? NSNumber)?.boolValue ?? false
        if waitingForKey, !isKey {
            snapshot.encoderDropsDelta += 1
            return (nil, nil)
        }
        let sets = (info["params"] as? [String])?.compactMap { Data(base64Encoded: $0) } ?? []
        let nal = (info["nal_len"] as? NSNumber)?.intValue ?? 4
        // 写入器遇到不递增的时间戳会整个失败。压好的帧不能丢（后面的帧要参考它），所以把时间往后挪半毫秒；真实时间仍记在 video_frames.jsonl 里。
        let pts = pts > lastWrittenPTS ? pts : lastWrittenPTS + 0.0005
        guard let sample = decoder.sampleBuffer(data: video, isKey: isKey, parameterSets: sets, nalLength: nal, pts: pts) else {
            snapshot.error = "收到的视频帧无法解析"
            waitingForKey = true
            return (nil, nil)
        }
        if writer == nil {
            do { try startWriter(format: decoder.format) } catch {
                snapshot.error = "无法开始写视频：\(error.localizedDescription)"
                return (nil, nil)
            }
        }
        waitingForKey = false
        var written: Int?
        if let input, writer?.status == .writing {
            var waited = 0
            while !input.isReadyForMoreMediaData, waited < 200 { usleep(1000); waited += 1 }
            if input.isReadyForMoreMediaData, input.append(sample) {
                written = videoIndex
                videoIndex += 1
                lastWrittenPTS = pts
            }
        }
        if written == nil {
            snapshot.error = "写视频帧失败：\(writer?.error?.localizedDescription ?? "写入跟不上")"
            snapshot.encoderDropsDelta += 1
            waitingForKey = true
            return (nil, nil)
        }
        return (decoder.decode(sample), written)
    }

    func append(infoJSON: Data, payload: Data) -> (publish: Bool, Void) {
        guard var info = (try? JSONSerialization.jsonObject(with: infoJSON)) as? [String: Any] else { return (false, ()) }
        func int(_ k: String) -> Int { (info[k] as? NSNumber)?.intValue ?? 0 }
        let yLen = int("y_len"), cLen = int("cbcr_len"), dLen = int("depth_len"), confLen = int("conf_len")
        let depthCodec = info["depth_codec"] as? String, confCodec = info["conf_codec"] as? String
        let depthRawLen = int("depth_raw_len"), confRawLen = int("conf_raw_len")      // 下面会把这些键从 info 里去掉，先取出
        let dw = int("depth_w"), dh = int("depth_h")
        let head = hevc ? int("video_len") : yLen + cLen          // 画面这一段的长度，后面是深度和置信度
        guard hevc ? head > 0 : (yLen == width * height && cLen == width * height / 2), payload.count == head + dLen + confLen else {
            snapshot.error = "收到的帧大小不符"
            frameLost()
            return (true, ())
        }
        if let e = snapshot.error, e != lastLoggedError {
            lastLoggedError = e
            FrameReceiver.appendToFile("实时采集 出错：\(e)（已收到 \(snapshot.frames) 帧）")
        }
        let t = (info["t"] as? NSNumber)?.doubleValue ?? 0
        if firstT == nil { firstT = t }
        let pts = t - (firstT ?? t)
        snapshot.frames += 1
        snapshot.droppedByPhone += int("dropped_before")
        snapshot.tracking = info["tracking"] as? String ?? ""
        if let spec = torchSpec {
            // 手机随每帧发来 torch_k（开始后的帧号）与 torch_cmd（处理这一帧时最近一次下达的命令）；只统计、显示
            if let k = (info["torch_k"] as? NSNumber)?.intValue {
                let on = (info["torch_cmd"] as? NSNumber)?.boolValue ?? false
                if on { torchFramesOn += 1 } else { torchFramesOff += 1 }
                if spec.isPose {
                    // 按位姿触发（2026-10-03）：手机随每帧发来已有几格、触发了几次
                    let done = (info["torch_cells_done"] as? NSNumber)?.intValue ?? 0
                    let bursts = (info["torch_bursts"] as? NSNumber)?.intValue ?? 0
                    snapshot.torchText = "闪光灯按位置触发（每次开 \(spec.burst_frames) 帧）：明暗格 已有 \(done)/\(spec.cells.cellCount)、触发 \(bursts) 次；现在\(on ? "开" : "关")"
                } else {
                    snapshot.torchText = "闪光灯固定周期（每 \(spec.period_frames) 帧切换，亮度 \(String(format: "%.1f", spec.level))）：第 \(k) 帧，命令\(on ? "开" : "关")；已收命令为开的帧 \(torchFramesOn)、为关的帧 \(torchFramesOff)"
                }
            } else {
                snapshot.torchText = spec.summary + "（手机还没开始）"
            }
        }
        if let g = info["guide"], let d = try? JSONSerialization.data(withJSONObject: g),
           let st = try? JSONDecoder().decode(GuideStatus.self, from: d) {
            if !sawPhoneStatus {
                sawPhoneStatus = true
                FrameReceiver.appendToFile("实时采集 覆盖状态改用手机发来的一份：\(st.located ? st.summary : st.hint)")
            }
            if let loc = st.propLocation, let r = st.radius { phoneBox = (loc, r, st.qualifies) }
            if st.step != nil { phoneSendsBoard = true; phoneBoard = st.boardOutlinePoints }
            onPhoneStatus?(st)
        }
        info["guide"] = nil
        if let c = info["colour"] as? [String: String] {
            colour = c
            FrameReceiver.appendToFile("实时采集 发送端画面缓冲的颜色标注：\(c)")
        }
        info["colour"] = nil
        if let tm = info["timing"] as? [String: Any] {
            snapshot.timingText = FrameTiming.briefText(tm)
            if !sawPhoneTiming { sawPhoneTiming = true; FrameReceiver.appendToFile("实时采集 收到手机回调计时：\(snapshot.timingText)") }
        }
        info["timing"] = nil
        var pixelBuffer: CVPixelBuffer?
        var written: Int?
        if hevc {
            (pixelBuffer, written) = appendCompressed(payload.subdata(in: 0..<head), info: info, pts: pts)
            // 解码出来的缓冲不一定带全发送端的颜色标注（用"假手机"检验时传递函数没有带到），这里按发送端给的再标一遍。
            if let pb = pixelBuffer { PixelBufferColour.apply(colour, to: pb) }
        }
        for k in ["y_len", "cbcr_len", "video_len", "key", "nal_len", "params", "depth_len", "conf_len", "depth_w", "depth_h", "dropped_before",
                  "depth_codec", "depth_raw_len", "conf_codec", "conf_raw_len"] { info[k] = nil }

        // 未压缩：画面 → 像素缓冲 → ProRes
        if !hevc, let pool = adaptor?.pixelBufferPool { CVPixelBufferPoolCreatePixelBuffer(nil, pool, &pixelBuffer) }
        if !hevc, let pb = pixelBuffer {
            PixelBufferColour.apply(colour, to: pb)
            CVPixelBufferLockBaseAddress(pb, [])
            payload.withUnsafeBytes { raw in
                let src = raw.baseAddress!
                if let y = CVPixelBufferGetBaseAddressOfPlane(pb, 0) {
                    let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                    for r in 0..<height { memcpy(y + r * stride, src + r * width, width) }
                }
                if let c = CVPixelBufferGetBaseAddressOfPlane(pb, 1) {
                    let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
                    for r in 0..<(height / 2) { memcpy(c + r * stride, src + yLen + r * width, width) }
                }
            }
            CVPixelBufferUnlockBaseAddress(pb, [])
            if let input, let adaptor, writer?.status == .writing, input.isReadyForMoreMediaData {
                if adaptor.append(pb, withPresentationTime: CMTime(seconds: pts, preferredTimescale: 1_000_000)) {
                    written = videoIndex
                    videoIndex += 1
                } else {
                    snapshot.error = "写视频帧失败：\(writer?.error?.localizedDescription ?? "未知错误")"
                }
            } else {
                snapshot.encoderDropsDelta += 1
            }
        }

        // 深度与置信度：压缩发来的（新版手机）解压一次给下面用，压缩后的字节原样写进 depth.bin；未压缩的（旧版手机）照旧
        let depthWire = payload.subdata(in: head..<(head + dLen))
        let confWire = confLen > 0 ? payload.subdata(in: (head + dLen)..<payload.count) : nil
        var depth = depthWire, conf = confWire
        if depthCodec == "zlib" {
            if let d = DepthPacket.unpack(depthWire, codec: depthCodec, rawLength: depthRawLen) { depth = d }
            else { snapshot.error = "收到的深度解压失败"; depth = Data() }
        }
        if let cw = confWire, confCodec == "zlib" {
            conf = DepthPacket.unpack(cw, codec: confCodec, rawLength: confRawLen)
            if conf == nil { snapshot.error = "收到的置信度解压失败" }
        }

        // frames/：每秒约 10 帧，与 iPhone 本地写的相同
        var framesIdx: Int?
        if t - lastFramesT >= 0.0999, let pb = pixelBuffer, depth.count > 0, depth.count == dw * dh * 4,   // 开头几帧 ARKit 还没给深度，不写进 frames/
           let jpg = ci.jpegRepresentation(of: CIImage(cvPixelBuffer: pb), colorSpace: srgb,
                                           options: [CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String): 0.85]) {
            lastFramesT = t
            let K = (info["K"] as? [NSNumber])?.map { $0.doubleValue } ?? []
            let pose = (info["pose"] as? [NSNumber])?.map { $0.floatValue }
            let header = FrameHeader(index: framesIndex, t_sec: pts, intrinsics: K, rgb_size: [width, height],
                                     depth_size: [dw, dh], pose_arkit: pose, has_conf: conf != nil)
            if (try? folder.write(CapturedFrame(header: header, jpg: jpg, depth: depth, conf: conf))) != nil {
                framesIdx = framesIndex
                // 实时建模：交出与 frames/NNNNNN.json 相同的帧头字节、深度与这一帧的灰度平面（重建在自己的队列上做，这里只复制）
                if let lr = liveRecon, let hj = try? JSONCoding.frameEncoder.encode(header) {
                    lr.frameWritten(index: framesIndex, headerJSON: hj, info: info, depth: depth, conf: conf, pixelBuffer: pb)
                }
                framesIndex += 1
            }
        }

        // raw/video_frames.jsonl 与 depth.bin
        info["pts"] = pts
        info["i"] = written.map { $0 as Any } ?? NSNull()
        info["dropped"] = written == nil
        info["frames_index"] = framesIdx.map { $0 as Any } ?? NSNull()
        writeLine(info, to: framesHandle)
        if dLen > 0 {
            if depthCodec != nil {
                // 新版手机：发来的就是 depth.bin 的存法（zlib 或 none），原样写入，不再压一遍
                appendPacked(depthWire, depthCodec ?? "none", depthRawLen, confWire, confCodec, confRawLen, dw, dh, t, written)
            } else {
                appendDepth(depth, conf, dw, dh, t, written)
            }
        }

        runGuide(info: info, pixelBuffer: pixelBuffer, depth: depth, conf: conf, dw: dw, dh: dh, t: t)
        passPhoneHeight()

        // 统计与预览
        let now = Date()
        bytesWindow.append((now, payload.count))
        bytesWindow.removeAll { now.timeIntervalSince($0.0) > 1.0 }
        if now.timeIntervalSince(lastPreview) > 0.2, let pb = pixelBuffer {
            lastPreview = now
            let img = CIImage(cvPixelBuffer: pb).transformed(by: CGAffineTransform(scaleX: 0.25, y: 0.25))
            if let cg = ci.createCGImage(img, from: img.extent) {
                snapshot.preview = NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height))
            }
            // 框线：与手机上画的是同一个盒子（GuideLogic.boxCorners），按这一帧的相机投到画面里
            snapshot.previewBox = []
            if let cam = lastCamera, let box = phoneBox ?? guide.box().map({ ($0.location, $0.radius, $0.qualifies) }) {
                var pts: [CGPoint] = []
                for p in GuideLogic.boxCorners(box.location, radius: box.radius) {
                    guard let q = cam.project(p) else { pts = []; break }
                    pts.append(CGPoint(x: CGFloat(q.u / Float(cam.width)), y: CGFloat(q.v / Float(cam.height))))
                }
                snapshot.previewBox = pts
                snapshot.previewBoxQualifies = box.qualifies
            }
            // 板模式：认出的标记板外形，同样按这一帧的相机投到画面里
            snapshot.previewBoard = []
            if let cam = lastCamera, let board = phoneSendsBoard ? phoneBoard : guide.boardOutline() {
                var pts: [CGPoint] = []
                for p in board {
                    guard let q = cam.project(p) else { pts = []; break }
                    pts.append(CGPoint(x: CGFloat(q.u / Float(cam.width)), y: CGFloat(q.v / Float(cam.height))))
                }
                snapshot.previewBoard = pts
            }
        }
        guard now.timeIntervalSince(lastPublish) > 0.2 else { return (false, ()) }
        lastPublish = now
        let rate = Double(bytesWindow.reduce(0) { $0 + $1.1 })
        snapshot.rateText = "\(bytesWindow.count) 帧/秒，" + TransferProgress.rateText(rate)
        return (true, ())
    }

    private func runGuide(info: [String: Any], pixelBuffer: CVPixelBuffer?, depth: Data, conf: Data?, dw: Int, dh: Int, t: Double) {
        guard let K = (info["K"] as? [NSNumber])?.map({ $0.floatValue }), K.count == 4,
              let p = (info["pose"] as? [NSNumber])?.map({ $0.floatValue }), p.count == 16 else { return }
        let T = simd_float4x4(columns: (SIMD4(p[0], p[1], p[2], p[3]), SIMD4(p[4], p[5], p[6], p[7]),
                                        SIMD4(p[8], p[9], p[10], p[11]), SIMD4(p[12], p[13], p[14], p[15])))
        let cam = GuideCamera(transform: T, fx: K[0], fy: K[1], cx: K[2], cy: K[3], width: width, height: height)
        let tracking = (info["tracking"] as? String) == "追踪正常"
        // 运动模糊估计：与 iPhone 端调的是同一个函数
        var blur: Double?
        if let prev = lastCamera, tracking {
            blur = guide.motionBlur(previous: prev, current: cam, dt: t - lastPoseT,
                                    exposure: (info["exposure_s"] as? NSNumber)?.doubleValue ?? 0.01)
        }
        lastCamera = cam; lastPoseT = t
        snapshot.motionWarning = GuideLogic.blurWarning(blur)
        if let blur { snapshot.motionBlurText = GuideLogic.blurText(blur) }
        // 这一帧的画面没有拿到（压缩的视频在等关键帧）时不计入覆盖：这一帧没有存下来。
        guide.process(camera: cam, timestamp: t, tracking: tracking, blurPx: blur, saved: pixelBuffer != nil, inputsFor: { req in
            guard let pb = pixelBuffer, depth.count == dw * dh * 4, CVPixelBufferGetPlaneCount(pb) >= 2 else { return nil }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            guard let y = CVPixelBufferGetBaseAddressOfPlane(pb, 0), let c = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
            let yp = y.assumingMemoryBound(to: UInt8.self), ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            let W = CVPixelBufferGetWidthOfPlane(pb, 0), H = CVPixelBufferGetHeightOfPlane(pb, 0)
            // 2026-10-04：彩色小图与重新锚定用的灰度图都按引擎这一拍的要求取（与手机端相同）
            var rgb: [UInt8] = [], gw = 0, gh = 0
            if req.rgb {
                guard let g = GuideColour.rgbGrid(y: yp, yStride: ys, cbcr: c.assumingMemoryBound(to: UInt8.self),
                                                  cbcrStride: CVPixelBufferGetBytesPerRowOfPlane(pb, 1), width: W, height: H,
                                                  gridWidth: 320) else { return nil }
                rgb = g.rgb; gw = g.w; gh = g.h
            }
            let d = depth.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            var inp = GuideInputs(rgb: rgb, gridW: gw, gridH: gh, depth: d, conf: conf.map { [UInt8]($0) }, depthW: dw, depthH: dh)
            if req.luma, let l = GuideInputs.lumaDown(y: yp, yStride: ys, width: W, height: H, factor: req.lumaFactor) {
                inp.luma = l.luma; inp.lumaW = l.w; inp.lumaH = l.h
            }
            return inp
        }, fullLuma: {
            // board_gate_v1 判定用的原图亮度（2026-11-20）：Mac 收到的是解码后的视频画面，与手机相机原始亮度不完全相同
            guard let pb = pixelBuffer, CVPixelBufferGetPlaneCount(pb) >= 1 else { return nil }
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
            guard let y = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
            let W = CVPixelBufferGetWidthOfPlane(pb, 0), H = CVPixelBufferGetHeightOfPlane(pb, 0), ys = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
            var out = [UInt8](repeating: 0, count: W * H)
            out.withUnsafeMutableBytes { dst in
                for r in 0..<H { memcpy(dst.baseAddress! + r * W, y + r * ys, W) }
            }
            return (out, W, H)
        })
    }

    /// 板模式下 GuideEngine 定下的桨高（与手机端 coverage.json 的 prop_above_board_used_m、settled_at_s 同一个量），每秒查一次，变了才交给实时建模。
    private func passPhoneHeight() {
        guard let lr = liveRecon else { return }
        let now = Date()
        guard now.timeIntervalSince(lastPhoneHeightCheck) > 1.0 else { return }
        lastPhoneHeightCheck = now
        guard let b = guide.summary()["board"] as? [String: Any], let h = (b["prop_above_board_used_m"] as? NSNumber)?.doubleValue,
              let s = (b["settled_at_s"] as? NSNumber)?.doubleValue else { return }
        if let p = phoneHeightSent, p.0 == h, p.1 == s { return }
        phoneHeightSent = (h, s)
        lr.setPhoneHeight(metres: h, settledAtS: s)
    }

    /// 中途关掉实时建模
    func cancelRecon() {
        liveRecon?.cancel()
        liveRecon = nil
    }

    /// 旧版手机发来的未压缩深度：在这里压缩后写入。
    private func appendDepth(_ depth: Data, _ conf: Data?, _ w: Int, _ h: Int, _ t: Double, _ videoIndex: Int?) {
        let (dOut, dCodec) = DepthPacket.pack(depth)
        let c = conf.map { DepthPacket.pack($0) }
        appendPacked(dOut, dCodec, depth.count, c?.0, c?.1, conf?.count ?? 0, w, h, t, videoIndex)
    }

    /// 已经是 depth.bin 存法的字节（zlib 或 none）原样写入；depth_index.jsonl 的每一行与之前相同。
    private func appendPacked(_ dOut: Data, _ dCodec: String, _ dRaw: Int, _ cOut: Data?, _ cCodec: String?, _ cRaw: Int,
                              _ w: Int, _ h: Int, _ t: Double, _ videoIndex: Int?) {
        guard let handle = depthHandle else { return }
        var line: [String: Any] = ["i": depthIndex, "t": t, "w": w, "h": h, "video_i": videoIndex.map { $0 as Any } ?? NSNull(),
                                   "off": depthOffset, "len": dOut.count, "raw_len": dRaw, "codec": dCodec]
        handle.write(dOut)
        depthOffset += Int64(dOut.count)
        if let cOut {
            line["conf_off"] = depthOffset; line["conf_len"] = cOut.count
            line["conf_raw_len"] = cRaw; line["conf_codec"] = cCodec ?? "none"
            handle.write(cOut)
            depthOffset += Int64(cOut.count)
        }
        depthIndex += 1
        writeLine(line, to: depthIndexHandle)
    }

    private func writeLine(_ obj: [String: Any], to handle: FileHandle?) {
        guard let handle, JSONSerialization.isValidJSONObject(obj),
              let d = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { return }
        handle.write(d)
        handle.write(Data([0x0A]))
    }

    /// 收尾：关文件、写 coverage.json、等视频文件写完。
    func finish(_ completion: @escaping () -> Void) {
        try? framesHandle?.close(); try? depthHandle?.close(); try? depthIndexHandle?.close()
        liveRecon?.finish()                     // 最后一次输出与严格收尾在重建队列上做，不等它
        liveRecon = nil
        let sum = guide.summary()
        if JSONSerialization.isValidJSONObject(sum),
           let d = try? JSONSerialization.data(withJSONObject: sum, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: folder.folderURL.appendingPathComponent("coverage_mac.json"))
        }
        input?.markAsFinished()
        if let w = writer, w.status == .writing { w.finishWriting(completionHandler: completion) } else { completion() }
    }
}
