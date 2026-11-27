import Foundation
import PropScanCore
import ARKit
import AVFoundation

/// I2 后置路：ARWorldTrackingConfiguration + sceneDepth。
/// 每帧：深度（256×192 float32）与置信度（uint8）只转一次，原始记录、推流、找桨共用；彩色帧交给本地 HEVC 编码与推流。
/// 抽稀的彩色 JPEG（frames/）只在设置“后置路在手机上另存 JPEG 帧”打开时做（2026-10-03 起默认关）。
/// 回调里各阶段的耗时由 FrameTiming 统计，每秒一条 frame_timing 写进 raw/events.jsonl（2026-10-03）。
final class RearARSource: NSObject, FrameSource, ARSessionDelegate {
    var onFrame: ((CapturedFrame) -> Void)?
    var onStatus: ((String) -> Void)?
    var rawRecorder: RawRecorder?
    private(set) var nominalFPS: Double = 60
    /// 按相邻两帧位姿与曝光时间估计的运动模糊（像素），约每 0.2 秒回调一次，给界面提示用。
    var onMotionBlur: ((Double) -> Void)?
    /// 桌面模式的实时角度提示；为 nil 时不做。
    var guide: CaptureGuide?
    /// 把每一帧实时发到 Mac；为 nil 时不做。
    var liveStreamer: LiveStreamer?
    /// 闪光灯试验（2026-09-28 固定周期，2026-10-03 默认按位姿触发）；为 nil 时不做。start() 之前设好（按位姿触发还要先设好 guide）。
    var torchStrobe: TorchStrobeSpec?
    /// 闪光灯试验开始时自动锁定了对焦与曝光：告诉界面（参数为是否锁定成功）。
    var onCameraLockedByStrobe: ((Bool) -> Void)?
    /// 闪光灯试验的状态文字，约每秒一次（按位姿触发时含“明暗格 已有 n/32、触发 m 次”）。
    var onTorchStatus: ((String) -> Void)?
    /// 明暗格各格已记到的开关帧对数变了时调用（各格对数、每格要几对、各环格数；在 ARKit 回调队列上），实时角度提示用（2026-10-10）
    var onTorchCells: (([Int], Int, [Int]) -> Void)?
    private var strober: TorchStrober?
    /// 闪光灯按位姿触发结束时的汇总（TorchTrigger.summary()，含每次开灯的亮度上升比例与是否通过），stop 之后才有；写进 coverage.json 的 torch 一节。
    private(set) var torchSummary: [String: Any]?
    /// 上一帧的时间戳。ARKit 在启动阶段可能把同一帧送两次（2026-09-21 23:17 的采集里第 2、3 帧时间戳相同），
    /// 视频写入遇到不递增的时间戳会整个失败，之后所有帧都写不进去；那次采集两端的完整视频因此都没有存下来。重复的帧在这里直接丢掉。
    private var lastFrameTimestamp: Double = -1
    private(set) var duplicateFrames = 0
    private var lastPose: simd_float4x4?
    private var lastPoseTime: Double = 0
    private var lastBlurReport: Double = 0
    /// 手机端 JPEG 关掉时，按目标帧率交出深度给界面算深度中位数与有效比例（原来这些数来自 frames/ 的帧）。
    var onDepthPreview: ((Data, Int, Int) -> Void)?
    /// 回调计时（只在 queue 上用）
    private let timing = FrameTiming()
    /// 回调之外的准备队列：提前做每帧信息的 JSON 序列化与深度压缩（结果由原始记录与推流共用），以及写 frame_timing 事件。
    private let prepQueue = DispatchQueue(label: "propscan.rear.prep", qos: .userInitiated)
    /// 曝光上限的重设与核对（见 limitExposureDuration）：已重设的次数、是否已核对
    private var exposureLimitApplied = 0
    private var exposureLimitChecked = false
    private var firstFrameTime: Double?
    /// 只编一遍（2026-10-03）：本地原始记录与压缩推流共用的编码会话，第一帧时按画面大小建立。只在 queue 上用。
    private var sharedVideo: SharedVideoEncoder?
    private var sharedVideoTried = false
    private var firstEncodeT: Double?

    let session = ARSession()
    private let queue = DispatchQueue(label: "propscan.rear.ar", qos: .userInitiated)
    private let conversion = PixelConversion()
    private var throttle: FrameThrottle
    private let jpegQuality: Double
    private let saveJPEG: Bool
    private let saveConfidence: Bool
    private let prefer4K: Bool
    private var index = 0
    private var firstTimestamp: Double?
    private var running = false

    init(settings: AppSettings.Snapshot) {
        throttle = FrameThrottle(targetFPS: settings.targetFPS)
        jpegQuality = settings.jpegQuality
        saveJPEG = settings.rearJPEG
        saveConfidence = settings.saveConfidence
        prefer4K = settings.prefer4K
        super.init()
    }

    static func availability() -> SourceAvailability {
        guard ARWorldTrackingConfiguration.isSupported else {
            return .unavailable("此设备不支持 ARKit 世界追踪（模拟器上没有相机）。")
        }
        guard ARWorldTrackingConfiguration.supportsFrameSemantics(.sceneDepth) else {
            return .unavailable("此设备没有 LiDAR，ARKit 不提供 sceneDepth。")
        }
        return .available
    }

    func start() throws {
        if let msg = Self.availability().message { throw CaptureError.unsupported(msg) }
        let config = ARWorldTrackingConfiguration()
        config.frameSemantics = [.sceneDepth]
        config.isAutoFocusEnabled = true
        config.environmentTexturing = .none
        // 视频格式。打开「后置路用 4K 视频」时取像素数最多的格式，同样大小取帧率最高的；
        // 否则取 1920×1440（4:3，视场最大）里帧率最高的；找不到就用默认。
        // 未经真机验证：4K 格式下 sceneDepth 是否照常输出、帧率是 30 还是 60，见 README §3.7。
        let formats = ARWorldTrackingConfiguration.supportedVideoFormats
        let standard = formats
            .filter { Int($0.imageResolution.width) == 1920 && Int($0.imageResolution.height) == 1440 }
            .max(by: { $0.framesPerSecond < $1.framesPerSecond })
        let largest = formats.max(by: { a, b in
            let pa = a.imageResolution.width * a.imageResolution.height
            let pb = b.imageResolution.width * b.imageResolution.height
            return pa != pb ? pa < pb : a.framesPerSecond < b.framesPerSecond
        })
        if let fmt = (prefer4K ? largest : standard) ?? standard {
            config.videoFormat = fmt
        }
        nominalFPS = Double(config.videoFormat.framesPerSecond)
        rawRecorder?.nominalFPS = nominalFPS
        let res0 = config.videoFormat.imageResolution
        rawRecorder?.logEvent("video_format", ["width": Int(res0.width), "height": Int(res0.height), "fps": nominalFPS,
                                               "source": "ARWorldTrackingConfiguration"])
        liveStreamer?.start(width: Int(res0.width), height: Int(res0.height), fps: nominalFPS)
        session.delegate = self
        session.delegateQueue = queue
        index = 0
        firstTimestamp = nil
        lastFrameTimestamp = -1
        if let spec = torchStrobe {
            let raw = rawRecorder
            let st = TorchStrober(spec: spec, log: { name, detail in raw?.logEvent(name, detail) })
            st.onStart = { [weak self] in
                guard let self, spec.lock_camera else { return nil }
                let ok = self.setCameraLocked(true)
                self.onCameraLockedByStrobe?(ok)
                return ok
            }
            st.onStatus = { [weak self] text in self?.onTorchStatus?(text) }
            // 按位姿触发：桨的位置取实时角度提示当前的（GuideEngine.box()，加锁读，不等异步定位）
            if let g = guide { st.locate = { g.boxSnapshot().map { ($0.location, $0.radius) } } }
            if spec.isPose {
                st.onCells = { [weak self] pairs in self?.onTorchCells?(pairs, spec.min_pairs_per_cell, spec.cells.ring_sectors) }
                onTorchCells?([Int](repeating: 0, count: spec.cells.cellCount), spec.min_pairs_per_cell, spec.cells.ring_sectors)
            }
            strober = st
            onTorchStatus?(st.waitingText)
        }
        queue.sync { running = true }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        onStatus?("ARKit 世界追踪已启动")
        limitExposureDuration()
    }

    /// 把自动曝光允许的最长曝光时间限制到 1/500 秒，亮度不够的部分由 ISO 补。
    /// 原因：第一次真机采集里曝光时间是 1/100 秒，手持绕拍时估计运动模糊中位约 15 像素，外形边缘因此变虚。
    /// 曝光缩短到五分之一，同样的移动速度下模糊也降到五分之一；代价是噪点增多。
    ///
    /// 2026-10-03 审计：9-21 起每次采集都是“设置成功、读回 0.002 秒，但每一帧仍是 0.01 秒”（9-23 21:01 会话 11056 帧全是 0.01）。
    /// 那次设置的时刻比第一帧早约 0.48 秒：session.run 是异步的，ARKit 之后才配置相机（设 activeFormat），
    /// 而 AVCaptureDevice 在 activeFormat 改变时会把 activeMaxExposureDuration 恢复为默认值，设置因此可能被冲掉（推断，未经真机验证）。
    /// 改法：start() 里照旧设一次；收到第一帧后再设一次，1 秒后再设一次（都不在 ARKit 的回调队列上做）；第 3 秒核对这一帧，
    /// 曝光仍超过上限时记 max_exposure_ignored 事件。每次设置都记下当时的曝光模式与格式允许的曝光范围，供判断原因。
    /// 只在自动曝光模式下设（锁定或自定义曝光时设置这一项会被系统拒绝并抛出异常）；不碰锁定相关的代码。
    private func limitExposureDuration(stage: String = "start") {
        guard let dev = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else {
            rawRecorder?.logEvent("max_exposure_duration_failed", ["stage": stage, "error": "没有可配置的主摄"])
            return
        }
        var detail: [String: Any] = ["stage": stage, "exposure_mode": dev.exposureMode.rawValue,
                                     "format_min_s": CMTimeGetSeconds(dev.activeFormat.minExposureDuration),
                                     "format_max_s": CMTimeGetSeconds(dev.activeFormat.maxExposureDuration),
                                     "before_s": CMTimeGetSeconds(dev.activeMaxExposureDuration),
                                     "exposure_now_s": CMTimeGetSeconds(dev.exposureDuration), "iso_now": Double(dev.iso)]
        guard dev.exposureMode == .continuousAutoExposure || dev.exposureMode == .autoExpose else {
            detail["error"] = "当前不是自动曝光模式，不设上限"
            rawRecorder?.logEvent("max_exposure_duration_failed", detail)
            return
        }
        do {
            try dev.lockForConfiguration()
            let want = CMTime(value: 1, timescale: 500)
            let minD = dev.activeFormat.minExposureDuration, maxD = dev.activeFormat.maxExposureDuration
            var v = CMTimeCompare(want, minD) < 0 ? minD : want
            if CMTimeCompare(v, maxD) > 0 { v = maxD }
            dev.activeMaxExposureDuration = v
            dev.unlockForConfiguration()
            detail["seconds"] = CMTimeGetSeconds(dev.activeMaxExposureDuration)
            rawRecorder?.logEvent("max_exposure_duration", detail)
        } catch {
            detail["error"] = error.localizedDescription
            rawRecorder?.logEvent("max_exposure_duration_failed", detail)
        }
    }

    /// 在回调里每帧调用（很轻）：按时间安排曝光上限的重设与核对，实际的设置放到 prepQueue 上做。
    private func scheduleExposureLimit(_ frame: ARFrame) {
        if firstFrameTime == nil {
            firstFrameTime = frame.timestamp
            // 顺带记下画面缓冲的颜色标注（YCbCr 矩阵、基色、传递函数）：手机不存 JPEG 时，Mac 上用 extract_raw.py 从 raw/ 生成 frames/
            // 要按它换算颜色，结果才与 Core Image 存的 JPEG 一致（2026-10-03）。原来只随实时流的第一帧发给 Mac。
            let colour = PixelBufferColour.read(frame.capturedImage), raw = rawRecorder
            prepQueue.async { raw?.logEvent("pixel_buffer_colour", colour) }
        }
        let since = frame.timestamp - (firstFrameTime ?? frame.timestamp)
        if exposureLimitApplied == 0 || (exposureLimitApplied == 1 && since >= 1.0) {
            exposureLimitApplied += 1
            let stage = exposureLimitApplied == 1 ? "first_frame" : "after_1s"
            prepQueue.async { [weak self] in self?.limitExposureDuration(stage: stage) }
        } else if !exposureLimitChecked, since >= 3.0 {
            exposureLimitChecked = true
            let exp = frame.camera.exposureDuration
            if exp.isFinite, exp > 1.0 / 500 * 1.05 {
                let raw = rawRecorder
                let dev = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera
                let d: [String: Any] = ["frame_exposure_s": exp, "limit_s": 1.0 / 500,
                                        "device_max_s": dev.map { CMTimeGetSeconds($0.activeMaxExposureDuration) } ?? -1,
                                        "exposure_mode": dev?.exposureMode.rawValue ?? -1]
                prepQueue.async { raw?.logEvent("max_exposure_ignored", d) }
            }
        }
    }

    func stop(completion: @escaping () -> Void) {
        // This barrier follows every accepted frame callback. Later callbacks see running=false.
        queue.async { [self] in
            running = false
            strober?.stop()                          // 先关闪光灯（同步等它关完），再放开锁定
            torchSummary = strober?.finalSummary
            _ = setCameraLocked(false)
            session.pause()
            completion()
        }
    }

    /// 锁定或放开后置主摄的曝光与白平衡。锁定后帧间亮度不再变化，开灯帧减关灯帧可以直接相减。
    /// 对焦不锁（2026-10-05 Andy 定）：ARKit 的 isAutoFocusEnabled 为 true 时 focusMode = .locked 实际不生效（10-04 会话锁定后
    /// lens_pos 仍在 0 到 0.8 之间变，DESIGN §13.37），而且手持绕桨时距离一直在变，锁住对焦会虚焦；30 cm 处景深约 ±1.7 cm，
    /// 自动对焦下逐帧内参都有记录，流水线逐帧读取。返回是否成功。
    func setCameraLocked(_ locked: Bool) -> Bool {
        guard let dev = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera else { return false }
        do {
            try dev.lockForConfiguration()
            defer { dev.unlockForConfiguration() }
            if locked {
                if dev.isExposureModeSupported(.locked) { dev.exposureMode = .locked }
                if dev.isWhiteBalanceModeSupported(.locked) { dev.whiteBalanceMode = .locked }
            } else {
                if dev.isExposureModeSupported(.continuousAutoExposure) { dev.exposureMode = .continuousAutoExposure }
                if dev.isWhiteBalanceModeSupported(.continuousAutoWhiteBalance) { dev.whiteBalanceMode = .continuousAutoWhiteBalance }
            }
            return true
        } catch {
            onStatus?("无法设置相机锁定：\(error.localizedDescription)")
            return false
        }
    }

    // MARK: ARSessionDelegate（在 queue 上调用）

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running else { return }
        guard frame.timestamp > lastFrameTimestamp else {
            duplicateFrames += 1
            rawRecorder?.logEvent("duplicate_frame_timestamp", ["frame_t": frame.timestamp, "count": duplicateFrames])
            return
        }
        lastFrameTimestamp = frame.timestamp
        // 计时（2026-10-03）：各阶段的耗时与整个回调的耗时，每秒汇总一次
        let tStart = FrameTiming.now()
        var mark = tStart
        func lap(_ stage: FrameTiming.Stage) { let n = FrameTiming.now(); timing.add(stage, ms: (n - mark) * 1000); mark = n }
        scheduleExposureLimit(frame)
        // 闪光灯交替：每一帧都要走一遍（不管存不存），帧的计数才连续
        var trackingNormal = false
        if case .normal = frame.camera.trackingState { trackingNormal = true }
        let torchFields = strober?.frame(timestamp: frame.timestamp, trackingNormal: trackingNormal, camera: CaptureGuide.camera(frame),
                                         image: frame.capturedImage)
        if strober != nil { lap(.torch) }
        let blur = estimateMotionBlur(frame)
        lap(.blur)
        let live = liveStreamer
        let liveNow = live?.canAccept ?? false
        // 深度与置信度：每帧只从像素缓冲转一次，抽稀写盘、找桨、原始记录、推流共用（压缩也只做一次，在回调之外）
        let packet = Self.depthPacket(frame)
        lap(.depth)
        let emitted = emitThrottled(frame, depth: packet)
        lap(.emit)
        guide?.process(frame, blurPx: blur, saved: rawRecorder != nil || emitted != nil || liveNow) {
            packet.map { p in (p.depth.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }, p.conf.map { [UInt8]($0) }, p.width, p.height) }
        }
        lap(.guide)
        if let live, !liveNow { live.noteDropped() }
        guard rawRecorder != nil || liveNow else { _ = endTiming(frame, start: tStart); return }
        // 原始记录与实时发送：每一帧视频与每一份深度，不抽稀。
        var info = Self.rawInfo(frame)
        info["t"] = frame.timestamp
        if let torchFields { for (k, v) in torchFields { info[k] = v } }
        if let dev = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera {
            info["lens_pos"] = Double(dev.lensPosition)
            info["iso"] = Double(dev.iso)
        }
        // 这一份 JSON 由原始记录与推流共用，只序列化一次；与深度压缩一起提前放到回调之外的队列上做
        let common = SharedJSONObject(info)
        prepQueue.async { _ = common.baseData; _ = packet?.packed }
        lap(.frameInfo)
        // 画面只编一遍（2026-10-03）：交给共用的编码会话，压好的样本在编码器的输出队列上按顺序分给本地 video.mov 与推流。
        // 本地这一帧的 video_frames.jsonl 与深度等编码结果（帧号）和回调结束（cb_ms）两部分都到齐后按顺序写盘（RawRecorder.FrameTicket）。
        let pb = frame.capturedImage
        let raw = rawRecorder
        let ticket = raw?.beginFrame(common: common, depth: packet, timestamp: frame.timestamp)
        let liveShared = live?.sharesEncoder ?? false
        let liveWanted = liveNow && liveShared
        let liveExtras = liveWanted ? (live?.takeExtras(pb) ?? [:]) : [:]
        if let enc = sharedEncoder(for: pb) {
            if firstEncodeT == nil { firstEncodeT = frame.timestamp }
            let pts = frame.timestamp - (firstEncodeT ?? frame.timestamp)
            let accepted = enc.submit(pb, pts: pts) { [weak live] encoded in
                ticket?.videoDone(index: raw?.appendEncoded(encoded), pts: pts)
                if liveShared { live?.deliver(encoded, wanted: liveWanted, depth: packet, common: common, extra: liveExtras) }
            }
            if !accepted {
                // 交给编码器之前丢的帧不在码流里，不影响后面的帧
                ticket?.videoDone(index: nil, pts: pts)
                if liveWanted { live?.noteDropped() }
            }
        } else if let raw, let ticket {
            // 共用的编码会话建不起来时：本地退回 AVAssetWriter 自己编码；压缩推流没有画面可发
            let (vi, pts) = raw.appendVideoFrame(pb, timestamp: frame.timestamp)
            ticket.videoDone(index: vi, pts: pts)
            if liveWanted { live?.noteDropped() }
        }
        lap(.appendVideo)
        if liveNow, let live, !liveShared {
            live.send(pixelBuffer: pb, depth: packet, common: common)        // 未压缩画面的旧发法
            lap(.liveSend)
        }
        let cbMs = endTiming(frame, start: tStart)
        ticket?.callbackDone(["frames_index": emitted.map { $0 as Any } ?? NSNull(), "cb_ms": (cbMs * 1000).rounded() / 1000])
    }

    /// 第一帧时建立本地原始记录与压缩推流共用的编码会话（只建一次），交给两边。都不需要时为 nil。
    private func sharedEncoder(for pb: CVPixelBuffer) -> SharedVideoEncoder? {
        if sharedVideoTried { return sharedVideo }
        sharedVideoTried = true
        guard rawRecorder != nil || liveStreamer?.sharesEncoder == true else { return nil }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb)
        guard let enc = SharedVideoEncoder(width: w, height: h, fps: nominalFPS) else {
            rawRecorder?.logEvent("video_encoder_failed", ["width": w, "height": h, "fps": nominalFPS])
            return nil
        }
        sharedVideo = enc
        rawRecorder?.useSharedEncoder(enc)
        liveStreamer?.sharedEncoder = enc
        rawRecorder?.logEvent("video_encoder", ["mode": "shared_single_encode", "width": w, "height": h, "fps": nominalFPS,
                                                "bitrate_bps": enc.bitrate, "max_keyframe_interval_s": 1.0, "frame_reordering": false,
                                                "max_in_flight": enc.maxInFlight, "live_shares": liveStreamer?.sharesEncoder ?? false])
        return enc
    }

    /// 回调结束：记下总时长与积压，满一秒时写一条 frame_timing 事件并把简要交给推流。返回回调总时长（毫秒）。
    private func endTiming(_ frame: ARFrame, start: Double) -> Double {
        let now = FrameTiming.now()
        let cbMs = (now - start) * 1000
        if let summary = timing.endFrame(callbackMs: cbMs, backlogMs: (start - frame.timestamp) * 1000, now: now) {
            let raw = rawRecorder
            prepQueue.async { raw?.logEvent("frame_timing", summary) }
            liveStreamer?.updateTiming(summary)
        }
        return cbMs
    }

    /// 这一帧的深度与置信度（转成字节，无效值写 0）。没有 sceneDepth 时为 nil。
    static func depthPacket(_ frame: ARFrame) -> DepthPacket? {
        guard let sd = frame.sceneDepth, let (d, dw, dh) = PixelConversion.depthBytes(from: sd.depthMap) else { return nil }
        var conf: Data?
        if let cm = sd.confidenceMap, let (c, cw, ch) = PixelConversion.confidenceBytes(from: cm), cw == dw, ch == dh { conf = c }
        return DepthPacket(depth: d, conf: conf, width: dw, height: dh)
    }

    /// 运动模糊估计（像素）。桌面模式找到桨之后按桨在画面里的实际移动算（PropScanCore 的 GuideLogic.motionBlur），
    /// 其余情况按"曝光时间 ×（平移速度 / 物距 + 角速度）× 焦距"的上限估计，物距取 0.25 m。
    /// 每帧都算，给界面的提示约每 0.2 秒回调一次。
    private func estimateMotionBlur(_ frame: ARFrame) -> Double? {
        defer { lastPose = frame.camera.transform; lastPoseTime = frame.timestamp }
        guard let prev = lastPose, case .normal = frame.camera.trackingState else { return nil }
        let dt = frame.timestamp - lastPoseTime
        guard dt > 0.001, dt < 0.2 else { return nil }
        var blur: Double?
        if let guide {
            blur = guide.motionBlur(previous: prev, current: frame, dt: dt)
        } else {
            let cur = CaptureGuide.camera(frame)
            var before = cur
            before.transform = prev
            blur = GuideLogic.motionBlur(previous: before, current: cur, dt: dt, exposure: frame.camera.exposureDuration,
                                         location: nil, radius: nil)
        }
        guard let blur, blur.isFinite else { return nil }
        if frame.timestamp - lastBlurReport > 0.2 {
            lastBlurReport = frame.timestamp
            onMotionBlur?(blur)
        }
        return blur
    }

    /// ARFrame 里与这一帧视频有关的全部数值，写进 raw/video_frames.jsonl。非有限值不写。
    static func rawInfo(_ frame: ARFrame) -> [String: Any] {
        let res = frame.camera.imageResolution
        var info: [String: Any] = [
            "w": Int(res.width), "h": Int(res.height),
            "K": MatrixConversion.intrinsicsArray(frame.camera.intrinsics),
            "pose": MatrixConversion.poseArray(frame.camera.transform),
            "tracking": describe(frame.camera.trackingState),
        ]
        let exp = frame.camera.exposureDuration
        if exp.isFinite { info["exposure_s"] = exp }
        let off = Double(frame.camera.exposureOffset)
        if off.isFinite { info["exposure_offset"] = off }
        if let le = frame.lightEstimate, le.ambientIntensity.isFinite {
            info["ambient_lm"] = Double(le.ambientIntensity)
            info["ambient_k"] = Double(le.ambientColorTemperature)
        }
        let exif = RawRecorder.jsonSafe(frame.exifData)
        if !exif.isEmpty, JSONSerialization.isValidJSONObject(exif) { info["exif"] = exif }
        return info
    }

    /// 抽稀后的一帧（JPEG + 深度 + 置信度），给写盘、实时流与预览。返回写出的帧号；这一帧不写则为 nil。
    /// 深度用回调里已经转好的那一份。设置“后置路在手机上另存 JPEG 帧”关掉时（默认）不做 JPEG、不写 frames/，
    /// 只按同样的间隔把深度交给界面算深度中位数，返回 nil。
    private func emitThrottled(_ frame: ARFrame, depth: DepthPacket?) -> Int? {
        guard let depth else { return nil }
        guard throttle.shouldEmit(at: frame.timestamp) else { return nil }
        guard saveJPEG else {
            onDepthPreview?(depth.depth, depth.width, depth.height)
            return nil
        }
        if firstTimestamp == nil { firstTimestamp = frame.timestamp }
        let confBytes = saveConfidence ? depth.conf : nil
        guard let jpg = conversion.jpeg(from: frame.capturedImage, quality: jpegQuality) else { return nil }

        let res = frame.camera.imageResolution
        let header = FrameHeader(
            index: index,
            t_sec: frame.timestamp - (firstTimestamp ?? frame.timestamp),
            intrinsics: MatrixConversion.intrinsicsArray(frame.camera.intrinsics),
            rgb_size: [Int(res.width), Int(res.height)],
            depth_size: [depth.width, depth.height],
            pose_arkit: MatrixConversion.poseArray(frame.camera.transform),
            has_conf: confBytes != nil
        )
        index += 1
        onFrame?(CapturedFrame(header: header, jpg: jpg, depth: depth.depth, conf: confBytes))
        return header.index
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        onStatus?(Self.describe(camera.trackingState))
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        onStatus?("ARKit 出错：\(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        onStatus?("ARKit 会话被中断（来电或切到后台）")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        onStatus?("ARKit 会话恢复")
    }

    static func describe(_ state: ARCamera.TrackingState) -> String {
        switch state {
        case .normal: return "追踪正常"
        case .notAvailable: return "追踪不可用"
        case .limited(let reason):
            switch reason {
            case .initializing: return "追踪初始化中，请缓慢移动手机"
            case .excessiveMotion: return "移动过快"
            case .insufficientFeatures: return "画面特征不足"
            case .relocalizing: return "重新定位中"
            @unknown default: return "追踪受限"
            }
        }
    }
}

/// 闪光灯试验（2026-09-28 加固定周期交替；2026-10-03 Andy 定默认改为按位姿触发，固定周期留作诊断）。
///
/// 两种方式都在追踪正常持续 spec.warmup_s 秒后“开始”：开始时按设置锁定曝光与白平衡（对焦保持自动），这之前不开灯，所以第一次开灯也在锁定状态下。
/// 开始后：
///   按位姿触发（spec.mode = pose）：每帧调 PropScanCore 的 TorchTrigger.step（明暗格子、拿得稳、冷却、亮度检查等全部判断都在那里），
///     按它返回的命令开、关；桨的位置取实时角度提示（GuideEngine）当前的位置，没有实时角度提示（不是桌面模式）时一直不触发。
///     亮度检查（2026-10-05）：step 只在可能触发的前一帧、触发帧和开灯窗口到判定帧（每次开灯约 10 帧）要桨框里的平均灰度，这里直接在这一帧画面的
///     亮度平面上取（每 4×4 个像素取一个点，桨框约占画面三分之一时约 10 万个点，远小于每帧的时间预算），不等引擎的 1/4 灰度图：
///     那份只在重新锚定时每 0.25 秒取一次，而且在引擎的队列上异步用，开灯窗口里的逐帧亮度拿不到。
///   固定周期（spec.mode = periodic）：第 k 帧（从 0 起）计划状态为 spec.targetOn(k)（先是起始标记段，之后按周期交替）；
///     处理第 k 帧时按第 k + lead_frames 帧的计划下达命令（与上一次命令不同才下达）。
/// 真正开关闪光灯在自己的串行队列上做（AVCaptureDevice 的 lockForConfiguration 与 setTorchModeOn），不占 ARKit 的回调队列。
///
/// 记录：
///   每帧（raw/video_frames.jsonl，随实时流发到 Mac）：torch_k 开始后的帧号（开始前为 null）、torch_target 这一帧的计划状态、
///     torch_cmd 处理这一帧时最近一次已下达的命令（开始前闪光灯是关的，记 false）、torch_cmd_seq 那次命令的序号（0 = 还没下达过）、
///     torch_cmd_t 那次命令下达的时刻（与 ARFrame.timestamp 同为开机以来的秒数）。
///     按位姿触发另有：torch_burst_id 这一帧属于第几次开灯（从触发到判定那一帧；不在开灯里为 null）、torch_cell_id 相机所在的明暗格
///     （不在格子里为 null）、torch_reason 这一帧触发或不触发的原因（TorchTrigger.Reason）、torch_cells_done 已有几格、torch_bursts 已触发几次。
///   每次命令（raw/events.jsonl 的 torch_cmd）：seq、on、level、frame_k、frame_t、t_request（在相机回调里决定下达的时刻）、
///     t_start 与 t_done（闪光灯队列上开始与结束调用的时刻）、ok、error、调用后的 torch_level、torch_active、max_level；按位姿触发另有 burst_id。
///   torch_strobe_start、torch_strobe_stop 两个事件；按位姿触发另有每次开灯的 torch_burst（触发）与 torch_burst_end（手机端估计有没有记到一对）。
/// 未经真机验证：ARKit 运行中能否这样控制闪光灯、从下达到画面变亮隔几帧、卷帘快门下会不会出现半亮的帧，见 README §3.7。
final class TorchStrober {
    let spec: TorchStrobeSpec
    /// 开始时调用：锁定曝光与白平衡，返回是否成功；不锁时返回 nil。在 ARKit 回调队列上调用。
    var onStart: (() -> Bool?)?
    var onStatus: ((String) -> Void)?
    /// 明暗格各格已记到的开关帧对数变了时调用（2026-10-10，在 ARKit 回调队列上）
    var onCells: (([Int]) -> Void)?
    private var lastPairs: [Int]?
    /// 按位姿触发用：实时角度提示当前的桨的位置与画框线用的半径（GuideEngine.box()）。
    var locate: (() -> (PropLocation, Float)?)?
    private let log: (String, [String: Any]) -> Void
    private let queue = DispatchQueue(label: "propscan.torch", qos: .userInitiated)
    private let device: AVCaptureDevice?
    private let deviceSource: String
    // 以下只在 ARKit 回调队列上读写
    private var started = false
    private var stopped = false
    private var normalSince: Double?
    private var k = -1
    private var cmdOn = false
    private var cmdSeq = 0
    private var cmdT: Double?
    private var lastStatus = 0.0
    private var trigger: TorchTrigger?
    /// stop 时记下的 trigger.summary()
    private(set) var finalSummary: [String: Any]?
    // 闪光灯队列上写、别处读
    private let lock = NSLock()
    private var okCount = 0
    private var failCount = 0
    private var lastError: String?

    init(spec: TorchStrobeSpec, log: @escaping (String, [String: Any]) -> Void) {
        self.spec = spec
        self.log = log
        if spec.isPose { trigger = TorchTrigger(spec: spec) }
        if let d = ARWorldTrackingConfiguration.configurableCaptureDeviceForPrimaryCamera, d.hasTorch {
            device = d; deviceSource = "arkit_primary_camera"
        } else if let d = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back), d.hasTorch {
            device = d; deviceSource = "default_back_wide"
        } else {
            device = nil; deviceSource = "none"
        }
    }

    /// 等待开始时的状态文字。
    var waitingText: String {
        spec.isPose ? "闪光灯按位置触发：等追踪正常后锁定曝光" : "闪光灯固定周期交替：等追踪正常后开始"
    }

    /// 每个 ARFrame 调一次（ARKit 回调队列）。返回要并进这一帧信息的字段。
    func frame(timestamp: Double, trackingNormal: Bool, camera: GuideCamera, image: CVPixelBuffer) -> [String: Any] {
        if !started {
            if stopped { return ["torch_k": NSNull()] }
            if trackingNormal {
                if normalSince == nil { normalSince = timestamp }
            } else {
                normalSince = nil
            }
            guard let since = normalSince, timestamp - since >= spec.warmup_s else {
                var f: [String: Any] = ["torch_k": NSNull(), "torch_cmd": false, "torch_cmd_seq": 0]
                if spec.isPose { f["torch_reason"] = TorchTrigger.Reason.waiting.rawValue }
                return f
            }
            started = true
            let locked = onStart?()
            var detail: [String: Any] = ["frame_t": timestamp, "mode": spec.mode, "level": spec.level,
                                         "lead_frames": spec.lead_frames, "warmup_s": spec.warmup_s,
                                         "device_source": deviceSource, "max_level": Double(AVCaptureDevice.maxAvailableTorchLevel)]
            if spec.isPose {
                detail["burst_frames"] = spec.burst_frames
                detail["assumed_delay_frames"] = spec.assumed_delay_frames
                detail["cells"] = spec.cells.cellCount
                detail["ring_sectors"] = spec.cells.ring_sectors
                detail["min_flash_ratio"] = spec.min_flash_ratio
            } else {
                detail["period_frames"] = spec.period_frames
                detail["marker_frames"] = spec.marker_frames
            }
            detail["camera_locked"] = locked.map { $0 as Any } ?? NSNull()
            if let d = device {
                detail["has_torch"] = d.hasTorch
                detail["torch_available"] = d.isTorchAvailable
                detail["torch_on_supported"] = d.isTorchModeSupported(.on)
                detail["exposure_mode"] = d.exposureMode.rawValue
                detail["focus_mode"] = d.focusMode.rawValue
                detail["exposure_s"] = CMTimeGetSeconds(d.exposureDuration)
                detail["iso"] = Double(d.iso)
            }
            log("torch_strobe_start", detail)
            if device == nil { onStatus?("闪光灯：找不到带闪光灯的相机，没有开始") }
        }
        k += 1
        var fields: [String: Any] = ["torch_k": k, "torch_cmd": cmdOn, "torch_cmd_seq": cmdSeq]
        fields["torch_cmd_t"] = cmdT.map { $0 as Any } ?? NSNull()
        var want: Bool?
        var burstID: Int?
        if var trig = trigger {
            let loc = locate?()
            let s = trig.step(t: timestamp, tracking: trackingNormal, camera: camera, location: loc?.0, radius: loc?.1,
                              luma: { rect in Self.meanLuma(image, rect: rect) })
            trigger = trig
            if trig.pairs != lastPairs { lastPairs = trig.pairs; onCells?(trig.pairs) }
            fields["torch_target"] = s.target
            fields["torch_burst_id"] = s.burstID.map { $0 as Any } ?? NSNull()
            fields["torch_cell_id"] = s.cellID.map { $0 as Any } ?? NSNull()
            fields["torch_reason"] = s.reason.rawValue
            fields["torch_cells_done"] = trig.cellsDone
            fields["torch_bursts"] = trig.bursts
            for e in s.events { log(e.name, e.detail) }
            want = s.command
            burstID = s.burstID
        } else {
            fields["torch_target"] = spec.targetOn(frame: k)
            want = spec.targetOn(frame: k + spec.lead_frames)
        }
        if let want, want != cmdOn, device != nil {
            cmdSeq += 1
            cmdOn = want
            let now = ProcessInfo.processInfo.systemUptime
            cmdT = now
            issue(seq: cmdSeq, on: want, frameK: k, frameT: timestamp, tRequest: now, burstID: burstID)
        }
        if timestamp - lastStatus > 1.0 {
            lastStatus = timestamp
            lock.lock(); let ok = okCount, bad = failCount, err = lastError; lock.unlock()
            let fail = bad > 0 ? "，失败 \(bad) 次（\(err ?? "")）" : ""
            if let trig = trigger {
                onStatus?("闪光灯：" + trig.statusText + "；命令成功 \(ok) 次" + fail)
            } else {
                onStatus?("闪光灯固定周期：第 \(k) 帧，命令成功 \(ok) 次" + fail)
            }
        }
        return fields
    }

    /// 这一帧画面亮度平面在桨框里的平均灰度（TorchTrigger.meanLuma，每 4×4 个像素取一个点）。ARKit 的画面是 420f（全范围）；
    /// 遇到视频范围（420v）时换算到 0–255。读不到亮度平面时为 nil（这一对按没通过亮度检查算）。
    static func meanLuma(_ pb: CVPixelBuffer, rect: TorchTrigger.PropRect) -> Double? {
        guard CVPixelBufferGetPlaneCount(pb) >= 1 else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let video = CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange
        return TorchTrigger.meanLuma(y: yBase.assumingMemoryBound(to: UInt8.self), yStride: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                                     width: CVPixelBufferGetWidthOfPlane(pb, 0), height: CVPixelBufferGetHeightOfPlane(pb, 0),
                                     rect: rect, step: 4, videoRange: video)
    }

    private func issue(seq: Int, on: Bool, frameK: Int, frameT: Double, tRequest: Double, burstID: Int?) {
        guard let dev = device else { return }
        let level = spec.level
        queue.async { [self] in
            let t0 = ProcessInfo.processInfo.systemUptime
            var err: String?
            let maxLevel = AVCaptureDevice.maxAvailableTorchLevel
            do {
                try dev.lockForConfiguration()
                defer { dev.unlockForConfiguration() }
                if on {
                    let lv = min(Float(level), maxLevel)
                    if lv <= 0 { err = "系统当前不允许开闪光灯（maxAvailableTorchLevel = 0，可能是过热）" }
                    else { try dev.setTorchModeOn(level: lv) }
                } else if dev.isTorchModeSupported(.off) {
                    dev.torchMode = .off
                }
            } catch {
                err = error.localizedDescription
            }
            let t1 = ProcessInfo.processInfo.systemUptime
            lock.lock()
            if err == nil { okCount += 1 } else { failCount += 1; lastError = err }
            lock.unlock()
            var d: [String: Any] = ["seq": seq, "on": on, "level": level, "frame_k": frameK, "frame_t": frameT,
                                    "t_request": tRequest, "t_start": t0, "t_done": t1, "ok": err == nil,
                                    "torch_level": Double(dev.torchLevel), "torch_active": dev.isTorchActive,
                                    "max_level": Double(maxLevel)]
            if let burstID { d["burst_id"] = burstID }
            if let err { d["error"] = err }
            log("torch_cmd", d)
        }
    }

    /// 结束采集时调用（ARKit 回调队列）：关掉闪光灯并等它关完。
    func stop() {
        guard !stopped else { return }
        stopped = true
        let wasStarted = started
        started = false
        let trig = trigger
        queue.sync {
            if let dev = device, dev.torchMode != .off, (try? dev.lockForConfiguration()) != nil {
                if dev.isTorchModeSupported(.off) { dev.torchMode = .off }
                dev.unlockForConfiguration()
            }
            lock.lock(); let ok = okCount, bad = failCount; lock.unlock()
            var d: [String: Any] = ["started": wasStarted, "mode": spec.mode, "frames": k + 1, "commands": cmdSeq, "ok": ok,
                                    "failed": bad, "t_done": ProcessInfo.processInfo.systemUptime]
            if let trig { let sm = trig.summary(); d["trigger"] = sm; finalSummary = sm }
            log("torch_strobe_stop", d)
        }
    }
}
