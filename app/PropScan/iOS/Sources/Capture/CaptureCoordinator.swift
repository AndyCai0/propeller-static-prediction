import Foundation
import PropScanCore
import Combine
import ARKit
import UIKit

/// 一次采集会话的调度：来源 → 写盘（不丢帧）+ 发送（可丢帧）+ 预览 + 界面统计。
final class CaptureCoordinator: ObservableObject, Identifiable {
    let id = UUID()
    /// I7 建议路径：三圈。下圈必须做，缺了桨叶下表面拍不到，Mac 端自测显示后缘会多出约 0.45 mm 假边、桨叶角偏大 1 到 2 度。
    enum Lap: Int, CaseIterable {
        case upper, level, lower
        var next: Lap { Lap(rawValue: (rawValue + 1) % Lap.allCases.count)! }
        /// 支架模式三圈是俯视、齐平、仰视；桌面模式三圈都在桌面之上，由高到低。
        func text(tabletop: Bool) -> String {
            switch (self, tabletop) {
            case (.upper, false): return "第 1 圈 上圈（俯视约 +30°）"
            case (.level, false): return "第 2 圈 平圈（与桨面齐平）"
            case (.lower, false): return "第 3 圈 下圈（仰视约 −25°，仍高于底板）"
            case (.upper, true): return "第 1 圈 高圈（从上往下，约 70°）"
            case (.level, true): return "第 2 圈 中圈（约 45°）"
            case (.lower, true): return "第 3 圈 低圈（约 25°，贴近桌面看叶片侧面）"
            }
        }
        var nextButtonTitle: String {
            switch self {
            case .upper: return "第 1 圈完成"
            case .level: return "第 2 圈完成"
            case .lower: return "第 3 圈完成，回到第 1 圈"
            }
        }
    }

    // 界面状态（主线程更新）
    @Published var frameCount = 0
    @Published var elapsed: Double = 0
    @Published var medianDepth: Double?
    @Published var validRatio: Double = 0
    @Published var bytesWritten: Int64 = 0
    @Published var droppedFrames = 0
    @Published var streamState: StreamClient.State = .idle
    @Published var sourceStatus = ""
    @Published var errorMessage: String?
    @Published var depthImage: UIImage?
    @Published var lap: Lap = .upper
    @Published var isRunning = false
    @Published var depthSizeText = ""
    @Published var cameraLocked = false
    @Published var rawText = ""
    @Published var motionWarning = ""
    /// 当前的模糊估计，一直显示（2026-09-24）。
    @Published var motionBlurText = ""
    /// 桌面模式后置路的实时角度提示；其他情况为 nil。
    @Published var guideState: CaptureGuide.State?
    /// 实时把全部数据发到 Mac 的状态文字，以及是否已经连上（连上后采集画面收起两张卡片）。
    @Published var liveText = ""
    @Published var liveConnected = false
    /// 闪光灯交替的状态文字（没开时为空）。
    @Published var torchText = ""
    @Published private(set) var isFinishing = false
    @Published private(set) var finishComplete = false
    @Published private(set) var finishRows: [CaptureFinishPipeline.Row] = []
    private var finishPipeline: CaptureFinishPipeline?
    private var finishCallbacks: [() -> Void] = []
    private var startRequested = false
    private var rawCreationError: String?

    let meta: SessionMeta
    let route: CaptureRoute
    let settings: AppSettings.Snapshot
    @Published private(set) var source: FrameSource?
    private var recorder: SessionRecorder?
    private var raw: RawRecorder?
    private(set) var guide: CaptureGuide?
    private var live: LiveStreamer?
    private var stream: StreamClient?
    private var startDate: Date?
    private var uiTimer: Timer?
    private var previewCounter = 0
    private let statsQueue = DispatchQueue(label: "propscan.stats", qos: .utility)
    private var pendingMedian: Double?
    private var pendingRatio: Double = 0
    private var pendingCount = 0
    private var aspectWarned = false

    /// 后置路或 ARKit 前置路的 ARSession，给预览视图用；AVFoundation 路径为 nil。
    var arSession: ARSession? {
        (source as? RearARSource)?.session ?? (source as? FrontARSource)?.session
    }

    init(meta: SessionMeta, route: CaptureRoute, settings: AppSettings.Snapshot) {
        self.meta = meta
        self.route = route
        self.settings = settings
    }

    var folderURL: URL? { recorder?.folderURL }

    // MARK: 启停

    func start() {
        guard !startRequested, !isFinishing else { return }
        startRequested = true
        Task { @MainActor [weak self] in
            guard let self else { return }
            let granted = await Self.requestCamera()
            guard !isFinishing else { return }
            guard granted else {
                errorMessage = CaptureError.cameraDenied.errorDescription
                return
            }
            do {
                let rec = try SessionRecorder(meta: meta)
                recorder = rec
            } catch {
                errorMessage = "无法创建会话文件夹：\(error.localizedDescription)"
                return
            }
            let src: FrameSource
            switch route {
            case .rear:
                src = RearARSource(settings: settings)
            case .front:
                switch settings.frontMode {
                case .arkit: src = FrontARSource(settings: settings)
                case .avfoundation: src = FrontAVSource(settings: settings)
                }
            }
            if settings.rawRecording, let folder = recorder?.folderURL {
                do {
                    let r = try RawRecorder(sessionFolder: folder, nominalFPS: 60)
                    raw = r
                    src.rawRecorder = r
                    var start: [String: Any] = ["route": route.rawValue, "prop_model": meta.prop_model,
                                                "surface_prep": meta.surface_prep,
                                                "target_fps": settings.targetFPS, "jpeg_quality": settings.jpegQuality,
                                                "rear_phone_jpeg": settings.rearJPEG,
                                                "prefer_4k": settings.prefer4K, "front_mode": settings.frontMode.rawValue]
                    // 与 meta.json 的 torch_strobe 相同（2026-10-03 起含 mode 与按位姿触发的参数；原来漏了 marker_frames）
                    if let ts = meta.torch_strobe { start["torch_strobe"] = ts.eventDetail }
                    r.logEvent("session_start", start)
                    r.startIMU()
                } catch {
                    rawCreationError = "无法建立原始记录：\(error.localizedDescription)"
                    errorMessage = rawCreationError
                }
            }
            src.onStatus = { [weak self] s in
                self?.raw?.logEvent("source_status", ["text": s])
                DispatchQueue.main.async { self?.sourceStatus = s }
            }
            src.onFrame = { [weak self] f in self?.handle(f) }
            // 后置路不存手机端 JPEG 时（默认），深度中位数与有效比例改由来源按目标帧率交出的深度算（2026-10-03）
            (src as? RearARSource)?.onDepthPreview = { [weak self] depth, w, h in self?.depthPreview(depth, w, h) }
            (src as? RearARSource)?.onMotionBlur = { [weak self] px in
                DispatchQueue.main.async {
                    self?.motionBlurText = GuideLogic.blurText(px)
                    self?.motionWarning = GuideLogic.blurWarning(px)
                }
            }
            if let rear = src as? RearARSource, let ts = meta.torch_strobe {
                // 闪光灯试验：追踪正常 2 秒后自动锁定曝光与白平衡（按位姿触发时在第一次开灯之前），界面上的锁定按钮跟着变、不能放开
                rear.torchStrobe = ts
                torchText = ts.summary
                rear.onTorchStatus = { [weak self] t in DispatchQueue.main.async { self?.torchText = t } }
                rear.onCameraLockedByStrobe = { [weak self] ok in
                    self?.raw?.logEvent("camera_lock", ["locked": ok, "by": "torch_strobe"])
                    DispatchQueue.main.async { if ok { self?.cameraLocked = true } }
                }
            }
            if let rear = src as? RearARSource, isTabletop {
                // 会话勾了“桌面上有 iPad 显示的标记板”时是板模式：按板找桨（2026-09-23 真机试采里颜色判据在板上全程没有定住）。
                let g = CaptureGuide(meta: meta)
                g.onState = { [weak self] st in
                    self?.live?.updateGuide(st)                  // Mac 上显示的就是这一份
                    DispatchQueue.main.async { self?.guideState = st }
                }
                let boardMode = g.boardMode
                g.onLocated = { [weak self] loc in
                    self?.raw?.logEvent("prop_located", ["centre_world_m": [Double(loc.centre.x), Double(loc.centre.y), Double(loc.centre.z)],
                                                         "axis_world": [Double(loc.axis.x), Double(loc.axis.y), Double(loc.axis.z)],
                                                         "radius_est_m": Double(loc.radius), "mode": boardMode ? "board" : "colour"])
                }
                // 测厚度的格子里一段够数时记一条（格子、仰角段、这一格的段数与位置数）
                g.onThicknessPass = { [weak self] e in self?.raw?.logEvent("thickness_pass", e) }
                // 明暗格记到情况送给实时角度提示（2026-10-10，Andy 定：位置够但闪光灯没记到的格不算完成）
                rear.onTorchCells = { pairs, minPairs, ringSectors in g.setTorchCells(pairs: pairs, minPairs: minPairs, ringSectors: ringSectors) }
                // 板模式重新锚定：板相对参照平移变了 5 mm 以上时记一条（ARKit 世界系相对实物漂了多少，2026-10-04）
                g.onReanchor = { [weak self] t, v in
                    self?.raw?.logEvent("board_reanchor", ["t_frame": t, "shift_m": [Double(v.x), Double(v.y), Double(v.z)]])
                }
                rear.guide = g
                guide = g
                guideState = g.initialState
            }
            source = src

            // 后置路：先试把全部数据实时发到 Mac；6 秒内连不上，再退回原来每秒 10 帧 JPEG 的实时流。
            if let rear = src as? RearARSource, settings.liveRawStreaming {
                let l = LiveStreamer(meta: meta, compressed: settings.liveCompressed)
                l.onText = { [weak self] t in DispatchQueue.main.async { self?.liveText = t } }
                l.onConnected = { [weak self] c in
                    self?.raw?.logEvent("live_stream", ["connected": c])
                    DispatchQueue.main.async { self?.liveConnected = c }
                }
                l.onUnavailable = { [weak self] in DispatchQueue.main.async { self?.startJPEGStream() } }
                rear.liveStreamer = l
                live = l
            } else {
                startJPEGStream()
            }

            do {
                try src.start()
                startDate = Date()
                isRunning = true
                errorMessage = rawCreationError
                uiTimer = Timer.scheduledTimer(withTimeInterval: 0.25, repeats: true) { [weak self] _ in
                    self?.tick()
                }
            } catch {
                errorMessage = error.localizedDescription
                isRunning = false
            }
        }
    }

    /// Called on main. The UI changes synchronously; every subsequent tick is a real completion.
    func stop(completion: @escaping () -> Void = {}) {
        if finishComplete { completion(); return }
        finishCallbacks.append(completion)
        guard !isFinishing else { return }
        isFinishing = true
        if isRunning, let startDate { elapsed = Date().timeIntervalSince(startDate) }
        isRunning = false
        uiTimer?.invalidate(); uiTimer = nil
        let steps: [CaptureFinishPipeline.Step] = [
            .init("source", "停止采集并接收最后一帧") { [self] done in
                guard let source else { done(.skipped("相机尚未启动")); return }
                source.stop { [self] in
                    let drained = { done(CaptureFinishPipeline.Outcome.completed("相机已停止，最后的画面与定位已处理")) }
                    if let guide { guide.drain(completion: drained) } else { drained() }
                }
            },
            .init("frames", "保存普通帧与深度") { [self] done in
                guard let recorder else { done(.failed("未建立会话文件夹")); return }
                recorder.finish { error in
                    done(error.map { .failed($0) } ?? .completed("排队的帧文件已写入手机"))
                }
            },
            .init("raw", "完成原始视频、深度与运动记录") { [self] done in
                guard settings.rawRecording else { done(.skipped("本次未启用原始记录")); return }
                guard let raw else { done(.failed(rawCreationError ?? "原始记录未建立")); return }
                // 最终覆盖（四环与测厚度的格子）也记进 events.jsonl；此时引擎已处理完最后一帧（上一步 drain 过）
                if let guide { raw.logEvent("coverage", guide.summary()) }
                raw.finish { error in
                    done(error.map { .failed($0) } ?? .completed("视频已封装，原始文件已关闭"))
                }
            },
            .init("coverage", "保存最终视角覆盖") { [self] done in
                done(writeCoverage())
            },
            .init("live", "补发实时数据并等待 Mac 确认") { [self] done in
                guard let live else { done(.skipped("本次未启用原始实时传输")); return }
                let files: [(path: String, url: URL)] = recorder.map { rec in
                    ["raw/imu.csv", "raw/events.jsonl", "coverage.json"].compactMap { path in
                        let url = rec.folderURL.appendingPathComponent(path)
                        return FileManager.default.fileExists(atPath: url.path) ? (path: path, url: url) : nil
                    }
                } ?? []
                live.finish(files: files, completion: done)
            },
            .init("jpeg", "完成普通实时流发送") { [self] done in
                guard let stream else { done(.skipped("本次未启用普通实时流")); return }
                stream.finish(meta: meta, completion: done)
            },
            .init("manifest", "记录本次收尾结果") { [self] done in
                writeFinishManifest(done)
            },
        ]
        finishRows = steps.map { .init(id: $0.id, title: $0.title) }
        finishPipeline = CaptureFinishPipeline(steps: steps) { [weak self] rows, complete in
            guard let self else { return }
            self.finishRows = rows
            self.finishComplete = complete
            if complete {
                self.tick()
                self.liveConnected = false
                let callbacks = self.finishCallbacks; self.finishCallbacks.removeAll()
                // Release closures that own the coordinator after the pipeline has completed.
                self.finishPipeline = nil
                callbacks.forEach { $0() }
            }
        }
        finishPipeline?.start()
    }

    private func writeCoverage() -> CaptureFinishPipeline.Outcome {
        guard let guide else { return .skipped("本次没有视角覆盖记录") }
        guard let folder = recorder?.folderURL else { return .failed("未建立会话文件夹") }
        do {
            var cov = guide.summary()
            // 闪光灯按位姿触发的汇总（2026-10-05）：各格对数、触发次数、每次开灯的亮度上升比例与是否通过
            if let t = (source as? RearARSource)?.torchSummary { cov["torch"] = t }
            let data = try JSONSerialization.data(withJSONObject: cov, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: folder.appendingPathComponent("coverage.json"), options: .atomic)
            return .completed("最终覆盖已写入手机")
        } catch { return .failed("覆盖文件写入失败：\(error.localizedDescription)") }
    }

    private func writeFinishManifest(_ done: @escaping (CaptureFinishPipeline.Outcome) -> Void) {
        guard let folder = recorder?.folderURL else { done(.failed("没有本地会话目录可保存收尾结果")); return }
        let rows = finishRows
        DispatchQueue.global(qos: .utility).async {
            let statuses: [[String: Any]] = rows.map { row in
                var status = "pending", detail = ""
                switch row.state {
                case .pending: break
                case .running: status = "running"
                case .finished(.completed(let text)): status = "completed"; detail = text
                case .finished(.skipped(let text)): status = "skipped"; detail = text
                case .finished(.failed(let text)): status = "failed"; detail = text
                }
                if row.id == "manifest" { status = "completed"; detail = "本清单已写入手机" }
                return ["id": row.id, "status": status, "detail": detail]
            }
            do {
                let hasFailure = statuses.contains { $0["status"] as? String == "failed" }
                let data = try JSONSerialization.data(withJSONObject: [
                    "schema": 1, "finished_at": ISO8601DateFormatter().string(from: Date()),
                    "status": hasFailure ? "incomplete" : "completed", "steps": statuses,
                    "meaning": "capture cleanup and transport only; not reconstruction completion"
                ], options: [.prettyPrinted, .sortedKeys])
                try data.write(to: folder.appendingPathComponent("capture_finish.json"), options: .atomic)
                done(.completed("收尾结果已保存在手机会话中"))
            } catch { done(.failed("收尾结果保存失败：\(error.localizedDescription)")) }
        }
    }

    private func startJPEGStream() {
        guard !isFinishing, settings.streamingEnabled, stream == nil, isRunning || source != nil else { return }
        // 普通实时流发的是 frames/ 的 JPEG 帧；后置路不存手机端 JPEG 时（默认）没有可发的帧，不启动（数据照常存在手机里）
        if route == .rear, !settings.rearJPEG { return }
        let client = StreamClient(manualHost: settings.manualHost, manualPort: settings.manualPort)
        client.onState = { [weak self] st in DispatchQueue.main.async { self?.streamState = st } }
        client.onDropped = { [weak self] n in DispatchQueue.main.async { self?.droppedFrames = n } }
        client.sendSessionStart(meta: meta)
        client.start()
        stream = client
    }

    /// 后置路：锁定或放开对焦、曝光与白平衡。其他路别不支持，按钮不显示。
    var canLockCamera: Bool { source is RearARSource }

    /// 开了闪光灯试验（会自动锁定）时，锁定后不能用按钮放开：开、关两帧的曝光必须相同（2026-10-03）。
    var lockHeldByTorch: Bool { cameraLocked && (meta.torch_strobe?.lock_camera ?? false) }

    func toggleCameraLock() {
        guard let rear = source as? RearARSource else { return }
        if lockHeldByTorch {
            raw?.logEvent("camera_lock_refused", ["reason": "torch_strobe"])
            return
        }
        let want = !cameraLocked
        if rear.setCameraLocked(want) {
            cameraLocked = want
            raw?.logEvent("camera_lock", ["locked": want])
        }
    }

    var isTabletop: Bool { meta.setup == CaptureSetup.tabletop.rawValue }
    var lapText: String { lap.text(tabletop: isTabletop) }

    /// 换圈按钮：除了改提示文字，还在原始记录里留一个时间点，离线调试时能知道每一圈的起止。
    func advanceLap() {
        lap = lap.next
        raw?.logEvent("lap", ["now": lapText])
    }

    // MARK: 每帧

    /// 后置路不存手机端 JPEG 时：只算深度中位数与有效比例给界面（在来源的回调队列上调用，计算放到 statsQueue）。
    private func depthPreview(_ depth: Data, _ w: Int, _ h: Int) {
        statsQueue.async { [weak self] in
            guard let self else { return }
            let stats = DepthMap.stats(depth, stride: 4)
            self.pendingMedian = stats.median.map(Double.init)
            self.pendingRatio = stats.validRatio
            if !self.aspectWarned { self.aspectWarned = true; DispatchQueue.main.async { self.depthSizeText = "深度 \(w)×\(h)" } }
        }
    }

    private func handle(_ frame: CapturedFrame) {
        recorder?.write(frame) { [weak self] bytes, _, err in
            DispatchQueue.main.async {
                self?.bytesWritten = bytes
                if let err { self?.errorMessage = err }
            }
        }
        stream?.send(frame)

        statsQueue.async { [weak self] in
            guard let self else { return }
            let stats = DepthMap.stats(frame.depth, stride: 4)
            self.pendingMedian = stats.median.map(Double.init)
            self.pendingRatio = stats.validRatio
            self.pendingCount = frame.header.index + 1
            if self.route == .front, self.settings.previewEnabled {
                self.previewCounter += 1
                if self.previewCounter % 2 == 0 {
                    // 伪彩与 Mac 端同一套：蓝近红远，无效黑；前置路取景距离近，量程取 0.10–0.60 m。
                    let img = DepthMap.render(depth: frame.depth, width: frame.header.depthWidth,
                                              height: frame.header.depthHeight, range: 0.10...0.60).image.map { UIImage(cgImage: $0) }
                    DispatchQueue.main.async { self.depthImage = img }
                }
            }
            if !self.aspectWarned, frame.header.rgb_size.count == 2, frame.header.depth_size.count == 2 {
                self.aspectWarned = true
                let ra = Double(frame.header.rgb_size[0]) / Double(frame.header.rgb_size[1])
                let da = Double(frame.header.depth_size[0]) / Double(frame.header.depth_size[1])
                let text = "彩色 \(frame.header.rgb_size[0])×\(frame.header.rgb_size[1])，深度 \(frame.header.depth_size[0])×\(frame.header.depth_size[1])"
                    + (abs(ra - da) > 0.02 ? "（宽高比不同，Mac 端需核对视场对齐）" : "")
                DispatchQueue.main.async { self.depthSizeText = text }
            }
        }
    }

    private func tick() {
        if isRunning, let s = startDate { elapsed = Date().timeIntervalSince(s) }
        statsQueue.sync {
            medianDepth = pendingMedian
            validRatio = pendingRatio
            frameCount = pendingCount
        }
        // 后置路不存手机端 JPEG 时没有 frames/ 的帧，帧数显示写进原始视频的帧数
        if route == .rear, !settings.rearJPEG, let r = raw { frameCount = r.stats.videoFrames }
        if let r = raw {
            let st = r.stats
            rawText = "原始记录：视频 \(st.videoFrames) 帧" + (st.droppedVideoFrames > 0 ? "（未写入 \(st.droppedVideoFrames)）" : "")
                + "，深度 \(st.depthFrames) 份" + (r.videoError.map { "；\($0)" } ?? "")
            // 视频写入失败要让人马上看见：只留相机画面时卡片是收起的，rawText 看不到，所以同时放进红色的错误提示。
            if let e = r.videoError, errorMessage == nil { errorMessage = "原始视频没有在保存：\(e)。请结束后重新采集" }
        }
    }

    // MARK: 提示文字（I7）

    var distanceHint: String {
        guard let m = medianDepth else { return "没有有效深度" }
        let cm = m * 100
        let text = String(format: "深度中位数 %.0f cm", cm)
        // 桌面模式的距离由"整支桨在画面里、又不太远"决定（见实时角度提示），不按 20–30 cm 判断。
        if guide != nil { return text }
        if cm < 15 { return text + "，太近，请退后到 20–30 cm" }
        if cm > 35 { return text + "，太远，请靠近到 20–30 cm" }
        return text + "，距离合适"
    }

    var elapsedText: String {
        let s = Int(elapsed)
        return String(format: "%02d:%02d", s / 60, s % 60)
    }

    static func requestCamera() async -> Bool {
        switch AVCaptureDevice.authorizationStatus(for: .video) {
        case .authorized: return true
        case .notDetermined: return await AVCaptureDevice.requestAccess(for: .video)
        default: return false
        }
    }
}
