import CoreVideo
import Foundation
import PropScanCore

/// 实时建模（2026-09-25，第二阶段第三批 D）：边收边算。
/// LiveCapture 的 Worker 每写出一帧 frames/（约 10 fps）就交到这里；重建在专用的串行队列上做（IncrementalReconstructor，
/// 与 Python 原型 tools/incremental_reconstruct.py 同一套规则），每 10 s 采集时间输出一次，会话结束时再做一次严格收尾。
/// 结果写进会话文件夹的 live_recon/（每次输出的 sections、compare、timeline.jsonl、timing.json、log.txt），不碰流水线的 out/。
/// 接收与存盘不等重建：
///   - 帧交过来时只复制这一帧的灰度平面（约 8 MB）；排队里带灰度的帧超过 maxGrayQueued 帧后不再复制，重建器改为读回 frames/ 的 JPEG；
///   - 输出到期时排队的帧超过 skipBacklogFrames 帧（重建落后约 5 s 以上），这次输出跳过，记在 timeline 里；
///   - 重建跟不上不会让 workQueue 积压：这里的入队只做一次 memcpy。
/// 只在板模式（meta.json 的 pose_source 为 board）下工作；其余会话不建重建器。
final class LiveRecon {
    struct State {
        var enabled = true
        var running = false
        var status = ""
        var last: IncrementalReconstructor.OutputSummary?
        var finalResult: IncrementalReconstructor.OutputSummary?
        var strictResult: IncrementalReconstructor.OutputSummary?
        var framesQueued = 0
        var framesDone = 0
        var outputsSkipped = 0
        var error: String?
        var folder: String = ""
    }

    enum Keys {
        static let enabled = "ps.liveRecon"                 // 开关，默认开
        static let visionJPEG = "ps.liveReconVisionJPEG"    // Vision 先编成内存 JPEG（默认开）；关掉则直接交像素
        static let searchThreads = "ps.liveReconSearchThreads"
    }

    static var enabledSetting: Bool { UserDefaults.standard.object(forKey: Keys.enabled) as? Bool ?? true }

    /// 所有会话共用一个重建队列：上一个会话收尾时，下一个会话的帧排在后面（GPU 缓冲不会同时占两份）。
    static let queue = DispatchQueue(label: "propscan.live.recon", qos: .utility, autoreleaseFrequency: .workItem)

    let maxGrayQueued = 24
    let skipBacklogFrames = 50
    var onState: ((State) -> Void)?

    private let lock = NSLock()
    private var queued = 0, queuedGray = 0
    private var cancelled = false
    private var state = State()
    private var recon: IncrementalReconstructor?
    private let outDir: URL
    private var logHandle: FileHandle?
    private let framesDir: URL

    /// folder：会话文件夹；metaJSON：meta.json 的内容。不是板模式或建不起来时返回 nil（原因写进日志）。
    init?(folder: URL, metaJSON: [String: Any]) {
        guard LiveRecon.enabledSetting else { return nil }
        guard (metaJSON["pose_source"] as? String) == "board", let board = metaJSON["board"] as? [String: Any] else {
            FrameReceiver.appendToFile("实时建模 不做：这个会话不是板模式（meta.json 的 pose_source 不是 board）")
            return nil
        }
        outDir = folder.appendingPathComponent("live_recon", isDirectory: true)
        framesDir = folder.appendingPathComponent("frames", isDirectory: true)
        state.folder = outDir.path
        let model = metaJSON["prop_model"] as? String ?? ""
        let ud = UserDefaults.standard
        let repo = NSString(string: "~/Desktop/Study/2026S2C/AERO2711").expandingTildeInPath
        let pe0Root = ud.string(forKey: "ps.pe0Root") ?? (repo + "/notes/datasets/APC_official/PE0-FILES_WEB")
        let uiucRoot = ud.string(forKey: "ps.uiucRoot") ?? (repo + "/notes/datasets/UIUC_propDB/UIUC-propDB")
        let refs = ReferenceFiles.guess(model: model, pe0Root: URL(fileURLWithPath: pe0Root), uiucRoot: URL(fileURLWithPath: uiucRoot))
        var p = IncrementalReconstructor.Params()
        p.visionViaJPEG = ud.object(forKey: Keys.visionJPEG) as? Bool ?? true
        if let t = ud.object(forKey: Keys.searchThreads) as? Int, t >= 1 { p.heightSearchThreads = t }
        do {
            try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
            let r = try IncrementalReconstructor(boardJSON: board, model: model, pe0: refs.pe0.flatMap { ReferenceFiles.loadPE0($0) },
                                                 uiuc: refs.uiuc.flatMap { ReferenceFiles.loadUIUC($0) }, outDir: outDir, params: p)
            r.pe0Path = refs.pe0?.path
            r.uiucPath = refs.uiuc?.path
            recon = r
        } catch {
            FrameReceiver.appendToFile("实时建模 建不起来：\(error)")
            return nil
        }
        let lu = outDir.appendingPathComponent("log.txt")
        FileManager.default.createFile(atPath: lu.path, contents: nil)
        logHandle = try? FileHandle(forWritingTo: lu)
        let t0 = Date()
        recon?.log = { [weak self] s in
            let line = String(format: "[%8.1fs] ", Date().timeIntervalSince(t0)) + s + "\n"
            self?.logHandle?.write(Data(line.utf8))
        }
        recon?.log("实时建模：型号 \(model)，UIUC \(refs.uiuc?.lastPathComponent ?? "没有找到")，PE0 \(refs.pe0?.lastPathComponent ?? "没有找到")，"
                   + "Vision \(p.visionViaJPEG ? "内存 JPEG" : "直接交像素")，桨高搜索 \(p.heightSearchThreads) 线程")
        recon?.shouldSkipOutput = { [weak self] _ in
            guard let self else { return false }
            self.lock.lock(); defer { self.lock.unlock() }
            return self.queued > self.skipBacklogFrames
        }
        recon?.onOutput = { [weak self] s in
            guard let self else { return }
            self.update { st in
                if s.strict { st.strictResult = s } else if s.final { st.finalResult = s }
                st.last = s
            }
        }
        state.running = true
        state.status = "等待第一次输出（每 10 s 采集时间一次）"
    }

    private func update(_ f: (inout State) -> Void) {
        lock.lock()
        f(&state)
        state.framesQueued = queued
        let s = state
        lock.unlock()
        onState?(s)
    }

    /// 在 workQueue 上调用：frames/ 刚写出第 index 帧。headerJSON 是写进 frames/NNNNNN.json 的同一份字节。
    func frameWritten(index: Int, headerJSON: Data, info: [String: Any], depth: Data, conf: Data?, pixelBuffer: CVPixelBuffer?) {
        guard let meta = FrameMeta.parse(headerJSON) else { return }
        lock.lock()
        if cancelled { lock.unlock(); return }
        let wantGray = queuedGray < maxGrayQueued
        queued += 1
        lock.unlock()
        var gray: ReconGrayImage? = nil
        if wantGray, let pb = pixelBuffer, CVPixelBufferGetPlaneCount(pb) >= 1 {
            CVPixelBufferLockBaseAddress(pb, .readOnly)
            if let y = CVPixelBufferGetBaseAddressOfPlane(pb, 0) {
                gray = ReconGrayImage(copying: y, width: CVPixelBufferGetWidthOfPlane(pb, 0), height: CVPixelBufferGetHeightOfPlane(pb, 0),
                                      rowBytes: CVPixelBufferGetBytesPerRowOfPlane(pb, 0))
            }
            CVPixelBufferUnlockBaseAddress(pb, .readOnly)
        }
        if gray != nil { lock.lock(); queuedGray += 1; lock.unlock() }
        let raw = RawFrameInfo(tracking: info["tracking"] as? String, exposureS: (info["exposure_s"] as? NSNumber)?.doubleValue)
        let dv: [Float] = depth.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let cv: [UInt8]? = conf.map { [UInt8]($0) }
        let url = framesDir.appendingPathComponent(String(format: "%06d.jpg", index))
        let hadGray = gray != nil
        LiveRecon.queue.async { [self] in
            lock.lock()
            let stop = cancelled
            lock.unlock()
            if !stop, let r = recon {
                r.ingest(.init(meta: meta, raw: raw, depth: dv, conf: cv, gray: gray, jpegURL: url))
            }
            lock.lock()
            queued -= 1
            if hadGray { queuedGray -= 1 }
            lock.unlock()
            update { st in
                st.framesDone += 1
                st.outputsSkipped = recon?.counts["outputs_skipped"] ?? 0
                if st.last != nil && st.running { st.status = "边收边算" }
            }
        }
    }

    /// 手机端（Mac 端 GuideEngine）定的桨高：定下之后给一次（米、从采集开始第几秒）。
    func setPhoneHeight(metres: Double, settledAtS: Double) {
        LiveRecon.queue.async { [self] in
            recon?.hPhoneMM = 1000 * metres
            recon?.hPhoneAtS = settledAtS
        }
    }

    /// 会话结束：最后一次输出与严格收尾，写 final/、strict/。在重建队列上排在所有帧之后。
    func finish() {
        update { st in st.status = "采集已结束，正在收尾（最后一次输出与严格收尾）" }
        LiveRecon.queue.async { [self] in
            lock.lock()
            let stop = cancelled
            lock.unlock()
            guard !stop, let r = recon else { return }
            let t0 = Date()
            let (fin, st) = r.finish()
            r.log(String(format: "收尾用时 %.1f s", Date().timeIntervalSince(t0)))
            try? logHandle?.close()
            update { s in
                s.running = false
                s.finalResult = fin ?? s.finalResult
                s.strictResult = st ?? s.strictResult
                s.status = st != nil ? "已完成：严格收尾结果在 live_recon/strict/" : (fin != nil ? "已完成（没有严格收尾结果）" : "已完成，没有得到截面")
            }
            recon = nil                                        // 放掉 GPU 缓冲
        }
    }

    /// 中途关掉实时建模：后面的帧不再计算，不做收尾。
    func cancel() {
        lock.lock(); cancelled = true; lock.unlock()
        update { st in st.running = false; st.status = "实时建模已关掉（这个会话不再计算）" }
        LiveRecon.queue.async { [self] in
            recon?.writeRecords()
            try? logHandle?.close()
            recon = nil
        }
    }
}
