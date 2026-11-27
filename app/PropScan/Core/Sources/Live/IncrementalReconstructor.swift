import CoreImage
import Foundation
import Metal

// 增量重建器：移植清单第 1 到 24 项串成一条链（2026-09-25，第二阶段第三批 D）。
//
// 对应 pipeline/tools/incremental_reconstruct.py 的 Incremental：
//   ingest(k)         每来一帧：帧头、深度中位数、追踪正常的帧检测标记并解位姿（Board/BoardPoseTracker）；另存毂顶用的深度小块（Geometry/HubDepthStore）
//   output(t)         每 10 s 采集时间一次：板位姿（含向内偏差的稳定后保持）、运动模糊、关注点、全局几何（Geometry/GlobalGeometry：
//                     找桨、毂顶、桨高、位置的稳定后保持、选帧、支撑物半径）、逐帧掩码（Mask/ + BoardMask/）、重解与验收数（Recon/）
//   finish()          会话结束：最后一次输出（容差模式），再做一次严格收尾（缓存条件与最终值不完全相同的全部重算、不保持）
// 需要画面的逐帧处理（找桨取点、求桨高的板判据掩码、Vision、逐帧掩码）只对被选中、还没算过或条件变了的帧做，结果按帧缓存；
// 缓存条件与容差照原型的 cached_* 与 ctx（--tol-* 的默认值），计数照原型的 counts（picks_computed 等）。
// 与原型不同的地方：
//   - 颜色判据的后备（板判据找不到桨时改用颜色判据）不移植（9-25 定）：这次输出记为"找不到桨"（stage no_prop）；
//   - 画面从 frames/ 的 JPEG 读回（ReconFrameImages.swift），解码器是 ImageIO，不是 cv2；
//   - Vision 在进程内（VisionSegmenter），默认先把裁剪图编成内存 JPEG（9-25 定），可以设成直接交像素；
//   - PE0 与 UIUC 参照表由 Swift 读（ReferenceFiles.swift）。
// 不是线程安全的：全部调用放在一个串行队列上（ReconGPU、BoardMasker、VisionSegmenter 都要求这样）。

/// 可选值写进 JSON 字典：nil 写 null
func fmt2(_ x: Double?) -> String { x.map { String(format: "%.5f", $0) } ?? "—" }
@inline(__always) func jv<T>(_ x: T?) -> Any { if let v = x { return v as Any }; return NSNull() }

public final class IncrementalReconstructor {
    // ------------------------------------------------------------ 参数
    public struct Params {
        public var everySec = 10.0                     // --every-sec
        public var strictFinal = true                  // 结束时做严格收尾（--no-strict 的反面）
        public var visionViaJPEG = true                // Vision 输入：先编成内存 JPEG（true）或直接交像素（false）
        public var heightSearchThreads = 4             // 桨高搜索的并行线程数（GlobalGeometry.Params.heightSearchThreads）
        public var maxFrames = 120
        public var maxBlurPx = 8.0
        public var minElevation: Double? = 15.0
        public var viewBinDeg = (10.0, 8.0)
        public var boardMinMarkers = 4
        // 缓存条件的容差（原型 --tol-*）
        public var tolMM = 2.0
        public var tolCentreMM = 5.0
        public var tolPoseMM = 1.0
        public var tolPoseRot = 0.003
        public var tolInsetMM = 0.02
        public var tolProbeMM = 10.0
        public var hold = StabilityHold.Params()
        public var colourFallback = false              // 不移植
        public var imageCacheFrames = 3
        public var reserveBoardMaskPixels: Int? = 3840 * 2160
        public var library: ReconGPU.LibrarySource = .bundle
        /// 诊断：每次重解后用同一批输入再解一次，比较 sections（核对重解是否每次相同）
        public var checkResolveRepeat = false
        /// 每次输出结束时清掉 Vision 用的 CIContext 的缓存。2026-09-25 正面前 1300 帧核对：结果逐位相同、用时相同，
        /// 进程常驻内存峰值 5.8 GB → 3.7 GB。环境变量 PROPSCAN_RECON_CLEAR_CI=0 时关掉（诊断用）。
        public var clearCIContextCaches = ProcessInfo.processInfo.environment["PROPSCAN_RECON_CLEAR_CI"] != "0"
        public init() {}
    }

    /// 一帧到达时交进来的东西。
    public struct FrameInput {
        public var meta: FrameMeta
        public var raw: RawFrameInfo?
        public var depth: [Float]?                     // depth_size 个 float32（米）
        public var conf: [UInt8]?
        public var gray: ReconGrayImage?               // 追踪正常的帧要检测标记；nil 时从 jpegURL 解码
        public var jpegURL: URL                        // frames/NNNNNN.jpg（逐帧处理要回读）
        public init(meta: FrameMeta, raw: RawFrameInfo?, depth: [Float]?, conf: [UInt8]?, gray: ReconGrayImage?, jpegURL: URL) {
            self.meta = meta; self.raw = raw; self.depth = depth; self.conf = conf; self.gray = gray; self.jpegURL = jpegURL
        }
    }

    /// 一次输出（给界面与记录）。
    public struct OutputSummary {
        public var tCaptureS: Double
        public var nFrames: Int
        public var strict: Bool
        public var final: Bool
        public var stage: String                       // 与原型 rec["stage"] 相同的英文代号
        public var stageText: String                   // 界面用的中文
        public var nSelected: Int?
        public var nViews: Int?
        public var nNewViews: Int?
        public var diameterIn: Double?
        public var cRUIUC: Double?                     // 比例（0.028 即 2.8%）
        public var betaUIUC: Double?                   // 度
        public var cRPE0: Double?, betaPE0: Double?
        public var nReliable: Int?, nBand: Int?
        public var heightMM: Double?
        public var held: Bool                          // 位置在稳定后保持中（这次没有换值）
        public var placeChanged: Bool
        public var supportRadiusMM: Double?
        public var seconds: Double                     // 这次输出的用时
        public var lagS: Double?                       // 算完时比这次输出对应的采集时刻晚多少秒（实时接收时由调用方填）
    }

    // ------------------------------------------------------------ 状态
    public let params: Params
    public let tracker: BoardPoseTracker
    public let hold: StabilityHold
    public let geometry: GlobalGeometry
    public let masker: BoardMasker
    public let scene: BoardMaskScene
    public let segmenter = VisionSegmenter()
    public let gpu: ReconGPU
    public let resolver: Resolver
    public let images: ReconImageCache
    public let model: String
    public let RNominal: Double?
    public var pe0: ReferenceTable?
    public var uiuc: ReferenceTable?
    public var pe0Path: String?, uiucPath: String?
    /// 输出目录（nil 时不写文件）
    public let outDir: URL?
    public var log: (String) -> Void = { _ in }
    public var onOutput: ((OutputSummary) -> Void)?
    /// 是否跳过这次到期的输出（实时接收积压时由调用方给；回放时 nil，不跳过）
    public var shouldSkipOutput: ((_ tCap: Double) -> Bool)?

    public private(set) var frames = [GlobalGeometry.FrameInfo]()
    public private(set) var jpegURLs = [URL]()
    /// 板世界里的每帧位姿（最近一次输出时的值；原型把 fr.pose_arkit 换成它）
    public private(set) var poses = [Mat4?]()
    private var lastBoardFromArkit: Mat4?
    private var tFirst: Double?
    private var nextT: Double
    private var lastOutK = -1
    public private(set) var strict = false
    /// 手机端（Mac 端 GuideEngine）定的桨高（mm）与从采集的第几秒起可用
    public var hPhoneMM: Double?, hPhoneAtS: Double?

    // 缓存（原型的 pick_cache、hmask_cache、vis_cache、view_cache）
    struct PoseCtx { var c: V3; var R: [Double] }
    struct PickEntry { var method: String; var centre: V3; var inset: Double?; var pose: PoseCtx; var pick: PropPick? }
    struct HMaskEntry { var ring: [V3]; var hub: V3; var margin: Int; var inset: Double?; var pose: PoseCtx; var mask: PackedMask?; var fail: String? }
    struct VisEntry { var ring: [V3]; var hub: V3; var margin: Int; var pose: PoseCtx; var entry: VisionEntry?; var fail: String?; var id: Int }
    struct ViewEntry { var ring: [V3]; var core: [V3]; var visionID: Int; var inset: Double?; var pose: PoseCtx; var entry: ViewMaskEntry?; var skipped: String?; var revision: Int }
    private var pickCache = [Int: PickEntry]()
    private var hmaskCache = [Int: HMaskEntry]()
    private var visCache = [String: VisEntry]()
    private var viewCache = [Int: ViewEntry]()
    private var visSeq = 0
    public private(set) var counts = [String: Int]()

    // 记录
    public private(set) var timeline = [[String: Any]]()
    public private(set) var summaries = [OutputSummary]()
    /// 最近一次出了截面的输出；s3d 是 sections_3d.json 的内容（2026-10-11 加，只在 final/、strict/ 写出）
    private var lastGood: (rows: [SectionRow], compare: [String: Any], s3d: [String: Any])?
    /// 用时（秒）：名字 → 每次的值
    public private(set) var timers = [String: [Double]]()
    public private(set) var peakResidentBytes = 0
    public private(set) var peakMetalBytes = 0

    public init(boardJSON: [String: Any], model: String, pe0: ReferenceTable?, uiuc: ReferenceTable?, outDir: URL?,
                params: Params = Params()) throws {
        self.params = params
        guard let board = ArucoGridBoard(json: boardJSON),
              let est = BoardPoseEstimator(board: board, minMarkers: params.boardMinMarkers) else {
            throw ReconGPUError("meta.json 的 board 不是 aruco_grid，或建不了标记检测器")
        }
        tracker = BoardPoseTracker(estimator: est)
        hold = StabilityHold(params: params.hold)
        scene = try BoardMaskScene(boardJSON: boardJSON)
        masker = try BoardMasker(scene: scene, insetMM: 0, library: params.library)
        if let px = params.reserveBoardMaskPixels { try masker.reserve(pixels: px) }
        gpu = try ReconGPU(library: params.library)
        resolver = Resolver(gpu: gpu)
        self.model = model
        let dia = ReferenceFiles.guessDiameterIn(model)
        RNominal = dia.map { $0 * 25.4 / 2 }
        self.pe0 = pe0
        self.uiuc = uiuc
        self.outDir = outDir
        var gp = GlobalGeometry.Params()
        gp.RNominal = RNominal
        gp.minElevation = params.minElevation
        gp.maxFrames = params.maxFrames
        gp.maxBlurPx = params.maxBlurPx
        gp.viewBinDeg = params.viewBinDeg
        gp.outlineHalf = scene.outerHalf
        gp.colourFallback = params.colourFallback
        gp.heightSearchThreads = params.heightSearchThreads
        geometry = GlobalGeometry(params: gp, hold: hold)
        nextT = params.everySec
        images = ReconImageCache(capacity: params.imageCacheFrames) { _ in nil }
        images.url = { [weak self] k in
            guard let self, k < self.jpegURLs.count else { return nil }
            return self.jpegURLs[k]
        }
        if let o = outDir { try FileManager.default.createDirectory(at: o, withIntermediateDirectories: true) }
    }

    @inline(__always) static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
    @inline(__always) static func secs(_ t0: UInt64) -> Double { Double(now() - t0) / 1e9 }
    func addTimer(_ name: String, _ s: Double) { timers[name, default: []].append(s) }
    func bump(_ name: String, _ n: Int = 1) { counts[name, default: 0] += n }

    // ------------------------------------------------------------ 每来一帧
    /// 返回这一帧之后是否做了一次输出。
    @discardableResult
    public func ingest(_ f: FrameInput) -> OutputSummary? {
        let k = tracker.records.count
        let t0 = Self.now()
        frames.append(GlobalGeometry.FrameInfo(K: f.meta.K, rgbSize: f.meta.rgbSize, depthSize: f.meta.depthSize))
        jpegURLs.append(f.jpegURL)
        poses.append(nil)
        let tracked = PerFrame.isTracked(f.meta.poseArkit, f.raw?.tracking)
        var gray = f.gray
        if tracked && gray == nil {
            let tg = Self.now()
            gray = ReconImageDecode.gray(url: f.jpegURL)
            addTimer("frame:decode_gray", Self.secs(tg))
        }
        let before = tracker.timing
        let depthPtr: (UnsafeBufferPointer<Float>?) -> Void = { d in
            if let g = gray {
                self.tracker.ingest(meta: f.meta, raw: f.raw, depth: d, gray: (UnsafePointer(g.data), g.width, g.height, g.rowBytes))
            } else {
                self.tracker.ingest(meta: f.meta, raw: f.raw, depth: d, gray: nil)
            }
        }
        if let d = f.depth, d.count == f.meta.depthSize.0 * f.meta.depthSize.1 { d.withUnsafeBufferPointer { depthPtr($0) } } else { depthPtr(nil) }
        let after = tracker.timing
        addTimer("frame:depth_median", after.depthMedian - before.depthMedian)
        if tracked { addTimer("frame:aruco_detect", after.detect - before.detect) }
        if after.pnp > before.pnp { addTimer("frame:pnp", after.pnp - before.pnp) }
        // 毂顶用的深度小块：这帧此刻的板位姿（刚解出的 PnP；没有时按上次输出的板与 ARKit 之差接过来）
        if tracked, let d = f.depth, d.count == f.meta.depthSize.0 * f.meta.depthSize.1 {
            var W: Mat4? = nil
            if let p = tracker.pnp[k], let r = p, r.T.m.allSatisfy({ $0.isFinite }) {
                var w = r.T.inverse()
                if w[2, 3] > 0 { w[0, 3] /= 1000; w[1, 3] /= 1000; w[2, 3] /= 1000; W = w }
            }
            if W == nil, let B = lastBoardFromArkit, let A = f.meta.poseArkit { W = B * A }
            let th = Self.now()
            d.withUnsafeBufferPointer { dp in
                if let c = f.conf, c.count == d.count {
                    c.withUnsafeBufferPointer { cp in
                        geometry.hubStore.arrive(k: k, W: W, rgbK: f.meta.K, rgbSize: f.meta.rgbSize, depthSize: f.meta.depthSize, depth: dp, conf: cp)
                    }
                } else {
                    geometry.hubStore.arrive(k: k, W: W, rgbK: f.meta.K, rgbSize: f.meta.rgbSize, depthSize: f.meta.depthSize, depth: dp, conf: nil)
                }
            }
            addTimer("frame:hub_store", Self.secs(th))
        }
        addTimer("frame:ingest_total", Self.secs(t0))
        if tFirst == nil { tFirst = f.meta.tSec }
        let tCap = f.meta.tSec - tFirst!
        if tCap >= nextT {
            var s: OutputSummary? = nil
            if let skip = shouldSkipOutput, skip(tCap) {
                bump("outputs_skipped")
                log(String(format: "  输出 t=%6.1fs 跳过（重建跟不上采集）", tCap))
                timeline.append(["t_capture_s": tCap, "n_frames": k + 1, "stage": "skipped_backlog", "final": false, "strict": false])
            } else {
                s = output(tCap: tCap, final: false)
                lastOutK = k
            }
            while nextT <= tCap { nextT += params.everySec }
            sampleMemory()
            return s
        }
        return nil
    }

    /// 会话结束：最后一次输出（最后一帧不在上次输出里时），写 final/；再严格收尾，写 strict/。
    public func finish() -> (final: OutputSummary?, strict: OutputSummary?) {
        let n = tracker.records.count
        guard n > 0, let t0 = tFirst else { return (nil, nil) }
        let tEnd = tracker.records[n - 1].meta.tSec - t0
        var fin: OutputSummary? = nil
        if lastOutK != n - 1 {
            fin = output(tCap: tEnd, final: true)
        } else if !summaries.isEmpty {
            summaries[summaries.count - 1].final = true
            if !timeline.isEmpty { timeline[timeline.count - 1]["final"] = true }
            fin = summaries.last
        }
        writeFinal("final")
        var st: OutputSummary? = nil
        if params.strictFinal && lastGood != nil {
            log("  严格收尾：条件与最终值不完全相同的缓存全部重算")
            strict = true
            st = output(tCap: tEnd, final: true)
            writeFinal("strict")
        }
        sampleMemory()
        writeRecords()
        return (fin, st)
    }

    // ------------------------------------------------------------ 缓存条件
    func poseCtx(_ W: Mat4) -> PoseCtx {
        let T = GMath.camFromWorld(W)
        let c = GMath.camCentre(T)
        return PoseCtx(c: c, R: [T[0, 0], T[0, 1], T[0, 2], T[1, 0], T[1, 1], T[1, 2], T[2, 0], T[2, 1], T[2, 2]])
    }
    @inline(__always) func within(_ a: Double, _ b: Double, _ tol: Double) -> Bool { strict || tol == 0 ? a == b : abs(a - b) <= tol }
    func within(_ a: V3, _ b: V3, _ tol: Double) -> Bool { within(a.x, b.x, tol) && within(a.y, b.y, tol) && within(a.z, b.z, tol) }
    func within(_ a: [V3], _ b: [V3], _ tol: Double) -> Bool {
        a.count == b.count && zip(a, b).allSatisfy { within($0.0, $0.1, tol) }
    }
    func within(_ a: Double?, _ b: Double?, _ tol: Double) -> Bool {
        if let a, let b { return within(a, b, tol) }
        return a == nil && b == nil
    }
    func samePose(_ a: PoseCtx, _ b: PoseCtx) -> Bool {
        within(a.c, b.c, params.tolPoseMM) && a.R.count == b.R.count && zip(a.R, b.R).allSatisfy { within($0.0, $0.1, params.tolPoseRot) }
    }
    /// ctx_diff 的一项：两组点的最大绝对差
    func maxDiff(_ a: [V3], _ b: [V3]) -> Double {
        guard a.count == b.count else { return .infinity }
        var m = 0.0
        for (p, q) in zip(a, b) { m = max(m, abs(p.x - q.x), abs(p.y - q.y), abs(p.z - q.z)) }
        return m
    }

    func viewFrame(_ k: Int) -> ViewFrame {
        let fi = frames[k]
        return ViewFrame(key: k, K: [fi.K.0, fi.K.1, fi.K.2, fi.K.3], Tcw: GMath.camFromWorld(poses[k]!), width: fi.rgbSize.0, height: fi.rgbSize.1)
    }
    static func p3(_ v: V3) -> P3 { (v.x, v.y, v.z) }
    func camFromBoard(_ k: Int) -> [Double]? { BoardMasker.camFromBoard(poseCamToBoardMetres: poses[k]!.m) }
    func Kl(_ k: Int) -> [Double] { let K = frames[k].K; return [K.0, K.1, K.2, K.3] }

    // ------------------------------------------------------------ 带缓存的逐帧处理（三个 provider 与逐帧掩码）
    /// 原型 cached_prop_picks + prop_picks（板判据）
    func providerPicks(_ idx: [Int], _ method: String, _ centre: V3) -> [PropPick] {
        guard method == "board" else { return [] }           // 颜色判据的后备不移植
        let inset = tracker.poseInset
        var need = [Int]()
        var pcs = [Int: PoseCtx]()
        for k in idx {
            let pc = poseCtx(poses[k]!)
            pcs[k] = pc
            if let e = pickCache[k], e.method == method, within(e.centre, centre, params.tolCentreMM), within(e.inset, inset, params.tolInsetMM),
               samePose(e.pose, pc) { continue }
            need.append(k)
        }
        for (i, k) in need.enumerated() {
            images.prefetch(Array(need[(i + 1)..<min(need.count, i + 3)]))
            if pickCache[k] != nil { bump("picks_recomputed") }
            let t0 = Self.now()
            let pick = autoreleasepool { computePick(k, centre) }
            addTimer("picks:frame", Self.secs(t0))
            pickCache[k] = PickEntry(method: method, centre: centre, inset: inset, pose: pcs[k]!, pick: pick)
            bump("picks_computed")
        }
        return idx.compactMap { pickCache[$0]?.pick }
    }

    func computePick(_ k: Int, _ centre: V3) -> PropPick? {
        let fi = frames[k]
        let W = poses[k]!
        let (poly, _) = PropLocate.searchPolygon(W: W, K: fi.K, n: GlobalGeometry.n, centreGuess: centre)
        let ws = PY.round(Double(fi.rgbSize.0) * 0.25), hs = PY.round(Double(fi.rgbSize.1) * 0.25)
        var roi = [UInt8](repeating: 0, count: ws * hs)
        let pts = poly ?? []
        pts.withUnsafeBufferPointer { p in
            roi.withUnsafeMutableBufferPointer { r in ps_fill_poly_roi(p.baseAddress, Int32(pts.count / 2), Int32(ws), Int32(hs), r.baseAddress!) }
        }
        guard let img = images.colour(k), let Tcb = camFromBoard(k) else { return nil }
        guard let (res, ok) = try? masker.pickMask(image: img.boardImage, T_cb: Tcb, K: Kl(k), detect: tracker.records[k].detection, roi: roi),
              ok else { return nil }
        guard let e = res.mask.withUnsafeBufferPointer({ PropLocate.pickEndpoints(mask: $0.baseAddress!, width: res.width, height: res.height, stride: res.width) })
        else { return nil }
        return PropPick(k: k, e1: e.e1, e2: e.e2)
    }

    /// 原型 cached_board_masks + _board_masks
    func providerHeightMasks(_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int) -> [(k: Int, m: PackedMask)] {
        let inset = tracker.poseInset
        var need = [Int]()
        var pcs = [Int: PoseCtx]()
        for k in idx {
            let pc = poseCtx(poses[k]!)
            pcs[k] = pc
            if let e = hmaskCache[k], e.margin == margin, within(e.ring, ringW, params.tolProbeMM), within(e.hub, hubW, params.tolProbeMM),
               within(e.inset, inset, params.tolInsetMM), samePose(e.pose, pc) { continue }
            need.append(k)
        }
        let ring3 = ringW.map(Self.p3), hub3 = Self.p3(hubW)
        let crops = need.map { ViewMaskGeometry.visionCrop(ring: ring3, hub: hub3, frame: viewFrame($0), margin: margin) }
        let withCrop = zip(need, crops).filter { $0.1 != nil }.map { $0.0 }
        for (i, k) in need.enumerated() {
            if let j = withCrop.firstIndex(of: k) { images.prefetch(Array(withCrop[(j + 1)..<min(withCrop.count, j + 3)])) }
            if hmaskCache[k] != nil { bump("height_masks_recomputed") }
            let t0 = Self.now()
            let (m, fail) = autoreleasepool { computeHeightMask(k, crops[i]) }
            addTimer("height_masks:frame", Self.secs(t0))
            hmaskCache[k] = HMaskEntry(ring: ringW, hub: hubW, margin: margin, inset: inset, pose: pcs[k]!, mask: m, fail: fail)
            bump("height_masks_computed")
        }
        return idx.compactMap { k in hmaskCache[k]?.mask.map { (k: k, m: $0) } }
    }

    /// crop：_board_masks 的裁剪框（范围投到画面、外接矩形加边距；nil 时这一帧跳过，与原函数相同）
    func computeHeightMask(_ k: Int, _ crop0: VisionCrop?) -> (PackedMask?, String?) {
        guard let crop = crop0 else { return (nil, nil) }
        guard let img = images.colour(k), let Tcb = camFromBoard(k) else { return (nil, nil) }
        guard let (res, ok) = try? masker.heightMask(image: img.boardImage, T_cb: Tcb, K: Kl(k), detect: tracker.records[k].detection,
                                                     rect: (crop.x0, crop.y0, crop.x1, crop.y1)) else { return (nil, "board_mask_failed") }
        if !ok { return (nil, "no_occluder_on_board") }
        let w = res.width, h = res.height, n = w * h
        var conn = res.mask
        for i in 0..<n where res.unknown[i] > 0 { conn[i] = 1 }
        var labels = [Int32](repeating: 0, count: n)
        var stats = [Int32](repeating: 0, count: 5 * 4096)
        var ncomp = conn.withUnsafeBufferPointer { mp in
            labels.withUnsafeMutableBufferPointer { lp in ps_mask_connected_components(mp.baseAddress!, Int32(w), Int32(h), w, lp.baseAddress!, &stats, 4096) }
        }
        if ncomp > 4096 {
            stats = [Int32](repeating: 0, count: 5 * Int(ncomp))
            ncomp = conn.withUnsafeBufferPointer { mp in
                labels.withUnsafeMutableBufferPointer { lp in ps_mask_connected_components(mp.baseAddress!, Int32(w), Int32(h), w, lp.baseAddress!, &stats, ncomp) }
            }
        }
        if ncomp <= 1 { return (nil, "empty") }
        let nc = Int(ncomp)
        let hx = crop.hubX, hy = crop.hubY
        let hi = PY.round(hy), wi = PY.round(hx)
        var best: Int32
        if hi >= 0 && hi < h && wi >= 0 && wi < w && labels[hi * w + wi] > 0 {
            best = labels[hi * w + wi]
        } else {
            // 质心（cv2 的 centroids：像素坐标之和除以面积）
            var sx = [Double](repeating: 0, count: nc), sy = [Double](repeating: 0, count: nc)
            for y in 0..<h { for x in 0..<w { let l = Int(labels[y * w + x]); if l > 0 { sx[l] += Double(x); sy[l] += Double(y) } } }
            var amax: Int32 = 0
            for c in 1..<nc { amax = max(amax, stats[5 * c + 4]) }
            best = 0
            var bd = Double.infinity
            for c in 1..<nc where Double(stats[5 * c + 4]) >= 0.2 * Double(amax) {
                let a = Double(stats[5 * c + 4])
                let d = PY.hypot(sx[c] / a - hx, sy[c] / a - hy)
                if d < bd { bd = d; best = Int32(c) }
            }
        }
        var keep = [UInt8](repeating: 0, count: n)
        for i in 0..<n where labels[i] == best && res.mask[i] > 0 { keep[i] = 1 }
        let pm = keep.withUnsafeBufferPointer { PackedMask.pack(x0: crop.x0, y0: crop.y0, w: w, h: h, bytes: $0.baseAddress!, stride: w) }
        return (pm, nil)
    }

    /// 原型 cached_vision_masks + _vision_masks
    func providerVision(_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int, _ kind: String) -> [(k: Int, m: PackedMask)]? {
        var need = [Int]()
        var pcs = [Int: PoseCtx]()
        for k in idx {
            let pc = poseCtx(poses[k]!)
            pcs[k] = pc
            if let e = visCache["\(k)/\(kind)"], e.margin == margin, within(e.ring, ringW, params.tolMM), within(e.hub, hubW, params.tolMM),
               samePose(e.pose, pc) { continue }
            need.append(k)
        }
        let ring3 = ringW.map(Self.p3), hub3 = Self.p3(hubW)
        let crops = need.map { ViewMaskGeometry.visionCrop(ring: ring3, hub: hub3, frame: viewFrame($0), margin: margin) }
        let withCrop = zip(need, crops).filter { $0.1 != nil }.map { $0.0 }
        for (i, k) in need.enumerated() {
            let key = "\(k)/\(kind)"
            if let j = withCrop.firstIndex(of: k) { images.prefetch(Array(withCrop[(j + 1)..<min(withCrop.count, j + 3)])) }
            if visCache[key] != nil { bump("vision_recomputed") }
            let t0 = Self.now()
            var entry: VisionEntry? = nil, fail: String? = nil
            autoreleasepool {
                if let crop = crops[i], let img = images.colour(k) {
                    let tv = Self.now()
                    let r = segmenter.segment(ciImage: img.ci, crop: crop, viaJPEG: params.visionViaJPEG)
                    addTimer("vision:segment", Self.secs(tv))
                    entry = r.entry(at: crop)
                    if !r.ok { fail = r.reason }
                }
            }
            addTimer("vision:frame", Self.secs(t0))
            visSeq += 1
            visCache[key] = VisEntry(ring: ringW, hub: hubW, margin: margin, pose: pcs[k]!, entry: entry, fail: fail, id: visSeq)
            bump("vision_computed")
        }
        return idx.compactMap { k in visCache["\(k)/\(kind)"]?.entry.map { e in (k: k, m: PackedMask(x0: e.x0, y0: e.y0, w: e.width, h: e.height, bits: e.bits)) } }
    }

    /// 逐帧掩码（colour_views 的一帧加 entry_from_view）：范围、Vision 掩码交给板判据、其余部分。
    func computeView(_ k: Int, geom: ViewMaskGeometry) -> (ViewMaskEntry?, String) {
        let f = viewFrame(k)
        let t0 = Self.now()
        guard let img = images.colour(k) else { return (nil, "not_returned") }
        addTimer("views:image", Self.secs(t0))
        var t = Self.now()
        guard let roi = geom.roi(frame: f) else { return (nil, "not_returned") }
        var vm: [UInt8]? = nil
        if let ve = visCache["\(k)/band"]?.entry { vm = geom.visionOutside(ve, roi: roi) }
        addTimer("views:roi_and_vision_outside", Self.secs(t)); t = Self.now()
        guard let Tcb = camFromBoard(k),
              let (res, ok) = try? masker.viewMask(image: img.boardImage, T_cb: Tcb, K: f.K, detect: tracker.records[k].detection, roi: roi.roiS,
                                                   roiSize: (roi.bw, roi.bh), offset: (roi.x0, roi.y0), vision: vm) else {
            return (nil, "board_mask_failed")
        }
        addTimer("views:board_mask", Self.secs(t)); t = Self.now()
        let unk: [UInt8]? = res.unknown.contains(where: { $0 != 0 }) ? res.unknown : nil
        let outc = geom.finish(frame: f, roi: roi, m: ok ? res.mask : nil, unk: unk, skipReason: "no_occluder_on_board")
        addTimer("views:finish", Self.secs(t))
        switch outc {
        case .entry(let e): return (e, "")
        case .skipped(let r): return (nil, r)
        }
    }

    // ------------------------------------------------------------ 一次输出
    struct OutState {
        var rec: [String: Any] = [:]
        var lines = [String]()
        var counts0 = [String: Int]()
    }

    @discardableResult
    public func output(tCap: Double, final: Bool) -> OutputSummary {
        let tOut = Self.now()
        var st = OutState()
        st.counts0 = counts
        st.rec = ["t_capture_s": (tCap * 1000).rounded() / 1000, "n_frames": tracker.records.count, "final": final, "strict": strict]
        var summary = OutputSummary(tCaptureS: tCap, nFrames: tracker.records.count, strict: strict, final: final, stage: "", stageText: "",
                                    held: false, placeChanged: false, seconds: 0)
        func done(_ stage: String, _ text: String) -> OutputSummary {
            st.rec["stage"] = stage
            summary.stage = stage
            summary.stageText = text
            return finishOutput(&st, &summary, tOut)
        }
        var tg = Self.now()
        func lap(_ name: String) { addTimer("output:" + name, Self.secs(tg)); tg = Self.now() }
        let ok = tracker.trackedIndices
        st.rec["n_tracked"] = ok.count
        if ok.count < 12 { return done("too_few_tracked", "追踪正常的帧不到 12 帧") }
        let strictNow = strict
        let u = tracker.update(ok: ok) { [hold] raw, n in hold.inset(raw: raw, nVals: n, strict: strictNow) }
        if u.resolvedAll {
            masker.setInset(u.insetMM)
            bump("inset_changes")
        }
        st.rec["inset_mm"] = u.insetMM
        st.rec["inset_raw_mm"] = u.insetRawMM
        st.rec["max_rms_px"] = u.maxRmsPx
        st.rec["n_board"] = u.solved.count
        st.rec["n_arkit_bridged"] = u.nBridged
        lap("board_poses")
        if u.solved.isEmpty { return done("no_board_pose", "没有合格的板位姿") }
        lastBoardFromArkit = u.boardFromArkit
        for (k, W) in u.poses { poses[k] = W }
        // 运动模糊（深度中位数在帧到达时已量好）、关注点
        let nF = tracker.records.count
        var dm = [Double]()
        var i = 0
        while i < nF { if let v = tracker.records[i].depthMedianMM { dm.append(v) }; i += max(1, nF / 20) }
        let dist = dm.isEmpty ? 250.0 : NP.median(dm)
        let blur = PerFrame.blurPx(poses: tracker.records.map { $0.meta.poseArkit }, tSec: tracker.records.map { $0.meta.tSec },
                                   fx: tracker.records.map { $0.meta.K.0 }, exposureS: tracker.records.map { $0.raw?.exposureS }, distanceMM: dist)
        st.rec["blur_distance_mm"] = dist
        guard let c = FrameSelection.attentionPoint(poses: poses, idx: ok, n: (0, 0, 1), p0: (0, 0, 0)) else {
            return done("no_attention_point", "求不出关注点")
        }
        lap("blur_attention")
        let hPh: Double? = (hPhoneMM != nil && tCap >= (hPhoneAtS ?? 0)) ? hPhoneMM : nil
        st.rec["h_phone_mm"] = jv(hPh)
        // 全局几何（找桨、毂顶、桨高、保持、选帧、裁剪带、支撑物半径）
        let prov = GlobalGeometry.Providers(
            picks: { [unowned self] idx, m, cg in self.providerPicks(idx, m, cg) },
            heightMasks: { [unowned self] idx, r, h, mg in self.providerHeightMasks(idx, r, h, mg) },
            vision: { [unowned self] idx, r, h, mg, kind in self.providerVision(idx, r, h, mg, kind) })
        let g = geometry.run(ok: ok, poses: poses, frames: frames, blur: blur, centre: V3(c.0, c.1, c.2), hPhone: hPh, strict: strict, providers: prov)
        for (name, s) in g.timings { addTimer("geometry:" + name, s) }
        for (name, s) in g.providerSeconds { addTimer("geometry_provider:" + name, s) }
        lap("global_geometry")
        st.rec["metal_mb_after_geometry"] = Double(gpu.device.currentAllocatedSize) / 1e6
        if let L = g.located { st.rec["locate"] = ["n_frames": L.nFrames, "R_est_mm": L.REstMM, "centre_world": [L.centreWorld.x, L.centreWorld.y, L.centreWorld.z], "n_loc_idx": g.locIdx.count] }
        if g.stage == .noProp { return done("no_prop", "找不到桨") }
        var hrec: [String: Any] = ["h_cons": g.hCons, "h_top": jv(g.hub?.hTopMM), "n_depth": g.hub?.nDepth ?? 0, "hub_missing": g.hub?.nMissing ?? 0,
                                   "h_mask": jv(g.height?.hMM), "used": g.hSup, "best_cover": jv(g.height?.bestCover),
                                   "n_masks": g.height?.nMasks ?? 0, "n_idx_h": g.idxH.count]
        if let s = g.height?.skipped { hrec["skipped"] = s.rawValue }
        st.rec["height"] = hrec
        summary.heightMM = g.hSup
        if let h = g.hold {
            var r: [String: Any] = ["h_raw": h.hRaw, "held": h.held, "changed": h.changed]
            if let u = h.used { r["h_used"] = u.h }
            if let md = h.medianDiff { r["median_diff"] = ["h_mm": md.h, "along_mm": md.along, "lateral_mm": md.lateral, "dir_deg": md.dirDeg] }
            st.rec["hold"] = r
            summary.held = h.held && !h.changed
            summary.placeChanged = h.changed
        }
        if let info = g.selectInfo { st.rec["selection"] = ["n_selected": info.nSelected, "blur_limit_px": info.blurLimitPx, "azimuth_coverage_deg": info.azimuthCoverageDeg] }
        summary.nSelected = g.idx.count
        if let T = g.Ttw2 { st.rec["T_tw2"] = T.m }
        if g.stage == .tooFewViewsSelected { return done("too_few_views_selected", "选中的视角不到 12 个") }
        if g.stage == .visionUnavailable { return done("vision_unavailable", "Vision 不可用") }
        guard let crops = g.crops, let Ttw2 = g.Ttw2 else { return done("no_crops", "没有裁剪带") }
        var supCyl: SupportCylinder? = nil
        if let s = g.support, let r = s.radiusMM { supCyl = SupportCylinder(radiusMM: r, zTopMM: s.zTopMM, zBottomMM: s.zBottomMM) }
        st.rec["support_radius_mm"] = jv(supCyl?.radiusMM)
        summary.supportRadiusMM = supCyl?.radiusMM
        // 逐帧掩码：缺的或条件变了的帧
        let geom = ViewMaskGeometry(Twt: Ttw2.inverse(), roiPoly: crops.roiPoly, roiHeightMM: g.hHull, support: supCyl,
                                    visionPoly: crops.visionPoly, visionZLo: crops.visionZ.0, visionZHi: crops.visionZ.1)
        let inset = tracker.poseInset
        var need = [Int]()
        var ctxs = [Int: (PoseCtx, Int)]()
        for k in g.idx {
            let pc = poseCtx(poses[k]!)
            let vid = visCache["\(k)/band"]?.id ?? -1
            ctxs[k] = (pc, vid)
            if let e = viewCache[k], e.visionID == vid, within(e.ring, crops.ringW, params.tolMM), within(e.core, crops.coreW, params.tolMM),
               within(e.inset, inset, params.tolInsetMM), samePose(e.pose, pc) { continue }
            need.append(k)
            if let e = viewCache[k] {
                bump("views_recomputed")
                if !strict { counts["views_recomputed_ring_max_mm_x1000"] = max(counts["views_recomputed_ring_max_mm_x1000"] ?? 0, Int(1000 * maxDiff(e.ring, crops.ringW))) }
            }
        }
        lap("views_check")
        for (i, k) in need.enumerated() {
            images.prefetch(Array(need[(i + 1)..<min(need.count, i + 3)]))
            let t0 = Self.now()
            let (e, why) = autoreleasepool { computeView(k, geom: geom) }
            addTimer("views:frame", Self.secs(t0))
            let rev = (viewCache[k]?.revision ?? -1) + 1
            viewCache[k] = ViewEntry(ring: crops.ringW, core: crops.coreW, visionID: ctxs[k]!.1, inset: inset, pose: ctxs[k]!.0, entry: e,
                                     skipped: e == nil ? why : nil, revision: rev)
            bump("views_computed")
        }
        lap("views")
        st.rec["metal_mb_after_views"] = Double(gpu.device.currentAllocatedSize) / 1e6
        st.rec["views"] = ["n_selected": g.idx.count, "n_new_or_recomputed": need.count, "cache_size": viewCache.count] as [String: Any]
        summary.nNewViews = need.count
        let inputs = g.idx.compactMap { k -> ReconViewInput? in
            guard let v = viewCache[k], let e = v.entry else { return nil }
            return e.reconInput(K: Kl(k), Tcw: GMath.camFromWorld(poses[k]!), revision: v.revision)
        }
        summary.nViews = inputs.count
        if inputs.count < 12 { return done("too_few_views_after_masks", "逐帧掩码之后视角不到 12 个") }
        // 重解（步骤 5、6）与验收数
        let geo = ResolveGeometry(Ttw: Ttw2, Rcov: g.RCov, zMid: crops.zMid, halfLen: crops.halfLen, halfWid: crops.halfWid, hHull: g.hHull,
                                  support: supCyl, Rnom: RNominal)
        let tr = Self.now()
        let solved: (ResolveResult, ReconReport.Summary?)
        gpu.resetStats()
        do {
            // 视角（GPU 上的距离图，120 个约 2 GB）只在这个闭包里活着，出来就放掉
            solved = try autoreleasepool { () throws -> (ResolveResult, ReconReport.Summary?) in
                let (r, _, sm) = try resolver.solve(inputs, geometry: geo, pe0: pe0, uiuc: uiuc)
                return (r, sm)
            }
        } catch {
            st.lines.append("  重解出错：\(error)")
            return done("resolve_error", "重解出错")
        }
        addTimer("output:resolve", Self.secs(tr))
        for (name, s) in solved.0.timings { addTimer("resolve:" + name, s) }
        if params.checkResolveRepeat, let again = try? autoreleasepool(invoking: { () throws -> ResolveResult in
            try resolver.solve(inputs, geometry: geo, pe0: pe0, uiuc: uiuc).0 }) {
            let same = ReconReport.sectionsCSV(again.rows) == ReconReport.sectionsCSV(solved.0.rows) && again.Rmeasured == solved.0.Rmeasured
            st.rec["resolve_repeat_same"] = same
            bump(same ? "resolve_repeat_same" : "resolve_repeat_different")
            if !same { st.lines.append("  同一批输入再解一次，结果不同：直径 \(fmt2(solved.0.diameterIn)) / \(fmt2(again.diameterIn)) in") }
        }
        st.rec["resolve_metal_peak_mb"] = Double(gpu.peakAllocatedBytes) / 1e6
        st.rec["metal_mb_after_resolve"] = Double(gpu.device.currentAllocatedSize) / 1e6
        sampleMemory()
        let (res, sm) = solved
        var vrec = st.rec["views"] as! [String: Any]
        vrec["n_views"] = inputs.count
        vrec["n_after_filters"] = res.viewsAfterSpan.count
        st.rec["views"] = vrec
        if res.stage != .sections { return done(res.stage.rawValue, res.stage == .coarseHullEmpty ? "粗外形太少" : "筛选后视角不到 12 个") }
        summary.diameterIn = res.diameterIn
        if let s = sm {
            summary.cRUIUC = s.cRUIUC; summary.betaUIUC = s.betaUIUC; summary.cRPE0 = s.cRPE0; summary.betaPE0 = s.betaPE0
            summary.nReliable = s.nReliable; summary.nBand = s.nBand
            st.rec["summary"] = ["cR_uiuc": jv(s.cRUIUC), "beta_uiuc": jv(s.betaUIUC), "cR_pe0": jv(s.cRPE0),
                                 "beta_pe0": jv(s.betaPE0), "n_reliable": s.nReliable, "n_band": s.nBand,
                                 "diameter_in": jv(res.diameterIn), "n_views": inputs.count]
        }
        st.rec["frame"] = ["R_measured_mm": jv(res.Rmeasured), "diameter_in": jv(res.diameterIn), "hull_tol_px": res.hullTolPx,
                           "tip_views": jv(res.tips.map { [$0.nB, $0.nA] })]
        let compare = compareJSON(res: res, sm: sm, tCap: tCap, final: final, nSelected: g.idx.count, g: g, u: u)
        let s3d = Sections3DFile.object(res: res, model: model, tCapture: tCap, strict: strict, final: final, midPlaneXMM: crops.zMid,
                                        heightAboveTableMM: g.hSup, support: supCyl)
        lastGood = (res.rows, compare, s3d)
        if let o = outDir {
            let d = o.appendingPathComponent("outputs", isDirectory: true)
            try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            let tag = String(format: "t%04d%@", Int(tCap.rounded()), strict ? "_strict" : "")
            try? ReconReport.sectionsCSV(res.rows).write(to: d.appendingPathComponent("sections_\(tag).csv"), atomically: true, encoding: .utf8)
            Self.writeJSON(compare, to: d.appendingPathComponent("compare_\(tag).json"))
        }
        return done("sections", "已出截面")
    }

    func finishOutput(_ st: inout OutState, _ summary: inout OutputSummary, _ tOut: UInt64) -> OutputSummary {
        var delta = [String: Int]()
        for (k, v) in counts where v != (st.counts0[k] ?? 0) { delta[k] = v - (st.counts0[k] ?? 0) }
        st.rec["counts_delta"] = delta
        if params.clearCIContextCaches { segmenter.ci.clearCaches() }
        let secs = Self.secs(tOut)
        st.rec["output_seconds"] = secs
        sampleMemory()
        st.rec["resident_mb"] = Double(currentResidentBytes()) / 1e6
        st.rec["metal_mb"] = Double(gpu.device.currentAllocatedSize) / 1e6
        st.rec["log"] = st.lines
        summary.seconds = secs
        addTimer("output:total", secs)
        timeline.append(st.rec)
        summaries.append(summary)
        var line = String(format: "  输出 t=%6.1fs 帧 %d，%@：", summary.tCaptureS, summary.nFrames, summary.stage)
        if let v = summary.nViews { line += "视角 \(v)（新算 \(summary.nNewViews ?? 0)），" }
        if let h = summary.heightMM { line += String(format: "桨高 %.1f mm，", h) }
        if summary.held { line += "（位置保持）" } else if summary.placeChanged { line += "（位置换值）" }
        if let d = summary.diameterIn {
            line += String(format: "直径 %.3f in，c/R 对 UIUC %.2f%%、β %.2f°、可信 %d/%d 站，", d, 100 * (summary.cRUIUC ?? .nan),
                           summary.betaUIUC ?? .nan, summary.nReliable ?? 0, summary.nBand ?? 0)
        }
        line += String(format: "本次用时 %.1f s", secs)
        if strict { line += "（严格收尾）" }
        log(line)
        onOutput?(summary)
        return summary
    }

    // ------------------------------------------------------------ 写文件
    func compareJSON(res: ResolveResult, sm: ReconReport.Summary?, tCap: Double, final: Bool, nSelected: Int, g: GlobalGeometry.Output,
                     u: BoardPoseUpdate) -> [String: Any] {
        let (st, s) = ReconReport.buildCompare(res.rows, pe0: pe0, uiuc: uiuc)
        func nz<T>(_ x: T?) -> Any { jv(x) }
        func vs(_ name: String, _ ce: [Double], _ be: [Double]) -> [String: Any] {
            ["n_stations": ce.count, "cR_median_abs_relerr": ce.isEmpty ? NSNull() : NP.median(ce) as Any, "cR_max_abs_relerr": nz(ce.max()),
             "beta_median_abs_diff_deg": be.isEmpty ? NSNull() : NP.median(be) as Any, "beta_max_abs_diff_deg": nz(be.max()),
             "pass_cR": ce.isEmpty ? NSNull() : (NP.median(ce) <= ReconReport.lineCR) as Any,
             "pass_beta": be.isEmpty ? NSNull() : (NP.median(be) <= ReconReport.lineBeta) as Any]
        }
        let band = st.filter { ReconReport.band.0 - 1e-9 <= $0.rR && $0.rR <= ReconReport.band.1 + 1e-9 }
        let summary: [String: Any] = [
            "band": [ReconReport.band.0, ReconReport.band.1],
            "vs_uiuc": vs("uiuc", band.compactMap { $0.relerrUIUC.map(abs) }, band.compactMap { $0.diffUIUC.map(abs) }),
            "vs_pe0": vs("pe0", band.compactMap { $0.relerrPE0.map(abs) }, band.compactMap { $0.diffPE0.map(abs) }),
            "ab_quality": ["n_stations": s.nBand, "n_reliable_stations": s.nReliable, "unreliable_r_R": s.unreliable,
                           "cR_ab_median": nz(s.abCR), "beta_ab_median_deg": nz(s.abBeta), "beta_ab_max_deg": nz(s.abBetaMax)],
            "sil_unconverged": s.unconverged]
        let stations: [[String: Any]] = st.map { x in
            ["r_R": x.rR, "c_R_recon": nz(x.cR), "beta_recon": nz(x.beta), "c_R_A_sil": nz(x.cRA), "c_R_B_sil": nz(x.cRB),
             "beta_A_sil": nz(x.betaA), "beta_B_sil": nz(x.betaB), "ab_reliable": x.reliable,
             "c_R_uiuc": nz(x.cRUIUC), "beta_uiuc": nz(x.betaUIUC), "c_R_relerr_uiuc": nz(x.relerrUIUC), "beta_diff_uiuc": nz(x.diffUIUC),
             "c_R_pe0": nz(x.cRPE0), "beta_pe0": nz(x.betaPE0), "c_R_relerr_pe0": nz(x.relerrPE0), "beta_diff_pe0": nz(x.diffPE0)]
        }
        var meta: [String: Any] = ["writer": "PropScanCore IncrementalReconstructor（Swift，实时建模）", "prop_model": model, "mode": "tabletop",
                                   "primary": "silhouette", "n_frames": tracker.records.count, "n_frames_with_pose": nSelected,
                                   "n_frames_fused": res.viewsAfterSpan.count, "R_mm": nz(res.Rused), "R_measured_mm": nz(res.Rmeasured),
                                   "diameter_in": nz(res.diameterIn), "diameter_nominal_in": nz(RNominal.map { 2 * $0 / 25.4 }),
                                   "height_above_table_mm": g.hSup, "support_radius_mm": nz(g.support?.radiusMM),
                                   "support_radius_measured_mm": nz(g.support?.radiusMeasuredMM), "coarse_hull_tol_px": res.hullTolPx,
                                   "tilt_about_span_deg": nz(res.tiltDeg), "ref_pe0": nz(pe0Path), "ref_uiuc": nz(uiucPath),
                                   "vision_input": params.visionViaJPEG ? "memory_jpeg" : "pixels",
                                   "board_poses": ["n_board": u.solved.count, "n_arkit_bridged": u.nBridged, "max_rms_px": u.maxRmsPx,
                                                   "marker_edge_inset_mm": u.insetMM, "marker_edge_inset_raw_mm": u.insetRawMM],
                                   "incremental": ["t_capture_s": tCap, "strict": strict, "final": final]]
        if let t = res.tips {
            // height_mm 是求叶尖用的高度（改法 V8 下是抛物线顶点）；height_grid_mm 与 height_candidates 与原型 alignment.json 的 tips 同名
            meta["tips"] = ["n_views": [t.nB, t.nA], "height_mm": t.heightMM, "spread_mm": nz(t.spreadMM),
                            "height_rule": t.rule.rawValue, "height_grid_mm": t.heightGridMM,
                            "height_candidates": t.candidates.map { [$0.heightMM, Double($0.nA), Double($0.nB)] }]
        }
        if let T = res.Tpw { meta["T_prop_from_world"] = T.m }
        return ["summary": summary, "stations": stations, "meta": meta]
    }

    /// 不是有限数的 Double（NaN、inf）换成 null，JSON 才写得出来
    public static func jsonSafe(_ x: Any) -> Any {
        switch x {
        case let d as Double: return d.isFinite ? d : NSNull()
        case let f as Float: return f.isFinite ? Double(f) : NSNull()
        case let a as [Any]: return a.map { jsonSafe($0) }
        case let m as [String: Any]: return m.mapValues { jsonSafe($0) }
        default: return x
        }
    }

    static func writeJSON(_ obj0: Any, to url: URL) {
        let obj = jsonSafe(obj0)
        guard JSONSerialization.isValidJSONObject(obj),
              let d = try? JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys]) else { return }
        try? d.write(to: url)
    }

    func writeFinal(_ sub: String) {
        guard let o = outDir, let g = lastGood else { return }
        let d = o.appendingPathComponent(sub, isDirectory: true)
        try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        try? ReconReport.sectionsCSV(g.rows).write(to: d.appendingPathComponent("sections.csv"), atomically: true, encoding: .utf8)
        Self.writeJSON(g.compare, to: d.appendingPathComponent("compare.json"))
        // 2026-10-11：另写各站各叶弦线两端点的三维坐标（三维预览用），不改上面两个文件
        Self.writeJSON(g.s3d, to: d.appendingPathComponent(Sections3DFile.fileName))
    }

    /// timeline.jsonl 与 timing.json（结束时写；中途调用也可以）
    public func writeRecords() {
        guard let o = outDir else { return }
        var text = ""
        for r0 in timeline {
            let r = Self.jsonSafe(r0)
            if JSONSerialization.isValidJSONObject(r), let d = try? JSONSerialization.data(withJSONObject: r, options: [.sortedKeys]) {
                text += String(decoding: d, as: UTF8.self) + "\n"
            }
        }
        try? text.write(to: o.appendingPathComponent("timeline.jsonl"), atomically: true, encoding: .utf8)
        Self.writeJSON(["timers": timerSummary(), "counts": counts, "peak_resident_mb": Double(peakResidentBytes) / 1e6,
                        "peak_metal_mb": Double(peakMetalBytes) / 1e6, "board_mask_gpu_mb": Double(masker.gpuAllocatedBytes) / 1e6,
                        "hub_store": ["arrived": geometry.hubStore.stats.nArrived, "patch": geometry.hubStore.stats.nStoredPatch,
                                      "full": geometry.hubStore.stats.nStoredFull, "bytes": geometry.hubStore.stats.bytes],
                        "images_decoded": images.nDecoded, "image_decode_s": images.decodeSeconds,
                        "params": ["every_sec": params.everySec, "vision_via_jpeg": params.visionViaJPEG, "height_search_threads": params.heightSearchThreads]],
                       to: o.appendingPathComponent("timing.json"))
    }

    public func timerSummary() -> [String: [String: Double]] {
        var out = [String: [String: Double]]()
        for (k, v0) in timers where !v0.isEmpty {
            let v = v0.sorted()
            func q(_ p: Double) -> Double { v[min(v.count - 1, Int((p * Double(v.count - 1)).rounded()))] }
            out[k] = ["n": Double(v.count), "median_ms": 1000 * q(0.5), "p95_ms": 1000 * q(0.95), "max_ms": 1000 * v.last!,
                      "mean_ms": 1000 * v.reduce(0, +) / Double(v.count), "total_s": v.reduce(0, +)]
        }
        return out
    }

    func currentResidentBytes() -> Int {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count) }
        }
        return kr == KERN_SUCCESS ? Int(info.resident_size) : 0
    }

    public func sampleMemory() {
        var info = mach_task_basic_info()
        var count = mach_msg_type_number_t(MemoryLayout<mach_task_basic_info>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { task_info(mach_task_self_, task_flavor_t(MACH_TASK_BASIC_INFO), $0, &count) }
        }
        if kr == KERN_SUCCESS { peakResidentBytes = max(peakResidentBytes, Int(info.resident_size_max)) }
        peakMetalBytes = max(peakMetalBytes, gpu.device.currentAllocatedSize, gpu.peakAllocatedBytes)
    }
}
