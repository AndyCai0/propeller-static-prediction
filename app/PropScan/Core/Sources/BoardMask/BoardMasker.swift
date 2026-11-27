import Foundation
import Metal

// 板判据掩码（移植清单第 10、13、14 项；2026-09-25，第二阶段第三批 B）。
// 对应 pipeline/propscan/board_mask_gpu.py 的 occlusion_mask_gpu（宿主一侧的逻辑：改正场、区域图、裁剪或缩小、检出标记的多边形、
// 中位数与阈值、暗区分档亮度、颜色差参数、桌面判据、图案判据参数）与 board_mask.BoardMasker.__call__。
// 逐像素的部分在 GPU 上（BoardMaskGPU.swift + kernels_boardmask.metal，调度与 Python 的常驻服务相同）。
//
// 三种用法（与流水线相同的参数；roi、rect、table_roi、outside_mask 由调用方按几何给出）：
//   10 选中视角的完整板判据掩码：scale 1，pattern .gate，outsideMask 为 Vision 掩码（没分出来时 nil）
//   13 找桨：scale 0.25，pattern .only，tableROI 全零（外形以外不算）
//   14 求桨高：scale 1，pattern .only，tableROI 全零，roi 全一
// 调用方式见 BoardMasker.mask(…)；只在一个串行队列上用（内部的 Metal 缓冲与命令队列不是线程安全的）。

/// 输入彩色帧：8 位 BGR（3 通道，cv2.imread 的顺序）或 BGRA（4 通道，只用前三个），行优先，行宽 rowBytes。
public struct BoardMaskImage {
    public let base: UnsafePointer<UInt8>
    public let width: Int, height: Int, rowBytes: Int, channels: Int
    public init(base: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int, channels: Int) {
        self.base = base; self.width = width; self.height = height; self.rowBytes = rowBytes; self.channels = channels
    }
}

/// 屏幕以内的判据（board_mask.occlusion_mask 的 pattern）。
public enum BoardMaskPattern: String {
    case gate, only, off
}

/// 一次调用的记录（board_mask 的 info；Python 里四舍五入到 0.1 的字段这里给原值）。
public struct BoardMaskInfo {
    public var correction: BoardCorrection?
    public var reachPx: [Double] = []                  // 三档允许的对准误差（原图像素，已乘放大系数）
    public var colours: [Int: [Float]] = [:]           // 颜色模型四类（0 bezel、1 screen_background、2 board_white、3 marker_black）的 BGR 中位数
    public var darkProfileGray: [Int: [Float]] = [:]   // 0 bezel、3 marker_black：12 档的灰度
    public var screenBackgroundFromSetting: Double?
    public var threshold: Double = 0
    public var thresholdDark: Double = 35
    public var tableMethod: String?                    // "external_mask"、"saturation"、"chroma"
    public var tableSkipped: String?
    public var tableUnknown = false
    public var tableSTable: Double?, tableSObj: Double?, tableThreshold: Double?
    public var tableRG: [Double]?
    public var tableSaturationFailed: String?
    public var tableSaturationFailedSet = false
    public var patternCellPx: Double?
    public var patternWindowPx: Int?
    public var nHidden: Int?, nColour: Int?
    public var regionPx = 0
}

/// 一次调用的结果：rect 大小（w × h，行优先）的遮挡物掩码与"不知道"区域（0/1）。
public struct BoardMaskResult {
    public var width: Int, height: Int
    public var mask: [UInt8]
    public var unknown: [UInt8]
    public var maskSum: Int
    public var info: BoardMaskInfo
    /// 分项用时（毫秒）：render（改正场与区域图）、crop（裁剪或缩小）、inputs（写输入）、gpu_A、logic、gpu_A2、gpu_B、table_split、gpu_C、read、total；
    /// gpu_ms_* 是命令缓冲在 GPU 上的时间
    public var timing: [String: Double]
    /// 调试：区域图（h × w）
    public var labels: [UInt8]?
}

public final class BoardMasker {
    public static let reachPx: (Double, Double, Double) = (3.0, 6.0, 10.0)
    public static let thrDark = 35.0
    /// board_mask_gpu.GAUSS_K：sigma 0.7、5 抽头 2 53 146 53 2（OpenCV 4.11 的定点结果反求）
    static let gaussK: [UInt32] = [2, 53, 146]

    public let scene: BoardMaskScene
    public private(set) var insetMM: Double
    let gpu: BoardMaskGPU
    /// GPU 上的定点高斯模糊与本机 OpenCV 的 GaussianBlur(σ 0.7) 逐位相同（建对象时核对一次；不同就改用 OpenCV 在 CPU 上模糊）
    public let gpuBlurMatchesOpenCV: Bool
    public var libraryCompileSeconds: Double { gpu.libraryCompileSeconds }
    /// GPU 缓冲已分配的字节数
    public var gpuAllocatedBytes: Int { gpu.allocatedBytes }

    public init(scene: BoardMaskScene, insetMM: Double = 0, library: ReconGPU.LibrarySource = .bundle, device: MTLDevice? = nil) throws {
        self.scene = scene
        self.insetMM = insetMM
        gpu = try BoardMaskGPU(library: library, device: device)
        gpuBlurMatchesOpenCV = Self.checkBlur()
    }

    /// 向内偏差变了（BoardPoseTracker 换了偏差）时调用；与原型重建 BoardMasker 相同。
    public func setInset(_ mm: Double) { insetMM = mm }

    /// 预先按 pixels 个像素（rect 的面积）分配 GPU 缓冲，免得第一次大裁剪时再分配（每像素约 76 字节）。
    public func reserve(pixels: Int) throws { try gpu.reserve(pixels) }

    // ------------------------------------------------------------ board_mask.BoardMasker.__call__
    /// 由帧的相机到板位姿（米，4×4 行优先，board 模式下的 pose_arkit）求 T_cam_from_board（mm）：平移乘 1000 后求逆（numpy.linalg.inv）。
    public static func camFromBoard(poseCamToBoardMetres W: [Double]) -> [Double]? {
        var m = W
        m[3] *= 1000; m[7] *= 1000; m[11] *= 1000
        return invert4(m)
    }

    /// BoardMasker(ctx, roi_s)：rect = offset 起 roi 的大小；掩码像素少于 50 时返回 nil（skipped = no_occluder_on_board）。
    /// 返回 (结果，是否算作有遮挡物)。结果里的 unknown 即 Python 的 info["_unknown"]。
    public func callAsMasker(image: BoardMaskImage, T_cb: [Double], K: [Double], scale: Double, detect: BoardDetection?, roi: [UInt8],
                             roiSize: (w: Int, h: Int), offset: (Int, Int), tableROI: [UInt8]? = nil, outsideMask: [UInt8]? = nil,
                             pattern: BoardMaskPattern = .gate, wantLabels: Bool = false) throws -> (BoardMaskResult, Bool) {
        let rect = (offset.0, offset.1, offset.0 + roiSize.w, offset.1 + roiSize.h)
        let r = try mask(image: image, T_cb: T_cb, K: K, scale: scale, detect: detect, roi: roi, rect: rect, tableROI: tableROI,
                         outsideMask: outsideMask, pattern: pattern, wantLabels: wantLabels)
        return (r, r.maskSum >= 50)
    }

    // ------------------------------------------------------------ 流水线的三种用法（参数与 tabletop.py 的调用处相同）
    /// 13 找桨（tabletop.prop_picks 的板判据分支）：四分之一分辨率的整幅画面，外形以外不算（table_roi 全零），只用图案判据。
    /// roi：缩小后整幅（round(w/4) × round(h/4)）的 0/1，即搜索圈投到画面里的多边形。
    public func pickMask(image: BoardMaskImage, T_cb: [Double], K: [Double], detect: BoardDetection?, roi: [UInt8]) throws -> (BoardMaskResult, Bool) {
        let ws = Int((Double(image.width) * 0.25).rounded(.toNearestOrEven)), hs = Int((Double(image.height) * 0.25).rounded(.toNearestOrEven))
        return try callAsMasker(image: image, T_cb: T_cb, K: K, scale: 0.25, detect: detect, roi: roi, roiSize: (ws, hs), offset: (0, 0),
                                tableROI: [UInt8](repeating: 0, count: ws * hs), pattern: .only)
    }

    /// 14 求桨高（tabletop._board_masks）：全分辨率，rect 为范围的外接矩形加边距（调用方算好），roi 全一，table_roi 全零，只用图案判据。
    public func heightMask(image: BoardMaskImage, T_cb: [Double], K: [Double], detect: BoardDetection?,
                           rect: (x0: Int, y0: Int, x1: Int, y1: Int)) throws -> (BoardMaskResult, Bool) {
        let w = rect.x1 - rect.x0, h = rect.y1 - rect.y0
        return try callAsMasker(image: image, T_cb: T_cb, K: K, scale: 1.0, detect: detect, roi: [UInt8](repeating: 1, count: w * h),
                                roiSize: (w, h), offset: (rect.x0, rect.y0), tableROI: [UInt8](repeating: 0, count: w * h), pattern: .only)
    }

    /// 10 选中视角（tabletop.colour_views 的 Vision 分支）：全分辨率，rect 为范围多边形的外接矩形（offset = 左上角，roi 为矩形里的 0/1），
    /// vision 为 Vision 掩码在这个矩形里的部分、已与 roi 相与（Vision 没分出来时 nil，此时外形以外按桌面颜色判据）；图案判据作门限。
    public func viewMask(image: BoardMaskImage, T_cb: [Double], K: [Double], detect: BoardDetection?, roi: [UInt8],
                         roiSize: (w: Int, h: Int), offset: (Int, Int), vision: [UInt8]?) throws -> (BoardMaskResult, Bool) {
        try callAsMasker(image: image, T_cb: T_cb, K: K, scale: 1.0, detect: detect, roi: roi, roiSize: roiSize, offset: offset,
                         outsideMask: vision, pattern: .gate)
    }

    // ------------------------------------------------------------ board_mask_gpu.occlusion_mask_gpu
    /// image：原图（全分辨率）。T_cb：T_cam_from_board（mm，4×4 行优先）。K：fx fy cx cy（原图）。
    /// detect：本帧检出的标记（原图像素）；少于 8 个时不用。roi、tableROI、outsideMask：rect 大小的 0/1（nil 表示没有）。
    /// rect：缩放后坐标里的 (x0, y0, x1, y1)；nil 为缩放后整图。
    public func mask(image: BoardMaskImage, T_cb: [Double], K: [Double], scale: Double = 1.0, detect: BoardDetection?,
                     roi: [UInt8]?, rect rectIn: (Int, Int, Int, Int)?, tableROI: [UInt8]? = nil, outsideMask: [UInt8]? = nil,
                     pattern: BoardMaskPattern = .gate, wantLabels: Bool = false, debug: Bool = false) throws -> BoardMaskResult {
        // Metal 的命令缓冲是自动释放的对象：每次调用放在自己的 autoreleasepool 里，长时间运行的队列上不积累
        try autoreleasepool {
            try maskImpl(image: image, T_cb: T_cb, K: K, scale: scale, detect: detect, roi: roi, rect: rectIn, tableROI: tableROI,
                         outsideMask: outsideMask, pattern: pattern, wantLabels: wantLabels, debug: debug)
        }
    }

    private func maskImpl(image: BoardMaskImage, T_cb: [Double], K: [Double], scale: Double, detect: BoardDetection?,
                          roi: [UInt8]?, rect rectIn: (Int, Int, Int, Int)?, tableROI: [UInt8]?, outsideMask: [UInt8]?,
                          pattern: BoardMaskPattern, wantLabels: Bool, debug: Bool) throws -> BoardMaskResult {
        var tm: [String: Double] = [:]
        let tStart = DispatchTime.now().uptimeNanoseconds
        var t = tStart
        func lap(_ name: String) {
            let now = DispatchTime.now().uptimeNanoseconds
            tm[name, default: 0] += Double(now - t) / 1e6
            t = now
        }
        func rnd(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }
        let h0 = image.height, w0 = image.width
        let W = rnd(Double(w0) * scale), H = rnd(Double(h0) * scale)
        let (x0, y0, x1, y1) = rectIn ?? (0, 0, W, H)
        var det = detect
        if let d = det, d.ids.count < 8 { det = nil }
        var info = BoardMaskInfo()
        var corr: BoardCorrection? = nil
        if let d = det { corr = scene.correction(d, T: T_cb, K: K, insetMM: insetMM) }
        info.correction = corr
        let lab = try scene.labelImage(T: T_cb, K: K, size: (w0, h0), scale: scale, corr: corr, rect: (x0, y0, x1, y1))
        let w = x1 - x0, h = y1 - y0
        let n = w * h
        for (name, a) in [("roi", roi), ("table_roi", tableROI), ("outside_mask", outsideMask)] {
            if let a = a, a.count != n { throw BoardMaskError("\(name) 的大小 \(a.count) 与 rect \(w)×\(h) 不符") }
        }
        lap("render")
        try gpu.reserve(n)
        // 裁剪（scale 1）或缩小（INTER_AREA）到 raw（BGR）
        let raw = gpu.sharedPtr("raw")
        if scale == 1.0 {
            guard x0 >= 0, y0 >= 0, x1 <= w0, y1 <= h0 else { throw BoardMaskError("rect \(rectIn.map { "\($0)" } ?? "") 超出图像") }
            for r in 0..<h {
                let src = image.base + (y0 + r) * image.rowBytes + x0 * image.channels
                let dst = raw + r * w * 3
                if image.channels == 3 { memcpy(dst, src, w * 3) } else {
                    for c in 0..<w { dst[3 * c] = src[c * image.channels]; dst[3 * c + 1] = src[c * image.channels + 1]; dst[3 * c + 2] = src[c * image.channels + 2] }
                }
            }
        } else {
            let X0 = Int((Double(x0) / scale).rounded(.down)), Y0 = Int((Double(y0) / scale).rounded(.down))
            let X1 = min(w0, Int((Double(x1) / scale).rounded(.up))), Y1 = min(h0, Int((Double(y1) / scale).rounded(.up)))
            guard X0 >= 0, Y0 >= 0, X1 > X0, Y1 > Y0 else { throw BoardMaskError("缩小的范围为空") }
            var src3: [UInt8]? = nil
            var sp = image.base + Y0 * image.rowBytes + X0 * image.channels
            var srb = image.rowBytes
            if image.channels != 3 {
                var c3 = [UInt8](repeating: 0, count: (X1 - X0) * (Y1 - Y0) * 3)
                for r in 0..<(Y1 - Y0) {
                    let s = image.base + (Y0 + r) * image.rowBytes + X0 * image.channels
                    for c in 0..<(X1 - X0) { for k in 0..<3 { c3[(r * (X1 - X0) + c) * 3 + k] = s[c * image.channels + k] } }
                }
                src3 = c3
                srb = (X1 - X0) * 3
            }
            let rc: Int32
            if let c3 = src3 {
                rc = c3.withUnsafeBufferPointer { ps_bm_resize_area_u8($0.baseAddress!, Int32(X1 - X0), Int32(Y1 - Y0), srb, 3, raw, Int32(w), Int32(h)) }
            } else {
                rc = ps_bm_resize_area_u8(sp, Int32(X1 - X0), Int32(Y1 - Y0), srb, 3, raw, Int32(w), Int32(h))
            }
            sp = image.base
            guard rc == 0 else { throw BoardMaskError("缩小失败") }
        }
        if !gpuBlurMatchesOpenCV {
            guard ps_bm_gaussian_u8(raw, Int32(w), Int32(h), w * 3, 3, 0.7, gpu.sharedPtr("f")) == 0 else { throw BoardMaskError("模糊失败") }
        }
        lap("crop")
        let grow = max(1.0, corr != nil ? corr!.rmsAfterPx / 1.5 : 2.0)
        let reach = [Self.reachPx.0, Self.reachPx.1, Self.reachPx.2]
        info.reachPx = reach.map { ($0 * grow * 10).rounded(.toNearestOrEven) / 10 }
        let radii = reach.map { max(1, rnd($0 * grow * scale)) }
        let zk = try Self.se(radii)
        let erR = 2 * radii[0] + 1                        // er：边长 2·(2r0+1)+1 的椭圆
        let er = try Self.se([erR])
        let k0 = try Self.se([radii[0]])
        memcpy(gpu.sharedPtr("lab"), lab, n)
        let hasClean = det != nil && !(det!.ids.isEmpty)
        if let d = det, hasClean {
            let cl = gpu.sharedPtr("clean")
            memset(cl, 0, n)
            for mi in 0..<d.ids.count {
                var q = [Int32](repeating: 0, count: 8)
                for j in 0..<4 {
                    q[2 * j] = Int32((((d.corners[mi * 8 + 2 * j] + 0.5) * scale - 0.5) - Double(x0)).rounded(.toNearestOrEven))
                    q[2 * j + 1] = Int32((((d.corners[mi * 8 + 2 * j + 1] + 0.5) * scale - 0.5) - Double(y0)).rounded(.toNearestOrEven))
                }
                guard ps_bm_fill_convex(cl, Int32(w), Int32(h), q, 4, 1) == 0 else { throw BoardMaskError("标记多边形填充失败") }
            }
        }
        func put(_ a: [UInt8]?, _ slot: String) {
            guard let a = a else { return }
            let p = gpu.sharedPtr(slot)
            for i in 0..<n { p[i] = a[i] > 0 ? 1 : 0 }
        }
        put(roi, "roi"); put(tableROI, "troi"); put(outsideMask, "ext")
        lap("inputs")
        let sc = Float(scale)
        let lim3 = UInt32(((500.0 * scale + 2.0) * 65536.0).rounded(.up))
        let lim5 = UInt32(((60.0 * scale + 2.0) * 65536.0).rounded(.up))
        let pa = BoardMaskGPU.ParamsA(w: w, h: h, useROI: roi != nil, hasClean: hasClean, zk: zk, er: er, k0: k0,
                                      gaussK: gpuBlurMatchesOpenCV ? Self.gaussK : [], hasDetect: hasClean,
                                      dtInt: [Self.DT3.0, Self.DT3.1, lim3, Self.DT5.0, Self.DT5.1, Self.DT5.2, lim5], dtF: [sc, 150.0, 500.0])
        let tA = try gpu.opA(pa)
        lap("gpu_A")
        // 颜色中位数、暗区分档亮度
        let hist = gpu.shared_hist()
        var cnt = [Int](repeating: 0, count: 4)
        for ci in 0..<4 {
            var k = 0
            for v in 0..<256 { k += Int(hist[ci * 768 + v]) }
            cnt[ci] = k
            if k >= 200 { info.colours[ci] = (0..<3).map { j in Self.histMedian(hist + ci * 768 + j * 256, k) } }
        }
        lap("logic")
        var tA2 = BoardMaskGPU.Timing()
        var noise: [Double] = []
        var expected: [Int: [[Float]]] = [:]          // ci → 12 × 3
        if !info.colours.isEmpty {
            var med2 = [Int32](repeating: 0, count: 12)
            var present: UInt32 = 0
            for (ci, col) in info.colours {
                for j in 0..<3 { med2[ci * 3 + j] = Int32((2 * Double(col[j])).rounded(.toNearestOrEven)) }
                present |= 1 << UInt32(ci)
            }
            tA2 = try gpu.opA2(med2: med2, present: present)
            lap("gpu_A2")
        }
        let hn = hist + BoardMaskGPU.HIST_COLOUR + BoardMaskGPU.HIST_PROFILE
        let hp = hist + BoardMaskGPU.HIST_COLOUR
        for ci in 0..<4 {                                // MEMBERS_ORDER：BEZEL、SCREEN_BG、WHITE、BLACK
            if info.colours[ci] != nil { noise.append(Self.noiseMedian(hn + ci * 2002, cnt[ci])) }
            if (ci == 3 || ci == 0), info.colours[ci] != nil {
                let kk = ci == 3 ? 0 : 1
                var prof = [[Float]](repeating: [.nan, .nan, .nan], count: 12)
                for b in 0..<12 {
                    var nb = 0
                    for v in 0..<256 { nb += Int(hp[((kk * 3 + 0) * 12 + b) * 256 + v]) }
                    if nb >= 30 { prof[b] = (0..<3).map { j in Self.histMedian(hp + ((kk * 3 + j) * 12 + b) * 256, nb) } }
                }
                let okIdx = (0..<12).filter { prof[$0][0].isFinite }
                if okIdx.count >= 2 {
                    for j in 0..<3 {
                        let xp = okIdx.map { Double($0) }, fp = okIdx.map { Double(prof[$0][j]) }
                        for x in 0..<12 { prof[x][j] = Float(Self.interp(Double(x), xp, fp)) }
                    }
                    expected[ci] = prof
                }
            }
        }
        for (ci, prof) in expected {
            // v.mean(axis=1)（float32）
            info.darkProfileGray[ci] = prof.map { (($0[0] + $0[1]) + $0[2]) / 3 }
        }
        if info.colours[1] == nil, let wc = info.colours[2], let bc = info.colours[3] {
            let a = Float(scene.backgroundGray / 255.0)
            info.colours[1] = (0..<3).map { bc[$0] + a * (wc[$0] - bc[$0]) }
            info.screenBackgroundFromSetting = scene.backgroundGray
        }
        let thr = min(max(6.0 * (noise.min() ?? 6.0), 30.0), 60.0)
        info.threshold = thr
        info.thresholdDark = Self.thrDark
        // 颜色差的参数（float32）
        var F = [Float](repeating: 0, count: 106)
        var present: UInt32 = 0, hasprof: UInt32 = 0
        for (ci, col) in info.colours {
            present |= 1 << UInt32(ci)
            F[ci * 3] = col[0]; F[ci * 3 + 1] = col[1]; F[ci * 3 + 2] = col[2]
            if ci == 3 || ci == 0 {
                if let e = expected[ci] {
                    hasprof |= 1 << UInt32(ci)
                    for b in 0..<12 { F[12 + ci * 12 + b] = ((e[b][0] + e[b][1]) + e[b][2]) / 3 }
                } else {
                    F[60 + ci] = Self.meanF3(col)
                }
            }
        }
        F[64] = Float(thr)
        F[65] = Float(Self.thrDark)
        var segA = [UInt32](repeating: 0, count: 5), segB = [UInt32](repeating: 0, count: 5)
        var nseg = 0
        for (a, b) in Self.adjacentCI {
            guard let ca = info.colours[a], let cb = info.colours[b] else { continue }
            let ab = (0..<3).map { cb[$0] - ca[$0] }
            let L = (ab[0] * ab[0] + ab[1] * ab[1]) + ab[2] * ab[2]
            let base = 66 + nseg * 8
            F[base] = ca[0]; F[base + 1] = ca[1]; F[base + 2] = ca[2]
            F[base + 3] = ab[0]; F[base + 4] = ab[1]; F[base + 5] = ab[2]
            F[base + 6] = L
            F[base + 7] = Double(L) < 1e-6 ? 1 : 0
            segA[nseg] = UInt32(a); segB[nseg] = UInt32(b)
            nseg += 1
        }
        let P: [UInt32] = [0, present, hasprof, UInt32(nseg)] + segA + segB + [roi != nil ? 1 : 0]
        lap("logic")
        let (tB, regionPx) = try gpu.opB(P: P, F: F, debug: debug)
        info.regionPx = regionPx
        lap("gpu_B")
        // 桌面判据
        var tmode: UInt32 = 0, unknownAll: UInt32 = 0
        if outsideMask != nil {
            tmode = 1
            info.tableMethod = "external_mask"
        } else if regionPx >= 2000 {
            // table_roi 全零时桌面物体一律不算（GPU 端 troi 为零即去掉），掩码内容用不到，只要成败
            let needMask = !(tableROI.map { !$0.contains { $0 != 0 } } ?? false)
            let ts = TableSplit.split(sub: UnsafePointer(raw), w: w, h: h, region: UnsafePointer(gpu.sharedPtr("region")), needMask: needMask)
            info.tableMethod = ts.method
            info.tableSkipped = ts.skipped
            info.tableSTable = ts.sTable; info.tableSObj = ts.sObj; info.tableThreshold = ts.threshold; info.tableRG = ts.tableRG
            info.tableSaturationFailed = ts.saturationFailed; info.tableSaturationFailedSet = ts.saturationFailedSet
            if let m = ts.mask {
                if needMask { memcpy(gpu.sharedPtr("tobj"), m, n) }
                tmode = 2
            } else if ts.skipped != "no_object_by_chroma" {
                unknownAll = 1
                info.tableUnknown = true
            }
        } else {
            info.tableSkipped = "too_few_table_pixels"
        }
        lap("table_split")
        let pmode: UInt32 = pattern == .off ? 0 : (pattern == .only ? 1 : 2)
        var q = BoardMaskGPU.ParamsC(pmode: pmode, tmode: tmode, usetroi: tableROI != nil ? 1 : 0, extmode: outsideMask != nil ? 1 : 0,
                                     unknownAll: unknownAll, halfWin: 0, lnF: [0, 1], cF: [0, 0],
                                     gate: try Self.se([1]), close: try Self.se([max(2, rnd(2 * Self.reachPx.0 * scale))]), open: try Self.se([1]))
        if pattern != .off {
            let cellMM = scene.markerMM / Double(scene.cellsPerMarker)
            let zBoard = T_cb[11]                          // (T_cb @ [0, 0, 0, 1])[2]
            let cellPx = cellMM * K[0] * scale / max(zBoard, 1.0)
            let win = max(3, rnd(1.5 * cellPx) | 1)
            var lw = 220.0, lb = 20.0
            if let wc = info.colours[2], let bc = info.colours[3] { lw = Double(Self.meanF3(wc)); lb = Double(Self.meanF3(bc)) }
            let c_ = 1.0 / Double(win * win)
            let cHi = Float(c_)
            q.halfWin = UInt32(win / 2)
            q.lnF = [Float(lb), Float(max(lw - lb, 40.0))]
            q.cF = [cHi, Float(c_ - Double(cHi))]
            if pattern != .only { q.gate = try Self.se([max(1, rnd(1.5 * cellPx))]) }
            info.patternCellPx = cellPx
            info.patternWindowPx = win
        }
        lap("logic")
        let (tC, nHidden, nColour, mSum) = try gpu.opC(q)
        if pattern != .off { info.nHidden = nHidden; info.nColour = nColour }
        lap("gpu_C")
        let m = Array(UnsafeBufferPointer(start: gpu.sharedPtr("m"), count: n))
        let unk = Array(UnsafeBufferPointer(start: gpu.sharedPtr("unk"), count: n))
        lap("read")
        tm["gpu_ms_A"] = tA.gpuMs; tm["gpu_ms_A2"] = tA2.gpuMs; tm["gpu_ms_B"] = tB.gpuMs; tm["gpu_ms_C"] = tC.gpuMs
        tm["gpu_ms"] = tA.gpuMs + tA2.gpuMs + tB.gpuMs + tC.gpuMs
        tm["total"] = Double(DispatchTime.now().uptimeNanoseconds - tStart) / 1e6
        return BoardMaskResult(width: w, height: h, mask: m, unknown: unk, maskSum: mSum, info: info, timing: tm, labels: wantLabels ? lab : nil)
    }

    // ------------------------------------------------------------ 小工具（board_mask_gpu.py 的同名函数）
    /// _fix16：cvRound(float32(x) · 65536)
    static func fix16(_ x: Double) -> UInt32 { UInt32((Float(x) * Float(65536.0)).rounded(.toNearestOrEven)) }
    static let DT3 = (fix16(0.955), fix16(1.3693))
    static let DT5 = (fix16(1.0), fix16(1.4), fix16(2.1969))
    /// ADJACENT 按颜色模型编号（BEZEL 0、SCREEN_BG 1、WHITE 2、BLACK 3）
    static let adjacentCI: [(Int, Int)] = [(2, 3), (2, 1), (1, 0), (2, 0), (3, 0)]

    /// _se：椭圆结构元（cv2.getStructuringElement）→ 逐行半宽表
    static func se(_ radii: [Int]) throws -> BMStructElem {
        var r = [UInt32](), off = [UInt32](), tab = [Int32]()
        for rr in radii {
            let k = 2 * rr + 1
            var e = [UInt8](repeating: 0, count: k * k)
            guard ps_bm_ellipse(Int32(rr), &e) == 0 else { throw BoardMaskError("结构元失败") }
            r.append(UInt32(rr))
            off.append(UInt32(tab.count))
            for j in 0..<k {
                let row = e[(j * k)..<(j * k + k)]
                guard let first = row.firstIndex(where: { $0 != 0 }) else { tab.append(-1); continue }
                let f = first - j * k
                let last = row.lastIndex(where: { $0 != 0 })! - j * k
                let hw = rr - f
                guard last == rr + hw, row.filter({ $0 != 0 }).count == 2 * hw + 1 else { throw BoardMaskError("结构元不对称") }
                tab.append(Int32(hw))
            }
        }
        return BMStructElem(r: r, off: off, tab: tab)
    }

    /// _hist_median：256 格直方图的中位数（与 np.median 对 float32 数组相同）
    static func histMedian(_ h: UnsafePointer<UInt32>, _ n: Int) -> Float {
        func search(_ v: Int) -> Int {          // np.searchsorted(cumsum, v)：第一个 cumsum ≥ v 的下标
            var cs = 0
            for i in 0..<256 { cs += Int(h[i]); if cs >= v { return i } }
            return 256
        }
        if n % 2 == 1 { return Float(search(n / 2 + 1)) }
        let a = Float(search(n / 2)), b = Float(search(n / 2 + 1))
        return Float(Double(a + b) / 2)
    }

    /// _noise_median：各像素到中位色距离的中位数；落在截断格返回 1e9
    static func noiseMedian(_ h: UnsafePointer<UInt32>, _ n: Int) -> Double {
        func val(_ pos: Int) -> Float? {
            var cs = 0, q = 2002
            for i in 0..<2002 { cs += Int(h[i]); if cs >= pos + 1 { q = i; break } }
            return q >= 2001 ? nil : (Float(q) / Float(4)).squareRoot()
        }
        if n % 2 == 1 { return val(n / 2).map { Double($0) } ?? 1e9 }
        guard let a = val(n / 2 - 1), let b = val(n / 2) else { return 1e9 }
        return Double(Float(Double(a + b) / 2))
    }

    /// float(np.mean(三个 float32))：float32 求和，再按 float64 除以 3 后转回 float32
    static func meanF3(_ c: [Float]) -> Float { Float(Double((c[0] + c[1]) + c[2]) / 3.0) }

    /// np.interp(x, xp, fp)（左右端点外取端点值）
    static func interp(_ x: Double, _ xp: [Double], _ fp: [Double]) -> Double {
        let n = xp.count
        if x < xp[0] { return fp[0] }
        if x > xp[n - 1] { return fp[n - 1] }
        if x == xp[n - 1] { return fp[n - 1] }
        var j = 0
        while j + 1 < n && xp[j + 1] <= x { j += 1 }
        if xp[j] == x { return fp[j] }
        let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
        return slope * (x - xp[j]) + fp[j]
    }

    /// GAUSS_K 是否与本机 OpenCV GaussianBlur(σ 0.7) 逐位相同（board_mask_gpu._gpu_blur_ok：61×83 的三通道随机图）
    static func checkBlur() -> Bool {
        let w = 83, h = 61
        var rng: UInt64 = 7
        var img = [UInt8](repeating: 0, count: w * h * 3)
        for i in 0..<img.count {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            img[i] = UInt8(truncatingIfNeeded: rng >> 56)
        }
        var cv = [UInt8](repeating: 0, count: w * h * 3)
        guard ps_bm_gaussian_u8(img, Int32(w), Int32(h), w * 3, 3, 0.7, &cv) == 0 else { return false }
        let k = [Int(gaussK[0]), Int(gaussK[1]), Int(gaussK[2]), Int(gaussK[1]), Int(gaussK[0])]
        func r101(_ j: Int, _ n: Int) -> Int { j < 0 ? -j : (j >= n ? 2 * n - 2 - j : j) }
        var hs = [Int](repeating: 0, count: w * h * 3)
        for y in 0..<h { for x in 0..<w { for c in 0..<3 {
            var s = 0
            for i in 0..<5 { s += k[i] * Int(img[(y * w + r101(x + i - 2, w)) * 3 + c]) }
            hs[(y * w + x) * 3 + c] = s
        } } }
        for y in 0..<h { for x in 0..<w { for c in 0..<3 {
            var s = 0
            for i in 0..<5 { s += k[i] * hs[(r101(y + i - 2, h) * w + x) * 3 + c] }
            if UInt8((s + (1 << 15)) >> 16) != cv[(y * w + x) * 3 + c] { return false }
        } } }
        return true
    }

    /// numpy.linalg.inv（4×4）：列主元 LU（与 LAPACK dgesv 同一算法；numpy 走 OpenBLAS，末位可能不同）
    static func invert4(_ m: [Double]) -> [Double]? {
        var a = m
        var piv = [0, 1, 2, 3]
        for j in 0..<4 {
            var p = j
            var best = abs(a[j * 4 + j])
            for i in (j + 1)..<4 where abs(a[i * 4 + j]) > best { best = abs(a[i * 4 + j]); p = i }
            if best == 0 { return nil }
            if p != j { for c in 0..<4 { a.swapAt(j * 4 + c, p * 4 + c) }; piv.swapAt(j, p) }
            let r = 1.0 / a[j * 4 + j]
            for i in (j + 1)..<4 {
                a[i * 4 + j] *= r
                let l = a[i * 4 + j]
                for c in (j + 1)..<4 { a[i * 4 + c] -= l * a[j * 4 + c] }
            }
        }
        var x = [Double](repeating: 0, count: 16)
        for col in 0..<4 {
            var b = [Double](repeating: 0, count: 4)
            for i in 0..<4 { b[i] = piv[i] == col ? 1 : 0 }
            for i in 0..<4 { for k in 0..<i { b[i] -= a[i * 4 + k] * b[k] } }
            for i in stride(from: 3, through: 0, by: -1) {
                for k in (i + 1)..<4 { b[i] -= a[i * 4 + k] * b[k] }
                b[i] /= a[i * 4 + i]
            }
            for i in 0..<4 { x[i * 4 + col] = b[i] }
        }
        return x
    }
}

extension BoardMaskGPU {
    /// 直方图（共享缓冲，uint32）
    func shared_hist() -> UnsafeMutablePointer<UInt32> {
        UnsafeMutableRawPointer(sharedPtr("hist")).assumingMemoryBound(to: UInt32.self)
    }
}
