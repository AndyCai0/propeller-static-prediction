import Foundation
import simd

// 采集时的实时角度提示（桌面模式）。只依赖 Foundation 与 simd，iPhone 端实时调用，Mac 上可用录好的帧回放检验
// （Core/Tests/run_guide_replay.sh）。
//
// 三件事：
// 1. 桌面高度：ARKit 世界系的 +Y 与重力反向，桌面是水平面，所以只需要一个高度。取深度点世界 Y 值的众数。
// 2. 找桨：与 Mac 端 pipeline/propscan/tabletop.py 的 locate_prop 同一做法。有颜色的桌面饱和度高，中性色的桨饱和度低；
//    在低饱和度的连通块里找细长、实心、不碰画面边的那一块。先用多帧两端的投影一致性定高，再固定位置。
//    桌面上有 iPad 显示的标记板时（会话的 pose_source 为 board）不用颜色，改按板找桨，见下面“板模式找桨”一节。
// 3. 视角覆盖：相机相对桨心的方位角与仰角分格，只有清楚、整支桨在画面里、距离合适的帧才计入。
//
// 分格与"每格 3 帧算已覆盖"是按几何关系定的规则，没有用实验确认过它与测量误差的对应关系。

// MARK: 相机

/// 一帧的相机。transform 是 ARKit 的相机到世界矩阵（相机系 +X 右、+Y 上、+Z 朝后，单位米）；
/// 内参对应 width × height 的图像，像素中心在整数坐标，v 向下。
public struct GuideCamera {
    public var transform: simd_float4x4
    public var fx: Float
    public var fy: Float
    public var cx: Float
    public var cy: Float
    public var width: Int
    public var height: Int

    public init(transform: simd_float4x4, fx: Float, fy: Float, cx: Float, cy: Float, width: Int, height: Int) {
        self.transform = transform
        self.fx = fx; self.fy = fy; self.cx = cx; self.cy = cy
        self.width = width; self.height = height
    }

    public var position: SIMD3<Float> { simd_make_float3(transform.columns.3) }
    /// 光轴方向（世界系，单位向量）。
    public var forward: SIMD3<Float> { -simd_make_float3(transform.columns.2) }

    /// 同一视场缩放到另一个图像尺寸。按像素角点对齐换算主点。
    public func scaled(toWidth w: Int, height h: Int) -> GuideCamera {
        let sx = Float(w) / Float(width), sy = Float(h) / Float(height)
        return GuideCamera(transform: transform, fx: fx * sx, fy: fy * sy,
                           cx: (cx + 0.5) * sx - 0.5, cy: (cy + 0.5) * sy - 0.5, width: w, height: h)
    }

    /// 像素 (u, v) 的视线方向（世界系，未归一化）。
    public func ray(u: Float, v: Float) -> SIMD3<Float> {
        let d = SIMD3<Float>((u - cx) / fx, -(v - cy) / fy, -1)
        let c = transform.columns
        return simd_make_float3(c.0) * d.x + simd_make_float3(c.1) * d.y + simd_make_float3(c.2) * d.z
    }

    /// 世界点投到图像。在相机后方时返回 nil。
    public func project(_ p: SIMD3<Float>) -> (u: Float, v: Float, depth: Float)? {
        let q = p - position
        let c = transform.columns
        let x = simd_dot(q, simd_make_float3(c.0))
        let y = simd_dot(q, simd_make_float3(c.1))
        let z = simd_dot(q, simd_make_float3(c.2))
        let depth = -z
        guard depth > 0.01 else { return nil }
        return (fx * x / depth + cx, cy - fy * y / depth, depth)
    }

    /// 像素视线与水平面 y = tableY 的交点。视线不朝向平面时返回 nil。
    public func hitTable(u: Float, v: Float, tableY: Float) -> SIMD3<Float>? {
        let d = ray(u: u, v: v)
        guard d.y < -1e-6 else { return nil }
        let t = (tableY - position.y) / d.y
        guard t > 0 else { return nil }
        return position + t * d
    }
}

// MARK: 饱和度

public enum GuideColour {
    /// 与 OpenCV 的 HSV 饱和度同一定义：255 ×（最大 − 最小）/ 最大。
    public static func saturation(r: Int, g: Int, b: Int) -> UInt8 {
        let mx = max(r, max(g, b)), mn = min(r, min(g, b))
        guard mx > 0 else { return 0 }
        return UInt8(min(255, (255 * (mx - mn) + mx / 2) / mx))
    }

    /// 全量程 BT.601 的 YCbCr（ARKit 的 capturedImage）换成 8 位 RGB。
    public static func rgb(y: Float, cb: Float, cr: Float) -> (r: UInt8, g: UInt8, b: UInt8) {
        func clip(_ v: Float) -> UInt8 { UInt8(max(0, min(255, v.rounded()))) }
        return (clip(y + 1.402 * (cr - 128)), clip(y - 0.3441 * (cb - 128) - 0.7141 * (cr - 128)), clip(y + 1.772 * (cb - 128)))
    }

    /// 全量程 BT.601 的 YCbCr（ARKit 的 capturedImage）换成 RGB 再求饱和度。
    public static func saturation(y: Float, cb: Float, cr: Float) -> UInt8 {
        let r = y + 1.402 * (cr - 128)
        let g = y - 0.3441 * (cb - 128) - 0.7141 * (cr - 128)
        let b = y + 1.772 * (cb - 128)
        func clip(_ v: Float) -> Int { Int(max(0, min(255, v.rounded()))) }
        return saturation(r: clip(r), g: clip(g), b: clip(b))
    }
}

// MARK: 桌面高度

/// 由深度图估计桌面的世界高度。每次 add 给出这一帧的估计；几帧一致后 height 才有值。
public struct TableHeightEstimator {
    public private(set) var estimates: [Float] = []
    public var maxKept = 30
    public var minEstimates = 5
    public var maxSpread: Float = 0.006

    public init() {}

    /// depth：行主序的米制深度（沿光轴）；conf：ARKit 置信度 0/1/2，可为 nil。camera 的内参对应彩色图。
    /// 相机俯角小于 30° 的帧不用：掠射角下 LiDAR 在桌面上的深度不可靠。
    @discardableResult
    public mutating func add(depth: [Float], conf: [UInt8]?, width: Int, height: Int, camera: GuideCamera) -> Float? {
        guard depth.count == width * height, camera.forward.y < -0.5 else { return nil }
        let cam = camera.scaled(toWidth: width, height: height)
        let c = cam.transform.columns
        let camY = cam.position.y
        let lo = camY - 1.2, binSize: Float = 0.002
        let nBins = Int((1.2 - 0.03) / binSize)
        var hist = [Int](repeating: 0, count: nBins)
        var ys: [Float] = []
        ys.reserveCapacity(width * height / 4)
        var row = 0
        while row < height {
            var col = 0
            while col < width {
                let k = row * width + col
                let z = depth[k]
                if z.isFinite, z > 0.05, z < 1.5, (conf == nil || conf![k] >= 1) {
                    let x = (Float(col) - cam.cx) / cam.fx * z
                    let y = -(Float(row) - cam.cy) / cam.fy * z
                    let wy = c.0.y * x + c.1.y * y - c.2.y * z + c.3.y
                    let b = Int((wy - lo) / binSize)
                    if b >= 0, b < nBins { hist[b] += 1; ys.append(wy) }
                }
                col += 2
            }
            row += 2
        }
        guard ys.count >= 500 else { return nil }
        // 众数：相邻三格之和最大的位置。
        var best = 1, bestCount = 0
        for b in 1..<(nBins - 1) {
            let s = hist[b - 1] + hist[b] + hist[b + 1]
            if s > bestCount { bestCount = s; best = b }
        }
        guard Float(bestCount) >= 0.15 * Float(ys.count) else { return nil }
        let centre = lo + (Float(best) + 0.5) * binSize
        var sum: Float = 0, n = 0
        for y in ys where abs(y - centre) <= 0.005 { sum += y; n += 1 }
        guard n > 0 else { return nil }
        let est = sum / Float(n)
        estimates.append(est)
        if estimates.count > maxKept { estimates.removeFirst(estimates.count - maxKept) }
        updateLocked()
        return est
    }

    /// 第一次几帧一致时定下来，之后不再失效：后面的估计只有与已定的高度相差不到 10 mm 才用来微调。
    /// 2026-09-21 第二次真机采集的回放里，原来"每次都要求最近的估计一致"的做法在采集后半段让高度变成了空值。
    public private(set) var locked: Float?

    public var height: Float? { locked }

    private mutating func updateLocked() {
        if let h = locked {
            let near = estimates.filter { abs($0 - h) < 0.010 }.sorted()
            if near.count >= minEstimates { locked = near[near.count / 2] }
            return
        }
        guard estimates.count >= minEstimates else { return }
        let s = estimates.sorted()
        let a = s[Int(Float(s.count - 1) * 0.1)], b = s[Int((Float(s.count - 1) * 0.9).rounded())]
        if b - a <= maxSpread { locked = s[s.count / 2] }
    }
}

// MARK: 找桨

/// 由深度图取彩色小图上某一处的表面高度。深度图与彩色小图覆盖同一个画面，只是分辨率不同。
struct SurfaceSampler {
    let depth: [Float]
    let width: Int, height: Int
    let camera: GuideCamera          // 内参已换算到深度图
    let gridWidth: Int, gridHeight: Int

    /// 彩色小图上以 (u, v) 为圆心、radius 格为半径的范围里，表面世界高度的中位数减去 tableY（米）。有效点不到 5 个时返回 nil。
    func heightAbove(_ tableY: Float, u: Float, v: Float, radius: Float) -> Float? {
        let sx = Float(width) / Float(gridWidth), sy = Float(height) / Float(gridHeight)
        let cu = (u + 0.5) * sx - 0.5, cv = (v + 0.5) * sy - 0.5
        let ru = max(1, radius * sx), rv = max(1, radius * sy)
        let c = camera.transform.columns
        var ys: [Float] = []
        var row = Int((cv - rv).rounded(.down))
        while row <= Int((cv + rv).rounded(.up)) {
            var col = Int((cu - ru).rounded(.down))
            while col <= Int((cu + ru).rounded(.up)) {
                defer { col += 1 }
                guard row >= 0, row < height, col >= 0, col < width else { continue }
                let du = (Float(col) - cu) / ru, dv = (Float(row) - cv) / rv
                guard du * du + dv * dv <= 1 else { continue }
                let z = depth[row * width + col]
                guard z.isFinite, z > 0.05, z < 1.5 else { continue }
                let x = (Float(col) - camera.cx) / camera.fx * z
                let y = -(Float(row) - camera.cy) / camera.fy * z
                ys.append(c.0.y * x + c.1.y * y - c.2.y * z + c.3.y)
            }
            row += 1
        }
        guard ys.count >= 5 else { return nil }
        ys.sort()
        return ys[ys.count / 2] - tableY
    }
}

public struct PropDetection {
    public var centre: SIMD3<Float>
    public var end1: SIMD3<Float>
    public var end2: SIMD3<Float>
    public var areaCells: Int
    public var elongation: Float
    public var solidity: Float
    public var sTable: Float
    public var sObject: Float
    /// 这次检测用的判据。
    public var criterion: PropDetector.Criterion = .saturation
    /// 两端投到的平面比桌面高多少（米）。桨贴着桌面时为 0；翻面采集、下面垫着罐子时是量出来的高度。
    public var raise: Float = 0
    /// 由深度图在桨心附近量到的表面高度（米，相对桌面）；没有深度或量不出来时为 nil。只作记录和首次检测的投影参考，不用于固定高度。
    public var measuredRaise: Float?
    public var lengthM: Float { simd_length(end1 - end2) }
}

public enum DetectFailure: String, Error {
    case lookingAway            // 光轴没有朝向桌面，或俯角太小
    case tableTooSmall          // 画面里桌面太少
    case tableNotColoured       // 桌面饱和度太低，按颜色分不出桨
    case noNeutralObject        // 桌面上没有足够大的中性色物体
    case noPropLikeShape        // 有中性色物体，但没有细长、实心、不碰画面边的
}

public struct PropDetector {
    public var searchRadius: Float = 0.5
    public var minTableSaturation: Float = 40
    public var minArea = 40
    public var minElongation: Float = 3
    public var minSolidity: Float = 0.45
    /// 饱和度判据里与周围背景比较用的小块边长（格）与比例，见 maskBySaturation。
    public var localBlock = 16
    public var localRatio: Float = 0.6
    /// 两端在桌面上的距离允许范围（米）。标称直径已知时由调用方收紧。
    public var lengthRange: ClosedRange<Float> = 0.08...0.9
    /// 首次检测的临时投影：表面比桌面高出这么多（米）才采用深度值，最终高度由 PropRaiseEstimator 求出。
    /// 贴着桌面时量到的是毂的上表面，约 10 mm。
    public var minRaise: Float = 0.025
    /// 临时投影取量到的表面以下这么多（米），因为深度图量到的是毂和叶根的上表面。
    public var raiseSurfaceOffset: Float = 0.005

    public init() {}

    /// 用哪种判据分出物体。
    public enum Criterion: String { case saturation, chroma }

    /// rgb：行主序的彩色小图（建议宽 320），每格 3 个字节 R、G、B。camera 的内参对应原图，函数内部换算到小图。
    /// 两种判据各做一遍，见 mask(saturation:) 与 mask(chroma:)。都找到时：知道标称长度就取更接近它的，
    /// 不知道就取两端距离更长的，因为分错时通常只分出半支桨。
    ///
    /// 桨不一定贴着桌面（翻面采集时下面可能垫着罐子）。两端要投到桨所在高度的平面上，投到桌面上的话，
    /// 从不同方向看得到的位置互相对不上。尚未固定时暂用深度图作投影参考；最终高度由多帧视线一致性求出，fixedRaise 有值时直接用它。
    public func detect(rgb: [UInt8], width w: Int, height h: Int, camera: GuideCamera, tableY: Float,
                       depth: [Float]? = nil, depthWidth: Int = 0, depthHeight: Int = 0, fixedRaise: Float? = nil)
        -> Result<PropDetection, DetectFailure> {
        guard rgb.count == w * h * 3, camera.forward.y < -0.34 else { return .failure(.lookingAway) }
        let cam = camera.scaled(toWidth: w, height: h)
        var surface: SurfaceSampler?
        if let d = depth, depthWidth > 0, depthHeight > 0, d.count == depthWidth * depthHeight {
            surface = SurfaceSampler(depth: d, width: depthWidth, height: depthHeight,
                                     camera: camera.scaled(toWidth: depthWidth, height: depthHeight), gridWidth: w, gridHeight: h)
        }
        guard let aim = cam.hitTable(u: cam.cx, v: cam.cy, tableY: tableY) else { return .failure(.lookingAway) }

        // 范围：视线落在桌面上、离光轴落点不超过 searchRadius 的像素。
        var roi = [Bool](repeating: false, count: w * h)
        var nRoi = 0
        let r2 = searchRadius * searchRadius
        for j in 0..<h {
            for i in 0..<w {
                guard let p = cam.hitTable(u: Float(i), v: Float(j), tableY: tableY) else { continue }
                let dx = p.x - aim.x, dz = p.z - aim.z
                if dx * dx + dz * dz <= r2 { roi[j * w + i] = true; nRoi += 1 }
            }
        }
        guard nRoi >= w * h / 30 else { return .failure(.tableTooSmall) }

        var found: [PropDetection] = []
        var failures: [DetectFailure] = []
        for criterion in [Criterion.saturation, .chroma] {
            let m: Result<(mask: [UInt8], sTable: Float, sObj: Float), DetectFailure> =
                criterion == .saturation ? maskBySaturation(rgb, roi, nRoi, w, h) : maskByChroma(rgb, roi, nRoi, w, h)
            switch m {
            case .failure(let e): failures.append(e)
            case .success(let r):
                switch component(mask: r.mask, w, h, cam, tableY, r.sTable, r.sObj, surface, fixedRaise) {
                case .success(var d): d.criterion = criterion; found.append(d)
                case .failure(let e): failures.append(e)
                }
            }
        }
        if let best = found.max(by: { a, b in
            if lengthRange.lowerBound > 0.09 {        // 调用方按标称直径收紧过范围：取更接近范围中点的
                let mid = 0.5 * (lengthRange.lowerBound + lengthRange.upperBound)
                return abs(a.lengthM - mid) > abs(b.lengthM - mid)
            }
            return a.lengthM < b.lengthM
        }) { return .success(best) }
        // 两种都没找到：优先报形状方面的原因，其次是桌面颜色的原因
        if failures.contains(.noPropLikeShape) { return .failure(.noPropLikeShape) }
        return .failure(failures.first ?? .noNeutralObject)
    }

    /// 饱和度判据：有颜色的桌面饱和度高，中性色的桨饱和度低。不受桌面阴影影响。
    /// 两个条件同时满足才算物体：饱和度低于全局阈值（桌面与物体两个中位数的中点），并且低于周围背景饱和度的 localRatio 倍。
    /// 第二个条件是 2026-09-21 23:00 的真机采集之后加的：桌面上有一大片灯光反光时，反光处的饱和度落在桌面和桨之间（那次是 40 到 90，
    /// 桌面 120、桨 27），只用全局阈值会把反光整片算进来、与桨叶连成一片，45 帧里只有 4 帧分出整支桨；反光是渐变的，
    /// 与它周围的背景相差不大，桨与周围背景相差很大，加上这个条件后 45 帧里 41 帧分出整支。
    /// 周围背景的取法：把饱和度图分成 16×16 格的小块，每块取中位数，再取相邻 3×3 块里的最大值。
    /// 桨最宽处约 13 格，盖不满相邻的九块，所以这个最大值来自桌面。反光处的饱和度如果低到与桨一样，这个判据也分不开。
    private func maskBySaturation(_ rgb: [UInt8], _ roi: [Bool], _ nRoi: Int, _ w: Int, _ h: Int)
        -> Result<(mask: [UInt8], sTable: Float, sObj: Float), DetectFailure> {
        var sat = [UInt8](repeating: 0, count: w * h)
        var hist = [Int](repeating: 0, count: 256)
        for k in 0..<(w * h) {
            sat[k] = GuideColour.saturation(r: Int(rgb[3 * k]), g: Int(rgb[3 * k + 1]), b: Int(rgb[3 * k + 2]))
            if roi[k] { hist[Int(sat[k])] += 1 }
        }
        let sTable = Self.median(hist, count: nRoi)
        guard sTable >= minTableSaturation else { return .failure(.tableNotColoured) }
        let lowLimit = Int(0.5 * sTable)
        var lowHist = [Int](repeating: 0, count: 256), nLow = 0
        for v in 0..<min(lowLimit, 256) { lowHist[v] = hist[v]; nLow += hist[v] }
        guard nLow >= minArea + minArea / 2 else { return .failure(.noNeutralObject) }
        let sObj = Self.median(lowHist, count: nLow)
        let thr = 0.5 * (sTable + sObj)
        let background = Self.localBackground(sat, w, h, block: localBlock)
        let nbx = (w + localBlock - 1) / localBlock
        var mask = [UInt8](repeating: 0, count: w * h)
        for k in 0..<(w * h) where roi[k] && Float(sat[k]) < thr {
            let bg = Float(background[(k / w / localBlock) * nbx + (k % w) / localBlock])
            if Float(sat[k]) < localRatio * bg { mask[k] = 1 }
        }
        return .success((Self.open3x3(mask, w, h), sTable, sObj))
    }

    /// 每个小块的背景饱和度：块内中位数，再取相邻 3×3 块里的最大值。返回按块排列的数组，每行 ceil(w / block) 块。
    static func localBackground(_ sat: [UInt8], _ w: Int, _ h: Int, block: Int) -> [UInt8] {
        let nbx = (w + block - 1) / block, nby = (h + block - 1) / block
        var med = [UInt8](repeating: 0, count: nbx * nby)
        var hist = [Int](repeating: 0, count: 256)
        for by in 0..<nby {
            for bx in 0..<nbx {
                for i in 0..<256 { hist[i] = 0 }
                var n = 0
                for y in (by * block)..<min(h, (by + 1) * block) {
                    for x in (bx * block)..<min(w, (bx + 1) * block) { hist[Int(sat[y * w + x])] += 1; n += 1 }
                }
                med[by * nbx + bx] = UInt8(Self.median(hist, count: n))
            }
        }
        var out = [UInt8](repeating: 0, count: nbx * nby)
        for by in 0..<nby {
            for bx in 0..<nbx {
                var m: UInt8 = 0
                for dy in -1...1 {
                    for dx in -1...1 {
                        let yy = by + dy, xx = bx + dx
                        if yy >= 0, yy < nby, xx >= 0, xx < nbx { m = max(m, med[yy * nbx + xx]) }
                    }
                }
                out[by * nbx + bx] = m
            }
        }
        return out
    }

    /// 色度判据：颜色与桌面不同的算物体。与 Mac 端 tabletop.py 的 _chroma_split 同一做法。
    /// 色度坐标 r = R/(R+G+B)、g = G/(R+G+B) 带方向，对亮度的整体缩放不敏感。桌面的色度分布由范围内的像素稳健估计。
    /// 2026-09-21 晚上室内灯光下，饱和度判据只能分出半支桨，这个判据能分出整支。
    private func maskByChroma(_ rgb: [UInt8], _ roi: [Bool], _ nRoi: Int, _ w: Int, _ h: Int)
        -> Result<(mask: [UInt8], sTable: Float, sObj: Float), DetectFailure> {
        func med(_ v: [Float]) -> Float { var s = v; s.sort(); return s[s.count / 2] }
        var xr = [Float](repeating: 0, count: w * h), xg = [Float](repeating: 0, count: w * h)
        var inR: [Float] = [], inG: [Float] = []
        inR.reserveCapacity(nRoi); inG.reserveCapacity(nRoi)
        for k in 0..<(w * h) {
            let r = Float(rgb[3 * k]) + 1, g = Float(rgb[3 * k + 1]) + 1, b = Float(rgb[3 * k + 2]) + 1
            let t = r + g + b
            xr[k] = r / t; xg[k] = g / t
            if roi[k] { inR.append(xr[k]); inG.append(xg[k]) }
        }
        let mr = med(inR), mg = med(inG)
        let madR = 1.4826 * med(inR.map { abs($0 - mr) }) + 1e-4, madG = 1.4826 * med(inG.map { abs($0 - mg) }) + 1e-4
        // 桌面主体的主轴方向（2×2 协方差的特征向量）
        var sxx: Float = 0, sxy: Float = 0, syy: Float = 0, n: Float = 0
        for i in 0..<inR.count {
            let dr = inR[i] - mr, dg = inG[i] - mg
            if (dr / madR) * (dr / madR) + (dg / madG) * (dg / madG) < 6.25 { sxx += dr * dr; sxy += dr * dg; syy += dg * dg; n += 1 }
        }
        guard n >= 300 else { return .failure(.tableTooSmall) }
        let theta = 0.5 * atan2(2 * sxy, sxx - syy)
        let c = cos(theta), s = sin(theta)
        var p1: [Float] = [], p2: [Float] = []
        p1.reserveCapacity(inR.count); p2.reserveCapacity(inR.count)
        for i in 0..<inR.count {
            let dr = inR[i] - mr, dg = inG[i] - mg
            p1.append(c * dr + s * dg); p2.append(-s * dr + c * dg)
        }
        let m1 = med(p1), m2 = med(p2)
        let s1 = max(1.4826 * med(p1.map { abs($0 - m1) }), 0.0015), s2 = max(1.4826 * med(p2.map { abs($0 - m2) }), 0.0015)
        var dist = [Float](repeating: 0, count: w * h)
        var hist = [Double](repeating: 0, count: 80)
        for k in 0..<(w * h) {
            let dr = xr[k] - mr, dg = xg[k] - mg
            let a = (c * dr + s * dg) / s1, b = (-s * dr + c * dg) / s2
            dist[k] = (a * a + b * b).squareRoot()
            if roi[k] { hist[min(79, Int(min(dist[k], 19.99) / 0.25))] += 1 }
        }
        // Otsu：桌面一簇、物体一簇；阈值限制在 3.5 到 8 个稳健尺度之间
        var w0: Double = 0, mu0: Double = 0
        let total = hist.reduce(0, +), muT = hist.enumerated().reduce(0.0) { $0 + $1.element * (Double($1.offset) + 0.5) * 0.25 }
        var bestVar = -1.0, bestBin = 14
        for i in 0..<79 {
            w0 += hist[i]; mu0 += hist[i] * (Double(i) + 0.5) * 0.25
            guard w0 > 0, total - w0 > 0 else { continue }
            let v = (muT * w0 - mu0 * total) * (muT * w0 - mu0 * total) / (w0 * (total - w0))
            if v > bestVar { bestVar = v; bestBin = i }
        }
        let thr = Float(min(8.0, max(3.5, Double(bestBin + 1) * 0.25)))
        var mask = [UInt8](repeating: 0, count: w * h)
        var count = 0
        for k in 0..<(w * h) where roi[k] && dist[k] > thr { mask[k] = 1; count += 1 }
        guard count >= minArea + minArea / 2 else { return .failure(.noNeutralObject) }
        return .success((Self.open3x3(mask, w, h), 0, 0))
    }

    /// 在掩码里找细长、实心、不碰画面边的最大连通块，把两端投到桌面上。
    private func component(mask: [UInt8], _ w: Int, _ h: Int, _ cam: GuideCamera, _ tableY: Float, _ sTable: Float, _ sObj: Float,
                           _ surface: SurfaceSampler? = nil, _ fixedRaise: Float? = nil)
        -> Result<PropDetection, DetectFailure> {
        // 连通块（8 邻接）。
        var label = [Int32](repeating: 0, count: w * h)
        var stack: [Int] = []
        var best: (area: Int, rect: MinRect, solidity: Float)?
        var next: Int32 = 0
        var sawObject = false
        for start in 0..<(w * h) where mask[start] == 1 && label[start] == 0 {
            next += 1
            label[start] = next
            stack.removeAll(keepingCapacity: true)
            stack.append(start)
            var area = 0
            var minX = w, maxX = -1, minY = h, maxY = -1
            var rowMin = [Int: Int](), rowMax = [Int: Int]()
            while let k = stack.popLast() {
                area += 1
                let x = k % w, y = k / w
                minX = min(minX, x); maxX = max(maxX, x); minY = min(minY, y); maxY = max(maxY, y)
                rowMin[y] = min(rowMin[y] ?? x, x)
                rowMax[y] = max(rowMax[y] ?? x, x)
                for dy in -1...1 {
                    for dx in -1...1 where dx != 0 || dy != 0 {
                        let xx = x + dx, yy = y + dy
                        guard xx >= 0, xx < w, yy >= 0, yy < h else { continue }
                        let kk = yy * w + xx
                        if mask[kk] == 1, label[kk] == 0 { label[kk] = next; stack.append(kk) }
                    }
                }
            }
            guard area >= minArea else { continue }
            sawObject = true
            guard minX > 1, minY > 1, maxX < w - 2, maxY < h - 2 else { continue }
            var pts: [SIMD2<Float>] = []
            pts.reserveCapacity(rowMin.count * 2)
            for (y, x0) in rowMin {
                pts.append(SIMD2(Float(x0), Float(y)))
                if let x1 = rowMax[y], x1 != x0 { pts.append(SIMD2(Float(x1), Float(y))) }
            }
            let hull = Self.convexHull(pts)
            guard hull.count >= 3 else { continue }
            let hullArea = max(Self.polygonArea(hull), 1)
            let solidity = Float(area) / hullArea
            let rect = Self.minAreaRect(hull)
            guard rect.long / max(rect.short, 1) >= minElongation, solidity >= minSolidity else { continue }
            if best == nil || area > best!.area { best = (area, rect, solidity) }
        }
        guard let b = best else { return .failure(sawObject ? .noPropLikeShape : .noNeutralObject) }
        let e1 = b.rect.centre + 0.5 * b.rect.long * b.rect.dir
        let e2 = b.rect.centre - 0.5 * b.rect.long * b.rect.dir
        // 桨心附近的表面比桌面高多少：半径取长边的 6%（11 英寸的桨约 17 mm，落在毂和叶根上；垫着罐子时还有罐顶）。
        let measured = surface?.heightAbove(tableY, u: b.rect.centre.x, v: b.rect.centre.y, radius: max(2, 0.06 * b.rect.long))
        var raise: Float = 0
        if let f = fixedRaise { raise = f } else if let m = measured, m >= minRaise { raise = m - raiseSurfaceOffset }
        guard let p1 = cam.hitTable(u: e1.x, v: e1.y, tableY: tableY + raise),
              let p2 = cam.hitTable(u: e2.x, v: e2.y, tableY: tableY + raise) else { return .failure(.noPropLikeShape) }
        var det = PropDetection(centre: 0.5 * (p1 + p2), end1: p1, end2: p2, areaCells: b.area,
                                elongation: b.rect.long / max(b.rect.short, 1), solidity: b.solidity,
                                sTable: sTable, sObject: sObj)
        det.raise = raise
        det.measuredRaise = measured
        guard lengthRange.contains(det.lengthM) else { return .failure(.noPropLikeShape) }
        return .success(det)
    }

    // MARK: 小工具

    static func median(_ hist: [Int], count: Int) -> Float {
        var acc = 0
        for v in 0..<hist.count {
            acc += hist[v]
            if acc * 2 >= count { return Float(v) }
        }
        return 0
    }

    /// 3×3 开运算：先腐蚀再膨胀，去掉孤立的噪声格。
    static func open3x3(_ m: [UInt8], _ w: Int, _ h: Int) -> [UInt8] {
        func pass(_ src: [UInt8], erode: Bool) -> [UInt8] {
            var out = [UInt8](repeating: 0, count: w * h)
            for y in 1..<(h - 1) {
                for x in 1..<(w - 1) {
                    var all = true, any = false
                    for dy in -1...1 {
                        for dx in -1...1 {
                            if src[(y + dy) * w + x + dx] == 1 { any = true } else { all = false }
                        }
                    }
                    out[y * w + x] = (erode ? all : any) ? 1 : 0
                }
            }
            return out
        }
        return pass(pass(m, erode: true), erode: false)
    }

    struct MinRect {
        var centre: SIMD2<Float>
        var dir: SIMD2<Float>      // 长边方向，单位向量
        var long: Float
        var short: Float
    }

    static func convexHull(_ points: [SIMD2<Float>]) -> [SIMD2<Float>] {
        let p = points.sorted { $0.x != $1.x ? $0.x < $1.x : $0.y < $1.y }
        guard p.count >= 3 else { return p }
        func cross(_ o: SIMD2<Float>, _ a: SIMD2<Float>, _ b: SIMD2<Float>) -> Float {
            (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
        }
        var lower: [SIMD2<Float>] = []
        for q in p {
            while lower.count >= 2, cross(lower[lower.count - 2], lower[lower.count - 1], q) <= 0 { lower.removeLast() }
            lower.append(q)
        }
        var upper: [SIMD2<Float>] = []
        for q in p.reversed() {
            while upper.count >= 2, cross(upper[upper.count - 2], upper[upper.count - 1], q) <= 0 { upper.removeLast() }
            upper.append(q)
        }
        lower.removeLast()
        upper.removeLast()
        return lower + upper
    }

    static func polygonArea(_ poly: [SIMD2<Float>]) -> Float {
        var s: Float = 0
        for i in 0..<poly.count {
            let a = poly[i], b = poly[(i + 1) % poly.count]
            s += a.x * b.y - b.x * a.y
        }
        return abs(s) / 2
    }

    /// 面积最小的外接矩形：最优矩形必有一条边与外形的某条边重合，逐条边试。
    static func minAreaRect(_ hull: [SIMD2<Float>]) -> MinRect {
        var best = MinRect(centre: hull[0], dir: SIMD2(1, 0), long: 0, short: 0)
        var bestArea = Float.greatestFiniteMagnitude
        for i in 0..<hull.count {
            let e = hull[(i + 1) % hull.count] - hull[i]
            let len = simd_length(e)
            guard len > 1e-6 else { continue }
            let u = e / len, v = SIMD2<Float>(-u.y, u.x)
            var u0 = Float.greatestFiniteMagnitude, u1 = -Float.greatestFiniteMagnitude
            var v0 = Float.greatestFiniteMagnitude, v1 = -Float.greatestFiniteMagnitude
            for p in hull {
                let a = simd_dot(p, u), b = simd_dot(p, v)
                u0 = min(u0, a); u1 = max(u1, a); v0 = min(v0, b); v1 = max(v1, b)
            }
            let area = (u1 - u0) * (v1 - v0)
            if area < bestArea {
                bestArea = area
                let c = 0.5 * (u0 + u1) * u + 0.5 * (v0 + v1) * v
                if u1 - u0 >= v1 - v0 {
                    best = MinRect(centre: c, dir: u, long: u1 - u0, short: v1 - v0)
                } else {
                    best = MinRect(centre: c, dir: v, long: v1 - v0, short: u1 - u0)
                }
            }
        }
        return best
    }
}

// MARK: 桨在桌面上的位置

public struct PropLocation: Equatable {
    public var centre: SIMD3<Float>     // 桌面上，世界系，米
    public var axis: SIMD3<Float>       // 展向，水平单位向量
    public var radius: Float            // 由两端距离估计的半径，米
    public var detections: Int
    public var aboveBoard: Float = 0    // 桨的中间高度比板面高多少（米）；贴着桌面时 0（2026-10-10 加，决定框的竖直位置）

    /// 桌面坐标：x 沿展向，z 向上，y = z × x。
    public var side: SIMD3<Float> { simd_cross(SIMD3<Float>(0, 1, 0), axis) }

    /// 相机相对桨心的方位角、仰角（度）与距离（米）。方位角增大的方向是面对桨时操作者的右手边。
    public func viewAngles(from position: SIMD3<Float>) -> (az: Float, el: Float, distance: Float) {
        let p = position - centre
        let x = simd_dot(p, axis), y = simd_dot(p, side), z = p.y
        return (atan2(y, x) * 180 / .pi, atan2(z, (x * x + y * y).squareRoot()) * 180 / .pi, simd_length(p))
    }
}

/// 用不同相机位置看到的两端求高度。由已检测端点恢复视线，暂用的 LiDAR 高度不参与评分。
/// 高度、长度与离散程度均以米计；手机与回放调用同一实现。
public struct PropRaiseEstimator {
    private struct Pick {
        var camera: SIMD3<Float>
        var slope1: SIMD3<Float>
        var slope2: SIMD3<Float>
        var detection: PropDetection
    }
    private struct Fit {
        var height: Float
        var score: Float
        var indices: [Int]
    }
    private var picks: [Pick] = []
    private var recentEstimates: [Float] = []
    public var sampleCount: Int { picks.count }
    public private(set) var height: Float?
    public private(set) var candidate: Float?
    public private(set) var spread: Float?
    public private(set) var detections: [PropDetection] = []
    public init() {}

    private static func median(_ values: [Float]) -> Float {
        let s = values.sorted()
        let m = s.count / 2
        return s.count % 2 == 0 ? (s[m - 1] + s[m]) * 0.5 : s[m]
    }

    /// 桌面估计会微调，每次用当前桌面重投全部视线，避免把桌面变化当成桨的变化。
    @discardableResult
    public mutating func add(_ detection: PropDetection, camera: GuideCamera, tableY: Float,
                             lengthRange: ClosedRange<Float>) -> Float? {
        if let height { return height }
        let d1 = detection.end1 - camera.position, d2 = detection.end2 - camera.position
        guard d1.y < -1e-6, d2.y < -1e-6 else { return nil }
        let s1 = d1 / d1.y, s2 = d2 / d2.y
        guard [s1.x, s1.z, s2.x, s2.z, tableY].allSatisfy({ $0.isFinite }) else { return nil }
        picks.append(Pick(camera: camera.position, slope1: s1, slope2: s2, detection: detection))
        // 最近 30 次检测：避免早期同一角度的画面长期占多数，盖过后来变化的视角。
        if picks.count > 30 { picks.removeFirst(picks.count - 30) }
        guard picks.count >= 16 else { return nil }

        func fit(_ h: Float) -> Fit {
            var centres: [SIMD3<Float>] = [], lengths: [Float] = [], indices: [Int] = []
            for (i, p) in picks.enumerated() {
                let dy = tableY + h - p.camera.y
                guard dy < -0.01 else { continue }
                let e1 = p.camera + dy * p.slope1, e2 = p.camera + dy * p.slope2
                let length = simd_length(e1 - e2)
                guard lengthRange.contains(length) else { continue }
                centres.append(0.5 * (e1 + e2)); lengths.append(length); indices.append(i)
            }
            guard !centres.isEmpty else { return Fit(height: h, score: .infinity, indices: []) }
            // 未填型号时沿用电脑端的规则，只用接近最长一批的检测。
            if lengthRange.lowerBound <= 0.09 {
                let sorted = lengths.sorted()
                let minLength = 0.8 * sorted[min(sorted.count - 1, Int(Float(sorted.count - 1) * 0.9))]
                let keep = lengths.indices.filter { lengths[$0] >= minLength }
                centres = keep.map { centres[$0] }; lengths = keep.map { lengths[$0] }; indices = keep.map { indices[$0] }
            }
            let centre = SIMD3<Float>(Self.median(centres.map { $0.x }), tableY + h, Self.median(centres.map { $0.z }))
            let distances = centres.map { simd_length($0 - centre) }
            let near = distances.indices.filter { distances[$0] <= 0.04 }
            guard !near.isEmpty else { return Fit(height: h, score: .infinity, indices: []) }
            let length = Self.median(near.map { lengths[$0] })
            let score = Self.median(near.map { distances[$0] }) + Self.median(near.map { abs(lengths[$0] - length) })
            return Fit(height: h, score: score, indices: near.map { indices[$0] })
        }
        let coarse = (0...60).map { fit(Float($0) * 0.005) }
        let maxCount = coarse.map { $0.indices.count }.max() ?? 0
        // 至少 16 帧，保留最多那一档的八成，并且不能只用全部样本中的少数一组。
        let minCount = max(16, Int(ceil(0.8 * Float(maxCount))), Int(ceil(0.7 * Float(picks.count))))
        guard let best = coarse.filter({ $0.indices.count >= minCount }).min(by: { $0.score < $1.score }) else {
            recentEstimates = []; return nil
        }
        let mm = Int((best.height * 1000).rounded())
        let fine = (max(0, mm - 5)...min(300, mm + 5)).map { fit(Float($0) * 0.001) }
        guard let best = fine.filter({ $0.indices.count >= minCount }).min(by: { $0.score < $1.score }) else {
            recentEstimates = []; return nil
        }
        candidate = best.height; spread = best.score
        // 视线几乎一样时任何高度都会一致，不能定高。用入选帧的视线斜率判断是否真的换了位置。
        let slopes = best.indices.map { 0.5 * (picks[$0].slope1 + picks[$0].slope2) }
        let midSlope = SIMD3<Float>(Self.median(slopes.map { $0.x }), 1, Self.median(slopes.map { $0.z }))
        let viewSpread = Self.median(slopes.map { simd_length($0 - midSlope) })
        // 最优值附近以外的高度也差不多好时，继续等。上界的最优值可能实际超过量程，也不固定。
        let alternatives = coarse.filter { abs($0.height - best.height) >= 0.020 && $0.indices.count >= minCount }
        let separation = (alternatives.map { $0.score }.min() ?? .infinity) - best.score
        // 离散不超过 8 mm；相隔至少 20 mm 的候选要明显更差；连续五次估计相差不超过 6 mm。
        guard best.height < 0.295, best.score <= 0.008, viewSpread >= 0.12,
              separation >= max(0.001, 0.2 * best.score) else { recentEstimates = []; return nil }
        recentEstimates.append(best.height)
        if recentEstimates.count > 5 { recentEstimates.removeFirst() }
        guard recentEstimates.count == 5, recentEstimates.max()! - recentEstimates.min()! <= 0.006 else { return nil }
        let h = Self.median(recentEstimates)
        let fixed = h < 0.020 ? Float(0) : h
        // 高度确定后，把已收集的有效检测重投到同一平面，直接交给定位，避免丢掉前面的完整视角。
        let accepted = fit(fixed)
        guard accepted.indices.count >= minCount else { return nil }
        detections = accepted.indices.map { i in
            let p = picks[i]
            var d = p.detection
            let dy = tableY + fixed - p.camera.y
            d.end1 = p.camera + dy * p.slope1; d.end2 = p.camera + dy * p.slope2
            d.centre = 0.5 * (d.end1 + d.end2); d.raise = fixed
            return d
        }
        height = fixed
        return height
    }
}

/// 多帧检测结果取中位数，固定桨的位置。
public struct PropLocator {
    public private(set) var kept: [PropDetection] = []
    public var maxKept = 60
    public var minDetections = 8
    public var inlierRadius: Float = 0.04
    private var lastAxis: SIMD3<Float>?

    /// 固定后只接收长度相差不到 15%、中心相差不到 40 mm 的检测。
    /// 重新固定另行检查最近的全部检测，避免零散的拒收结果长期累积后替换正确位置。
    public private(set) var anchor: PropLocation?
    public private(set) var rejectedAfterLock = 0
    private var recent: [PropDetection] = []
    public private(set) var reanchored = 0

    public init() {}

    public mutating func add(_ d: PropDetection) {
        if let a = anchor {
            recent.append(d)
            if recent.count > 30 { recent.removeFirst(recent.count - 30) }
            let lengthOK = abs(d.lengthM - 2 * a.radius) <= 0.15 * 2 * a.radius
            let centreOK = simd_length(SIMD3<Float>(d.centre.x - a.centre.x, 0, d.centre.z - a.centre.z)) <= inlierRadius
            guard lengthOK, centreOK else {
                rejectedAfterLock += 1
                return
            }
        }
        kept.append(d)
        if kept.count > maxKept { kept.removeFirst(kept.count - maxKept) }
    }

    private static func med(_ v: [Float]) -> Float { let s = v.sorted(); return s[s.count / 2] }

    private static func horizontalDistance(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
        simd_length(SIMD3<Float>(a.x - b.x, 0, a.z - b.z))
    }

    private static func direction(_ d: PropDetection) -> SIMD3<Float> {
        let v = d.end1 - d.end2
        return simd_normalize(SIMD3<Float>(v.x, 0, v.z))
    }

    /// 按长度、中心和展向同时分组，取支持次数最多的一组。
    /// 第三长的检测仍可能连着桌上别的物体，不能用它决定所有帧的取舍。
    private func consistentGroup(_ detections: [PropDetection]) -> [PropDetection] {
        var best: [PropDetection] = []
        for seed in detections {
            let axis = Self.direction(seed)
            let group = detections.filter {
                abs($0.lengthM - seed.lengthM) <= 0.15 * seed.lengthM &&
                Self.horizontalDistance($0.centre, seed.centre) <= inlierRadius &&
                abs(simd_dot(Self.direction($0), axis)) >= 0.966 // 展向相差不超过 15°。
            }
            if group.count > best.count || (group.count == best.count &&
                Self.med(group.map { $0.lengthM }) > Self.med(best.map { $0.lengthM })) {
                best = group
            }
        }
        return best
    }

    /// 较长结果必须包含原来的一段；较短结果需要更多支持，并排除约半支桨的长度。
    private func challenge() -> [PropDetection]? {
        guard let a = anchor, recent.count >= minDetections else { return nil }
        let oldLength = 2 * a.radius
        let longer = consistentGroup(recent.filter { $0.lengthM >= 1.3 * oldLength })
        let shorter = consistentGroup(recent.filter { $0.lengthM >= 0.65 * oldLength && $0.lengthM < 0.85 * oldLength })
        for (group, growing) in [(longer, true), (shorter, false)] {
            let required = growing ? minDetections : minDetections + 4
            guard group.count >= required, group.count * 5 >= recent.count * 3 else { continue }
            let c = SIMD3<Float>(Self.med(group.map { $0.centre.x }), a.centre.y, Self.med(group.map { $0.centre.z }))
            let length = Self.med(group.map { $0.lengthM })
            var axis = SIMD3<Float>(repeating: 0)
            for d in group {
                let v = Self.direction(d)
                axis += simd_dot(v, a.axis) < 0 ? -v : v
            }
            axis = simd_normalize(axis)
            guard abs(simd_dot(axis, a.axis)) >= 0.966 else { continue }
            if growing {
                // 以前只比较两组中心的距离，并没有真的检查两端是否被包含。
                // 桨叶与白色物体连在一起时，中心虽近，原来的桨段会偏离新检测的展向。
                let ends = [a.centre - a.radius * a.axis, a.centre + a.radius * a.axis]
                let tolerance = min(inlierRadius, max(0.015, 0.08 * oldLength))
                guard ends.allSatisfy({ e in
                    let v = SIMD3<Float>(e.x - c.x, 0, e.z - c.z)
                    let along = simd_dot(v, axis)
                    return abs(along) <= 0.5 * length + tolerance && simd_length(v - along * axis) <= tolerance
                }) else { continue }
            } else {
                // 半支桨通常只有原长度的一半且中心偏向一片叶。除长度下限外，
                // 中心明显变化时还要求形状更实心，避免把另一片叶当成整支。
                let shift = Self.horizontalDistance(c, a.centre)
                guard shift <= 0.25 * oldLength else { continue }
                let oldSolidity = Self.med(kept.map { $0.solidity })
                let solidity = Self.med(group.map { $0.solidity })
                guard shift <= 0.02 || (solidity >= 0.75 && solidity >= oldSolidity + 0.10) else { continue }
            }
            return group
        }
        return nil
    }

    public mutating func location() -> PropLocation? {
        let replacement = challenge()
        var pool = replacement ?? kept
        guard pool.count >= minDetections else { return nil }
        if anchor == nil && replacement == nil {
            // 至少八次互相一致，并占当前检测的六成；少数过长结果不再决定首次固定。
            pool = consistentGroup(kept)
            guard pool.count >= minDetections, pool.count * 5 >= kept.count * 3 else { return nil }
        }
        let c0 = SIMD3<Float>(Self.med(pool.map { $0.centre.x }), Self.med(pool.map { $0.centre.y }), Self.med(pool.map { $0.centre.z }))
        let inl = pool.filter { simd_length($0.centre - c0) <= inlierRadius }
        guard inl.count >= minDetections else { return nil }
        let c = SIMD3<Float>(Self.med(inl.map { $0.centre.x }), c0.y, Self.med(inl.map { $0.centre.z }))
        // 两端相对中心的水平向量，取主方向。
        var sxx: Float = 0, sxz: Float = 0, szz: Float = 0
        for d in inl {
            for e in [d.end1 - c, d.end2 - c] { sxx += e.x * e.x; sxz += e.x * e.z; szz += e.z * e.z }
        }
        let theta = 0.5 * atan2(2 * sxz, sxx - szz)
        var axis = SIMD3<Float>(cos(theta), 0, sin(theta))
        let ref = lastAxis ?? (abs(axis.x) >= abs(axis.z) ? SIMD3<Float>(1, 0, 0) : SIMD3<Float>(0, 0, 1))
        if simd_dot(axis, ref) < 0 { axis = -axis }
        lastAxis = axis
        var reach: [Float] = []
        for d in inl { reach.append(abs(simd_dot(d.end1 - c, axis))); reach.append(abs(simd_dot(d.end2 - c, axis))) }
        let loc = PropLocation(centre: c, axis: axis, radius: Self.med(reach), detections: inl.count)
        // 新的一组也通过中心检查后才替换，不能因候选不足而清掉已有位置。
        if replacement != nil {
            kept = inl
            recent = []
            anchor = loc
            reanchored += 1
        } else if anchor == nil {
            kept = inl
            anchor = loc
        }
        return loc
    }
}

// MARK: 视角覆盖

public struct CoverageBand {
    public let name: String
    public let elMin: Float
    public let elMax: Float
    public let sectors: Int
    public let targetEl: Int
}

public struct CoverageGrid {
    /// 低、中、高三圈在前，平视圈放在最后：这样旧版手机发来的三圈数据下标不变。
    /// 高圈接近俯视，方位角的差别小，分格放宽到 30°。
    /// 平视圈（仰角 −12° 到 12°）只在桨垫高（翻面采集时下面垫着罐子）时要求：贴着桌面放时看不到桨的下面，仰角低于 12° 的画面
    /// 与桌面掠射，按颜色也分不准，所以不计。垫高后从平视和略低于桨的方向看，桨的上下两条边都在画面里，前后缘的高度两边都有约束。
    /// 2026-09-22 Andy 提出加这一圈。更低的角度（−12° 以下）桌面挡着，拍不到，不设。
    public static let bands: [CoverageBand] = [
        CoverageBand(name: "低圈", elMin: 12, elMax: 35, sectors: 24, targetEl: 25),
        CoverageBand(name: "中圈", elMin: 35, elMax: 58, sectors: 24, targetEl: 45),
        CoverageBand(name: "高圈", elMin: 58, elMax: 90.01, sectors: 12, targetEl: 70),
        CoverageBand(name: "平视圈", elMin: -12, elMax: 12, sectors: 24, targetEl: 0),
    ]
    /// 平视圈的下标。
    public static let levelBand = 3
    public var minFrames = 3
    /// 桨是否垫高了。决定平视圈要不要求、仰角多低算"太低"。
    public var raised = false
    public private(set) var counts: [[Int]] = CoverageGrid.bands.map { [Int](repeating: 0, count: $0.sectors) }

    public init() {}

    public static func band(forElevation el: Float) -> Int? {
        bands.firstIndex { el >= $0.elMin && el < $0.elMax }
    }

    /// 这一圈这次要不要求。
    public func isRequired(band: Int) -> Bool { raised || band != Self.levelBand }
    public var requiredBands: [Int] { (0..<Self.bands.count).filter { isRequired(band: $0) } }
    /// 计入覆盖的最低仰角（度）。
    public static func minElevation(raised: Bool) -> Float { raised ? bands[levelBand].elMin : bands[0].elMin }

    public static func sector(forAzimuth az: Float, band: Int) -> Int {
        let n = bands[band].sectors
        var a = az.truncatingRemainder(dividingBy: 360)
        if a < 0 { a += 360 }
        return min(n - 1, Int(a / (360 / Float(n))))
    }

    public mutating func add(az: Float, el: Float) {
        guard let b = Self.band(forElevation: el) else { return }
        counts[b][Self.sector(forAzimuth: az, band: b)] += 1
    }

    public func covered(band: Int, sector: Int) -> Bool { counts[band][sector] >= minFrames }

    public func coveredDegrees(band: Int) -> Int {
        let n = Self.bands[band].sectors
        return counts[band].filter { $0 >= minFrames }.count * 360 / n
    }

    public func missingDegrees(band: Int) -> Int { 360 - coveredDegrees(band: band) }

    public var fractionCovered: Double {
        let total = requiredBands.reduce(0) { $0 + Self.bands[$1].sectors }
        let done = requiredBands.reduce(0) { $0 + counts[$1].filter { $0 >= minFrames }.count }
        return Double(done) / Double(max(total, 1))
    }

    /// 某一圈还缺的方位范围（度，桨的桌面坐标系里，起点含、终点不含），相邻的缺格合并。
    public func missingRanges(band: Int) -> [(from: Int, to: Int)] {
        let n = Self.bands[band].sectors, step = 360 / n
        let miss = (0..<n).map { !covered(band: band, sector: $0) }
        guard miss.contains(true) else { return [] }
        guard miss.contains(false) else { return [(0, 360)] }
        var out: [(Int, Int)] = []
        let start = (0..<n).first { miss[$0] && !miss[($0 + n - 1) % n] }!
        var i = 0
        while i < n {
            let s = (start + i) % n
            if miss[s] {
                var len = 0
                while len < n, miss[(s + len) % n] { len += 1 }
                out.append((s * step, ((s + len) % n) * step == 0 ? 360 : ((s + len) % n) * step))
                i += len
            } else {
                i += 1
            }
        }
        return out
    }

    /// 由高到低列出要求的各圈。
    public var summaryText: String {
        let order = requiredBands.sorted { Self.bands[$0].elMin > Self.bands[$1].elMin }
        return "已覆盖：" + order.map { "\(Self.bands[$0].name) \(coveredDegrees(band: $0))°" }.joined(separator: "，")
    }
}

// MARK: 测厚度用的低仰角带（2026-09-28）

/// 截面厚度靠同一帧上、下两条切线的间距量，只有视线几乎沿着该站弦线的帧可用（notes/workflow_lab/2026-09-28_convex_section/
/// reselect/REPORT.md 4.4 节）。这类帧落在桨两侧、垂直于展向的低仰角一带里，四环的分格保证不了它们每次都有，
/// 也不管同一格里的帧是不是来自不同的经过，所以另设这一组分格。四环不变，这组分格单独统计、单独显示。
/// 数值由 9-23 正、反面两次采集的可用单帧反推（DESIGN.md §13.32），还没有用新采集验证。
///
/// - 方位：以展向为 0°，两侧各一个扇区，中心 90° 与 270°，各宽 ±25°。由桨的 180° 对称，每一侧只对一片桨叶有用
///   （弦线朝相机升高的那一片），哪一片取决于翻面和转向，采集时不知道，所以两侧都要；两侧合起来就是两片桨叶。
///   9-23 的可用单帧按这里的方位（手机定的展向）在 56° 到 109° 与 250° 到 278° 之间（10% 到 90% 分位）。
/// - 仰角：按手机定的桨心算，5° 到 47°，分六段，每段 7°。2026-10-05 由 5° 到 33°（四段）加上 33° 到 40°、40° 到 47° 两段：
///   量截面形状要视线贴着弦线，这个仰角约等于该站的桨叶角，11x9 从 0.30R 的 41° 到 0.90R 的 14°，到 33° 为止只够得着 0.5R 以外。
///   下面"各站可用帧"和下移 3° 的依据是 9-23 的数据，只覆盖原来的四段；新加的两段还没有采集验证。
///   原来四段的说明：报告 4.4 节写的 8° 到 35° 是按流水线的桨心算的，
///   同一帧按手机的桨心算低约 3°（两次采集、两侧都是低 2.5° 到 4.7°），所以整体下移 3°。10-03 查明原因：流水线的桨系原点放在桨中间高度以下 15 mm（PLANE_BELOW），
///   手机的桨心在中间高度，是坐标约定的差，不是手机定错；三视角定位后按新桨心重算，差仍为 2.2° 到 3.1°（DESIGN §13.34），所以保留下移。
///   各站可用帧（按手机的桨心）大致在：r/R 0.8 到 0.9 为 6° 到 13°，0.5 到 0.6 为 8° 到 25°，0.3 为 25° 到 32°。
///   一个固定仰角只对上桨叶角相近的几站，所以分段，并要求每一段仰角都有几次独立经过。
/// - 独立经过：同一段经过里连续帧的误差相近，帧多不等于样本多（同一段内离散约 0.11 mm，段与段之间约 0.25 mm）。
///   所以一格变绿看"段"数：计入的相机位置落进这一格时，如果这一格没有正在进行的一段，就开始新的一段；相机（不论这一帧计入与否）
///   离开这一格超过边界 2°（仰角）或 5°（方位）时这一段结束。一段里有 minFramesPerPass（3）个计入的位置、
///   而且这些位置的仰角最高与最低相差至少 minElSpan（4°，格高 7°）才算数（2026-10-08 加，任务 H）：绕圈时横着经过一格、
///   或停在一格里不动，仰角几乎不变，每站只在一个仰角上取样，对测厚度没有用。够 3 个位置、仰角差不到 4° 就离开的一段不计数，
///   记在 rejected 里，引擎写一条 counted 为 false 的 thickness_pass 事件。
///   一格要 minPasses（5）段：每站要约 10 段（两片桨叶合计），每一侧只对一片桨叶有用，从低到高抬一次对每一站算一段，
///   所以每侧每格 5 段时每站两侧合计约 10 段。计入的位置之间至少隔 5 mm，与四环相同。
/// - 一帧计入的条件与四环相同（追踪正常、模糊不超过上限、整支桨在画面里、不太远），只是不按"太低"排除：
///   这一带最低到 5°，比四环计入的最低仰角 12°（桨贴着桌面时）低。
public struct ThicknessBand {
    public let elMin: Float
    public let elMax: Float
}

public struct ThicknessGrid {
    /// 两侧扇区的中心方位（度，桨的桌面坐标系，0° 沿展向）与半宽。
    public static let sideCentres: [Float] = [90, 270]
    public static let halfWidth: Float = 25
    /// 六段仰角，由低到高（2026-10-05 加后两段；两侧共 12 格，下标 = 侧 × 6 + 段）。
    public static let bands: [ThicknessBand] = [
        ThicknessBand(elMin: 5, elMax: 12), ThicknessBand(elMin: 12, elMax: 19),
        ThicknessBand(elMin: 19, elMax: 26), ThicknessBand(elMin: 26, elMax: 33),
        ThicknessBand(elMin: 33, elMax: 40), ThicknessBand(elMin: 40, elMax: 47),
    ]
    public static var cellCount: Int { sideCentres.count * bands.count }
    /// 离开一格的判据：超出这一格的边界这么多（度）才算离开，防止在边界上来回抖动时一段算成几段。
    public static let elMargin: Float = 2
    public static let azMargin: Float = 5
    public static var elMin: Float { bands.first!.elMin }
    public static var elMax: Float { bands.last!.elMax }

    public var minPasses = 5
    public var minFramesPerPass = 3
    /// 一段里计入位置的仰角范围（最高减最低）至少这么多度才算数（2026-10-08）。判据二选一时选了它而不是"从下沿进、上沿出"：
    /// 它直接量这一段有没有在不同仰角上取样，抬到中途折返、在最高或最低一格里掉头（不越过边界外 2°）也能算，抬过 4° 当场就能算数，
    /// 不必等离开；"下沿进上沿出"在最高、最低一格要越过 49° 或低于 3° 才算，按现在"抬到约 47° 后放低"的提示永远不算。
    /// 设为 0 就是原来的做法（只看位置数）。
    public var minElSpan: Float = 4
    public var minSpacing: Float = 0.005
    /// 各格计入的相机位置数、够数的段数；下标 = 侧 × 段数 + 段。
    public private(set) var frames = [Int](repeating: 0, count: ThicknessGrid.cellCount)
    public private(set) var passes = [Int](repeating: 0, count: ThicknessGrid.cellCount)
    /// 各格不计数的段数：够 minFramesPerPass 个位置、仰角范围不到 minElSpan 就离开了（横着经过或停着不动）。
    public private(set) var rejected = [Int](repeating: 0, count: ThicknessGrid.cellCount)
    /// 上一次 observe 里结束、不计数的段（格、位置数、仰角范围），给引擎写事件用；每次 observe 先清空。
    public private(set) var lastRejected: [(cell: Int, frames: Int, elSpan: Float)] = []
    private var open = [Bool](repeating: false, count: ThicknessGrid.cellCount)
    private var current = [Int](repeating: 0, count: ThicknessGrid.cellCount)
    private var credited = [Bool](repeating: false, count: ThicknessGrid.cellCount)
    private var elLo = [Float](repeating: 0, count: ThicknessGrid.cellCount)
    private var elHi = [Float](repeating: 0, count: ThicknessGrid.cellCount)
    private var lastCounted: SIMD3<Float>?

    public init() {}

    public static func cellIndex(side: Int, band: Int) -> Int { side * bands.count + band }
    public static func side(ofCell c: Int) -> Int { c / bands.count }
    public static func band(ofCell c: Int) -> Int { c % bands.count }

    /// 方位差，结果在 −180° 到 180°。
    static func azDiff(_ a: Float, _ b: Float) -> Float {
        var d = (a - b).truncatingRemainder(dividingBy: 360)
        if d >= 180 { d -= 360 }
        if d < -180 { d += 360 }
        return d
    }

    /// 相机在哪一侧的扇区里（放宽 margin 度）；不在任何一侧时为 nil。
    public static func side(forAzimuth az: Float, margin: Float = 0) -> Int? {
        sideCentres.firstIndex { abs(azDiff(az, $0)) < halfWidth + margin }
    }

    /// 相机离得最近的一侧（不管在不在扇区里）：方位 0° 到 180° 是第 0 侧，其余是第 1 侧。
    public static func nearestSide(forAzimuth az: Float) -> Int {
        abs(azDiff(az, sideCentres[0])) <= abs(azDiff(az, sideCentres[1])) ? 0 : 1
    }

    public static func band(forElevation el: Float) -> Int? {
        bands.firstIndex { el >= $0.elMin && el < $0.elMax }
    }

    public static func cell(az: Float, el: Float) -> Int? {
        guard let s = side(forAzimuth: az), let b = band(forElevation: el) else { return nil }
        return cellIndex(side: s, band: b)
    }

    static func inside(_ c: Int, az: Float, el: Float, margin: Bool) -> Bool {
        let b = bands[band(ofCell: c)]
        let em: Float = margin ? elMargin : 0, am: Float = margin ? azMargin : 0
        return el >= b.elMin - em && el < b.elMax + em && abs(azDiff(az, sideCentres[side(ofCell: c)])) < halfWidth + am
    }

    /// 每一帧（追踪正常、桨的位置已知）都调用。counted：这一帧按计入条件算可以计入（不含"太低"）。
    /// 返回这一帧让哪一格的一段刚够数（够 minFramesPerPass 个位置且仰角范围够 minElSpan），没有时为 nil。
    /// 这一帧让哪些格的一段结束而不计数，见 lastRejected。
    @discardableResult
    public mutating func observe(az: Float, el: Float, position: SIMD3<Float>, counted: Bool) -> Int? {
        lastRejected.removeAll()
        for c in 0..<Self.cellCount where open[c] && !Self.inside(c, az: az, el: el, margin: true) {
            open[c] = false
            if !credited[c] && current[c] >= minFramesPerPass {
                rejected[c] += 1
                lastRejected.append((c, current[c], elHi[c] - elLo[c]))
            }
        }
        guard counted, let c = Self.cell(az: az, el: el) else { return nil }
        if let last = lastCounted, simd_length(last - position) < minSpacing { return nil }
        lastCounted = position
        if !open[c] { open[c] = true; current[c] = 0; credited[c] = false; elLo[c] = el; elHi[c] = el }
        current[c] += 1
        frames[c] += 1
        elLo[c] = min(elLo[c], el); elHi[c] = max(elHi[c], el)
        if !credited[c] && current[c] >= minFramesPerPass && elHi[c] - elLo[c] >= minElSpan {
            credited[c] = true
            passes[c] += 1
            return c
        }
        return nil
    }

    /// 这一段现在有几个计入的位置（这一格没有正在进行的一段时为 0）。
    public func currentFrames(_ c: Int) -> Int { open[c] ? current[c] : 0 }
    /// 这一段计入位置的仰角范围（度；没有正在进行的一段时为 0）。
    public func currentElSpan(_ c: Int) -> Float { open[c] ? elHi[c] - elLo[c] : 0 }
    /// 这一段是否已经算数。
    public func currentCredited(_ c: Int) -> Bool { open[c] && credited[c] }
    public func done(_ c: Int) -> Bool { passes[c] >= minPasses }
    public var cellsDone: Int { (0..<Self.cellCount).filter { done($0) }.count }
    public var complete: Bool { cellsDone == Self.cellCount }
    /// 某一侧还缺的仰角段（由低到高）。
    public func missingBands(side s: Int) -> [Int] {
        (0..<Self.bands.count).filter { !done(Self.cellIndex(side: s, band: $0)) }
    }

    /// 仰角段的文字，例如"8° 到 15°"。
    public static func bandText(_ b: Int) -> String { "\(Int(bands[b].elMin))° 到 \(Int(bands[b].elMax))°" }

    /// 几段仰角合起来的文字：相邻的连成一段，例如 [0, 1, 3] → "8° 到 22°、29° 到 36°"。
    public static func bandsText(_ list: [Int]) -> String {
        var parts: [String] = []
        var i = 0
        let s = list.sorted()
        while i < s.count {
            var j = i
            while j + 1 < s.count, s[j + 1] == s[j] + 1 { j += 1 }
            parts.append("\(Int(bands[s[i]].elMin))° 到 \(Int(bands[s[j]].elMax))°")
            i = j + 1
        }
        return parts.joined(separator: "、")
    }

    public var summaryText: String { "测厚度的格 \(cellsDone)/\(Self.cellCount)" }

    /// 写进 coverage.json 的 thickness 一节。Python 端 tabletop.coverage_report 的 thickness 一节同一口径。
    public func summary() -> [String: Any] {
        let cells: [[String: Any]] = (0..<Self.cellCount).map { c in
            let s = Self.side(ofCell: c), b = Self.bands[Self.band(ofCell: c)]
            return ["side": s, "azimuth_deg": [Double(Self.sideCentres[s] - Self.halfWidth), Double(Self.sideCentres[s] + Self.halfWidth)],
                    "elevation_deg": [Double(b.elMin), Double(b.elMax)], "frames": frames[c], "passes": passes[c],
                    "rejected_passes": rejected[c], "done": done(c)]
        }
        return ["side_centres_deg": Self.sideCentres.map(Double.init), "half_width_deg": Double(Self.halfWidth),
                "elevation_bands_deg": Self.bands.map { [Double($0.elMin), Double($0.elMax)] },
                "leave_margin_deg": ["elevation": Double(Self.elMargin), "azimuth": Double(Self.azMargin)],
                "min_passes": minPasses, "min_frames_per_pass": minFramesPerPass, "min_el_span_deg": Double(minElSpan),
                "cells_done": cellsDone, "cells": cells]
    }
}

/// 一帧画面能否计入覆盖。
public struct ViewAssessment {
    public var az: Float
    public var el: Float
    public var distance: Float
    public var wholePropInFrame: Bool
    public var tooFar: Bool
    public var tooLow: Bool
    public var blurOK: Bool
    /// 桨在画面里顺着短边方向，而且长到短边放不下或只能勉强放下：这时应把手机转 90°，让桨顺着画面长边。
    /// 画面的长边就是手机的长边，所以这个判断与界面是横屏还是竖屏无关。
    public var shouldRotatePhone = false
    public var qualifies: Bool { wholePropInFrame && !tooFar && !tooLow && blurOK }
    /// 不看仰角的计入条件：测厚度的格子（ThicknessGrid，5° 到 47°）用它。那组格子最低到 5°，比四环的"太低"还低，所以不看 tooLow；
    /// 仰角上限由那组格子自己的分段管，这里不设。
    public var countable: Bool { wholePropInFrame && !tooFar && blurOK }

    public init(az: Float, el: Float, distance: Float, wholePropInFrame: Bool, tooFar: Bool, tooLow: Bool, blurOK: Bool,
                shouldRotatePhone: Bool = false) {
        self.az = az; self.el = el; self.distance = distance
        self.wholePropInFrame = wholePropInFrame; self.tooFar = tooFar; self.tooLow = tooLow; self.blurOK = blurOK
        self.shouldRotatePhone = shouldRotatePhone
    }
}

/// 最近一次解板位姿的结果（覆盖图判定用，2026-10-25）。
public struct BoardSight: Equatable {
    public var time: Double
    public var markers: Int
    public var rmsPx: Float
    public init(time: Double, markers: Int, rmsPx: Float) { self.time = time; self.markers = markers; self.rmsPx = rmsPx }
}

/// 板位姿判定 board_gate_v1 不合格的原因（2026-11-20）；rawValue 与流水线 board_poses.json 的 rejection_reason 相同。
public enum BoardGateReason: String, CaseIterable {
    case fewMarkers = "insufficient_markers"
    case pnpFailed = "pnp_failed"
    case rmsExceeded = "reprojection_rms_exceeded"
    case cameraBelowBoard = "camera_below_board"
}

/// 一帧按 board_gate_v1 判定的结果（Core/Sources/Board/BoardGate.swift 算出；这里只放结果，引擎与回放不依赖 OpenCV）。
public struct BoardGateOutcome: Equatable {
    public var reason: BoardGateReason?
    public var markers: Int
    /// 原图像素的重投影 RMS；没解出位姿时为 nil
    public var rmsPx: Double?
    public var ok: Bool { reason == nil }
    public init(reason: BoardGateReason?, markers: Int, rmsPx: Double?) { self.reason = reason; self.markers = markers; self.rmsPx = rmsPx }
}

public enum GuideLogic {
    /// 规则名与常数（SessionMeta.swift 的 BoardGateSpec.v1，与 BoardGate.swift、流水线 board_gate.py 相同）。
    public static var boardGateName: String { BoardGateSpec.v1.name }
    public static var boardGateMinMarkers: Int { BoardGateSpec.v1.min_markers }
    public static var boardGateMaxRmsPx: Double { BoardGateSpec.v1.max_rms_px }

    /// board_gate_v1 不合格时提示栏的话（2026-11-20）：按原因给方向。
    /// 标记不够：低仰角（30° 以下）或已知的板有一角落到画面下沿以外时，说“镜头略朝下，让桨在画面上部、标记板在画面下部，离桨心约 40 cm”；
    /// 其余说让标记板多进画面。残差超门槛：主要是运动模糊（README §4.7b：模糊越大残差越大），说拿稳、慢一点，不说“离近一点”。
    /// boardBelowFrame：已知的板按这一帧的相机投影，有角在画面下沿以外（不知道时为 false）。
    public static func boardGateHint(_ o: BoardGateOutcome?, el: Float, boardBelowFrame: Bool = false) -> String {
        guard let o else { return "这一帧还没有判定标记板位姿，不计入覆盖：拿稳一点" }
        let low = "镜头略朝下，让桨在画面上部、标记板在画面下部，离桨心约 40 cm"
        switch o.reason {
        case nil:
            return ""
        case .fewMarkers?:
            let head = "这一帧看到的标记不够（\(o.markers) 个，要 \(boardGateMinMarkers) 个），不计入覆盖："
            if boardBelowFrame { return head + "标记板落到画面下沿以外了，" + low }
            if el < 30 { return head + low }
            return head + "让标记板多进画面一些，不要用手或桨挡住标记"
        case .pnpFailed?:
            return "这一帧解不出标记板位姿，不计入覆盖：让更多标记进画面，拿稳"
        case .rmsExceeded?:
            let r = o.rmsPx.map { String(format: "%.1f", $0) } ?? "?"
            return "这一帧的标记板位姿不准（残差 \(r) px，门槛 \(String(format: "%.0f", boardGateMaxRmsPx))），不计入覆盖：拿稳，移动再慢一点"
        case .cameraBelowBoard?:
            return "这一帧相机低于板面，不计入覆盖：把手机抬到桌面以上"
        }
    }

    /// 2026-10-25 的旧规则（最近 0.6 秒内一次 1/4 灰度图解算、8 px），引擎 2026-11-20 起不用，只留给回放作改前对照。
    /// 一帧要在最近 maxAge 秒内有一次解出不少于 minMarkers 个标记、重投影 RMS 不超过 maxRmsPx 的板位姿才计入。
    public static func boardGate(sight: BoardSight?, now: Double, minMarkers: Int = 4, maxRmsPx: Float = 8, maxAge: Double = 0.6)
        -> (ok: Bool, reason: String?) {
        guard let s = sight, now - s.time <= maxAge else {
            return (false, "这一帧没有解出标记板位姿，不计入覆盖：让标记板进入画面")
        }
        if s.markers < minMarkers {
            return (false, "这一帧看不到足够的标记（\(s.markers) 个，要 \(minMarkers) 个），不计入覆盖：让标记板多进画面一些")
        }
        if !(s.rmsPx <= maxRmsPx) {
            return (false, "这一帧的标记板位姿不准（残差 \(String(format: "%.1f", s.rmsPx)) px，门槛 \(String(format: "%.0f", maxRmsPx))），不计入覆盖：拿稳、离近一点")
        }
        return (true, nil)
    }

    /// 一帧计入覆盖时估计运动模糊的上限（像素）。2026-09-24 由 5 收紧到 3：两份整圈采集的模糊中位 7 到 9 像素、
    /// 流水线选出的帧 2 到 3 像素；Andy 定模糊由 App 判定，不靠使用者自己掌握速度。
    public static let blurLimitPx: Float = 3

    /// 界面上一直显示的当前模糊估计，两端共用。
    public static func blurText(_ px: Double) -> String {
        String(format: "估计模糊 %.1f 像素（上限 %.0f）", px, Double(blurLimitPx))
    }

    /// 超过上限时的警告，没超过时为空串。两端共用。
    public static func blurWarning(_ px: Double?) -> String {
        guard let px, px > Double(blurLimitPx) else { return "" }
        return String(format: "移动太快：估计模糊 %.1f 像素，超过上限 %.0f，这段画面不计入", px, Double(blurLimitPx))
    }

    /// 从型号里读标称半径（米）。"APC 11x5 Sport" → 11 英寸 → 0.1397。读不出或不在 3–40 英寸之内返回 nil。
    public static func nominalRadius(fromModel model: String) -> Float? {
        guard let r = model.range(of: #"(\d+(?:\.\d+)?)\s*[xX×]"#, options: .regularExpression) else { return nil }
        let digits = model[r].prefix { $0.isNumber || $0 == "." }
        guard let inches = Float(digits), inches >= 3, inches <= 40 else { return nil }
        return inches * 0.0254 / 2
    }

    /// 包住整支桨的盒子在桨的桌面坐标系里的半长、半宽与高（米）。
    public static func boxSize(radius: Float) -> (halfLength: Float, halfWidth: Float, height: Float) {
        (radius * 1.04, radius * 0.14 + 0.006, 0.035)
    }

    public static func boxCorners(_ loc: PropLocation, radius: Float) -> [SIMD3<Float>] {
        let s = boxSize(radius: radius)
        var out: [SIMD3<Float>] = []
        // 竖直位置（2026-10-10，Andy 指出框偏高）：贴着桌面时 centre 在桌面上，框从桌面往上；桨垫高时 centre 是正面量得的桨中间高度
        // （上下沿的中点），原来框底放在这个高度、再往上 35 mm，桨贴着框的底边、框的上面 25 mm 是空的，看着偏高；改为以中间高度为中心。
        let z0: Float = loc.aboveBoard > 0.02 ? -0.5 * s.height : 0
        for z in [z0, z0 + s.height] {
            for (a, b) in [(-1, -1), (1, -1), (1, 1), (-1, 1)] {
                out.append(loc.centre + Float(a) * s.halfLength * loc.axis + Float(b) * s.halfWidth * loc.side + SIMD3<Float>(0, z, 0))
            }
        }
        return out
    }

    /// radius：标称半径已知时用标称值，否则用估计值。blurPx 为 nil 时不按模糊筛选。
    public static func assess(camera: GuideCamera, location: PropLocation, radius: Float, blurPx: Float?,
                              maxBlurPx: Float = GuideLogic.blurLimitPx, raised: Bool = false) -> ViewAssessment {
        let a = location.viewAngles(from: camera.position)
        let margin = 0.01 * Float(camera.width)
        var inside = true
        for p in boxCorners(location, radius: radius) {
            guard let q = camera.project(p),
                  q.u >= margin, q.u <= Float(camera.width) - 1 - margin,
                  q.v >= margin, q.v <= Float(camera.height) - 1 - margin else { inside = false; break }
        }
        // 太远：正对着看时整支桨不到画面宽度的四成。
        let tooFar = a.distance > 5 * radius * camera.fx / Float(camera.width)
        // 两个叶尖在画面里的连线：顺着短边（v 方向），而且在这个距离上正对着看时会超过短边的六成。
        var rotate = false
        if let t1 = camera.project(location.centre + radius * location.axis),
           let t2 = camera.project(location.centre - radius * location.axis) {
            let du = abs(t1.u - t2.u), dv = abs(t1.v - t2.v)
            rotate = dv > du && dv > 0.6 * Float(camera.height)
        }
        return ViewAssessment(az: a.az, el: a.el, distance: a.distance, wholePropInFrame: inside, tooFar: tooFar,
                              tooLow: a.el < CoverageGrid.minElevation(raised: raised), blurOK: blurPx.map { $0 <= maxBlurPx } ?? true,
                              shouldRotatePhone: rotate)
    }

    /// 估计的运动模糊（像素）：曝光时间里画面移动的距离，由相邻两帧的相机位姿算。
    /// 桨的位置已知时，取桨心与两个叶尖这三点在画面里的实际移动，三者取大：绕着桨走的时候相机的平移和转动对桨的影响大部分互相抵消，
    /// 这样算的就是桨本身糊了多少。位置未知时按"平移速度 / 物距 + 角速度"的上限估计，物距取 0.25 m。
    /// 2026-09-21 第一次真机实时采集的数据上：旧的上限估计中位 5.5 像素、48% 的帧不超过 5 像素；按桨上三点算中位 3.4 像素、61%。
    public static func motionBlur(previous: GuideCamera, current: GuideCamera, dt: Double, exposure: Double,
                                  location: PropLocation?, radius: Float?) -> Double? {
        guard dt > 0.001, dt < 0.2, exposure > 0 else { return nil }
        if let loc = location {
            let r = radius ?? loc.radius
            var worst: Float = -1
            for p in [loc.centre, loc.centre + r * loc.axis, loc.centre - r * loc.axis] {
                guard let a = previous.project(p), let b = current.project(p) else { continue }
                worst = max(worst, ((a.u - b.u) * (a.u - b.u) + (a.v - b.v) * (a.v - b.v)).squareRoot())
            }
            if worst >= 0 {
                let blur = exposure * Double(worst) / dt
                return blur.isFinite ? blur : nil
            }
        }
        let dp = simd_length(current.position - previous.position)
        let rel = simd_mul(simd_inverse(previous.transform), current.transform)
        let tr = rel.columns.0.x + rel.columns.1.y + rel.columns.2.z
        let ang = acos(max(-1, min(1, (tr - 1) / 2)))
        let dist = max(0.1, location.map { simd_length(current.position - $0.centre) } ?? 0.25)
        let blur = exposure * (Double(dp) / dt * Double(current.fx) / Double(dist) + Double(ang) / dt * Double(current.fx))
        return blur.isFinite ? blur : nil
    }

    /// 这一帧为什么计入或不计入，几个字，给只留相机画面时的小窗用。
    /// thickness 不为 nil、四环都已够时，相机在测厚度的格子里就说这一格的进度。
    public static func brief(grid: CoverageGrid, view: ViewAssessment, thickness: ThicknessGrid? = nil) -> String {
        if !view.wholePropInFrame { return view.shouldRotatePhone ? "把手机转 90°" : "桨要全在画面里" }
        if view.tooFar { return "太远" }
        if let t = thickness, grid.fractionCovered >= 1, let c = ThicknessGrid.cell(az: view.az, el: view.el) {
            if !t.done(c) {
                if !view.blurOK { return "移动太快" }
                // 2026-10-08：位置数够了、仰角范围还不够 4° 时，说这一段还要竖向抬多少
                if t.currentFrames(c) >= t.minFramesPerPass && !t.currentCredited(c) && t.minElSpan > 0 {
                    return "测厚度 \(t.passes[c])/\(t.minPasses) 段，本段要竖向抬，已抬 \(Int(t.currentElSpan(c)))°/\(Int(t.minElSpan))°"
                }
                return "测厚度 \(t.passes[c])/\(t.minPasses) 段，本段 \(min(t.currentFrames(c), t.minFramesPerPass))/\(t.minFramesPerPass)"
            }
            if view.tooLow { return "测厚度这一格已够" }
        }
        if view.tooLow { return "太低" }
        if !view.blurOK { return "移动太快" }
        guard let b = CoverageGrid.band(forElevation: view.el), grid.isRequired(band: b) else { return "" }
        let s = CoverageGrid.sector(forAzimuth: view.az, band: b)
        if grid.covered(band: b, sector: s) { return "这一格已够，换位置" }
        return "正在记录 \(grid.counts[b][s])/\(grid.minFrames)，慢慢移动"
    }

    /// 闪光灯按位姿触发时第 3 步（绕圈）要加的两句（2026-10-05，Andy 定）：闪光灯在镜头一侧，手机转 180° 后光从另一侧来，
    /// 同一个方位能得到两个不同的光照方向；低圈离得近，桨上被闪光灯照亮得多。距离原定 20 cm 以内，任务 C 算出 20 cm 放不下整支
    /// 11 英寸桨（各方位最近 0.215 到 0.30 m），整支桨不在画面里闪光灯不会触发，改为约 25 cm、整支桨刚好在画面里。
    public static let torchTurnText = "每绕完一圈，把手机转 180° 再绕下一圈，让闪光灯换到镜头的另一侧"
    public static let torchLowRingText = "低圈离桨约 25 cm，整支桨刚好在画面里"
    public static var torchLapHint: String { "闪光灯：" + torchTurnText + "；" + torchLowRingText }

    /// 下一步提示。方位角增大的方向是操作者的右手边。
    /// thickness 不为 nil 时加上测厚度的格子。四环没够时提示照旧（测厚度的格子照样计数，覆盖图上照样画）；
    /// 四环都够了以后是"第 4 步"：相机在这组格子里时说这一格和这一侧的进度，不在时说怎么去补。
    /// torch：闪光灯按位姿触发（2026-10-05）。为真时在低圈的提示后加“低圈离桨约 25 cm”，一圈够了要换圈时加“先把手机转 180°”。
    /// 明暗格的记到情况（2026-10-10 加，给提示用）：pairs 各格已记到的开关帧对数，minPairs 每格要几对，ringSectors 各环格数。
    public struct TorchCells {
        public var pairs: [Int]
        public var minPairs: Int
        public var ringSectors: [Int]
        public init(pairs: [Int], minPairs: Int, ringSectors: [Int]) {
            self.pairs = pairs; self.minPairs = max(1, minPairs); self.ringSectors = ringSectors
        }
        public func done(_ c: Int) -> Bool { c < pairs.count && pairs[c] >= minPairs }
        public var missing: Int { (0..<pairs.count).filter { !done($0) }.count }
        /// 四环第 band 圈、方位 az 处所在的明暗格（平视圈为 nil）。
        public func cell(band: Int, az: Float) -> Int? {
            guard band < ringSectors.count, band < CoverageGrid.levelBand else { return nil }
            var a = Double(az.truncatingRemainder(dividingBy: 360))
            if a < 0 { a += 360 }
            let start = ringSectors.prefix(band).reduce(0, +)
            return start + min(ringSectors[band] - 1, Int(a / (360.0 / Double(ringSectors[band]))))
        }
        /// 还没记到的格，按环列出方位范围，最多 6 格。
        public var missingText: String {
            var parts: [String] = [], n = 0
            var start = 0
            for (r, ns) in ringSectors.enumerated() {
                let name = r < CoverageGrid.bands.count ? CoverageGrid.bands[r].name : "第 \(r + 1) 环"
                var ranges: [String] = []
                for k in 0..<ns where !done(start + k) {
                    n += 1
                    if n <= 6 { ranges.append("\(k * 360 / ns)°–\((k + 1) * 360 / ns)°") }
                }
                if !ranges.isEmpty { parts.append(name + " " + ranges.joined(separator: "、")) }
                start += ns
            }
            return parts.joined(separator: "，") + (n > 6 ? " 等" : "")
        }
    }

    public static func hint(grid: CoverageGrid, view: ViewAssessment, thickness: ThicknessGrid? = nil, torch: Bool = false,
                            torchCells: TorchCells? = nil) -> String {
        if !view.wholePropInFrame {
            return view.shouldRotatePhone ? "桨横在画面短边方向放不下：把手机转 90°，让桨顺着画面长边" : "整支桨要留在画面里，框线不要出画面"
        }
        if view.tooFar { return view.shouldRotatePhone ? "太远。把手机转 90°，让桨顺着画面长边，再靠近" : "太远，请靠近" }
        if let t = thickness, !t.complete, grid.fractionCovered >= 1 {
            guard let c = ThicknessGrid.cell(az: view.az, el: view.el) else {
                if !view.blurOK { return "移动太快，这些画面不计入" }
                return thicknessHint(t, view: view, ringsDone: true)
            }
            let side = ThicknessGrid.side(ofCell: c), b = ThicknessGrid.band(ofCell: c)
            let here = t.missingBands(side: side), there = t.missingBands(side: 1 - side)
            if !view.blurOK { return "测厚度：移动太快，这些画面不计入，抬得再慢一点" }
            if !t.done(c) {
                // 只在这一侧还缺的仰角范围里来回（2026-10-05 分成六段后，低处已够时不必每次放回 5°）
                let span = thicknessSpan(here)
                return "测厚度（仰角 \(ThicknessGrid.bandText(b))）：这一格已有 \(t.passes[c])/\(t.minPasses) 段。继续慢慢抬高，"
                    + "抬到约 \(span.hi)° 后放低到约 \(span.lo)° 再抬一次，每竖向抬过一次算一段，横着绕过不算"
            }
            if !here.isEmpty {
                return "测厚度：仰角 \(ThicknessGrid.bandText(b)) 已够。这一侧还缺仰角 \(ThicknessGrid.bandsText(here))"
                    + heightText(here, distance: view.distance)
            }
            return "测厚度：这一侧已够。绕到桨的对面（隔着桨与现在相对的一侧），同样在侧面从低到高抬；对面还缺仰角 "
                + ThicknessGrid.bandsText(there)
        }
        if view.tooLow { return grid.raised ? "太低，抬高到与桨差不多的高度" : "太低，抬高到离桌面约 25°" }
        if !view.blurOK { return "移动太快，这些画面不计入" }
        let bands = CoverageGrid.bands
        guard let b = CoverageGrid.band(forElevation: view.el), grid.isRequired(band: b) else { return grid.summaryText }
        let n = bands[b].sectors, step = 360 / n
        let s = CoverageGrid.sector(forAzimuth: view.az, band: b)
        let near = torch && b == 0 ? "；" + torchLowRingText : ""
        // 2026-10-10（Andy 定）：这一格位置够了、这里的明暗格还没记到：先停下等开灯，没记到的格不算完成、覆盖图上不标绿
        if let tc = torchCells, grid.covered(band: b, sector: s), let c = tc.cell(band: b, az: view.az), !tc.done(c) {
            return "\(bands[b].name)：这个方位的位置已够，闪光灯还没记到。停约半秒不动，整支桨留在画面里，等开灯后再继续绕"
        }
        if grid.missingDegrees(band: b) > 0 {
            if !grid.covered(band: b, sector: s) { return "\(bands[b].name)：这个角度正在记录，继续慢慢绕" + near }
            var right = 1, left = 1
            while right < n, grid.covered(band: b, sector: (s + right) % n) { right += 1 }
            while left < n, grid.covered(band: b, sector: (s - left + n) % n) { left += 1 }
            let side = right <= left ? "右" : "左"
            return "\(bands[b].name)还缺 \(grid.missingDegrees(band: b))°，最近的缺口在\(side)侧约 \(min(right, left) * step)°" + near
        }
        let rest = grid.requiredBands.filter { grid.missingDegrees(band: $0) > 0 }
        guard let worst = rest.max(by: { grid.missingDegrees(band: $0) < grid.missingDegrees(band: $1) }) else {
            if let t = thickness, !t.complete { return thicknessHint(t, view: view, ringsDone: true) }
            if let tc = torchCells, tc.missing > 0 {
                return "四环与测厚度都已够。闪光灯还缺 \(tc.missing) 格：" + tc.missingText + "。到那一格停约半秒、整支桨留在画面里，等开灯"
            }
            return "需要的角度都已覆盖，可以结束"
        }
        let move = bands[worst].targetEl < bands[b].targetEl ? "放低" : "抬高"
        let turn = torch ? "。闪光灯：先把手机转 180°，让闪光灯换到镜头的另一侧，再绕这一圈" + (worst == 0 ? "，" + torchLowRingText : "") : ""
        return "\(bands[b].name)已够。\(bands[worst].name)还缺 \(grid.missingDegrees(band: worst))°，请把手机\(move)到约 \(bands[worst].targetEl)°" + turn
    }

    /// 仰角段对应的镜头比桨心高多少（按现在到桨心的距离），例如"（镜头比桨高约 4 到 9 cm）"。
    static func heightText(_ list: [Int], distance: Float) -> String {
        guard let lo = list.min(), let hi = list.max(), distance > 0.05 else { return "" }
        func cm(_ el: Float) -> Int { Int((distance * sin(el * .pi / 180) * 100).rounded()) }
        return "（镜头比桨高约 \(cm(ThicknessGrid.bands[lo].elMin)) 到 \(cm(ThicknessGrid.bands[hi].elMax)) cm）"
    }

    /// 还缺的仰角段从最低一段的下沿到最高一段的上沿（整度数）；list 为空时是整组格子的范围。
    static func thicknessSpan(_ list: [Int]) -> (lo: Int, hi: Int) {
        guard let a = list.min(), let b = list.max() else { return (Int(ThicknessGrid.elMin), Int(ThicknessGrid.elMax)) }
        return (Int(ThicknessGrid.bands[a].elMin), Int(ThicknessGrid.bands[b].elMax))
    }

    /// 相机不在测厚度的格子里时，怎么去补这组格子。ringsDone：四环已够。
    public static func thicknessHint(_ t: ThicknessGrid, view: ViewAssessment, ringsDone: Bool) -> String {
        let near = ThicknessGrid.nearestSide(forAzimuth: view.az)
        let here = t.missingBands(side: near), there = t.missingBands(side: 1 - near)
        let lead = ringsDone ? "四环已够。还要测厚度：" : "测厚度："
        let need = (here.isEmpty ? "这一侧已够" : "这一侧还缺仰角 \(ThicknessGrid.bandsText(here))")
            + "，" + (there.isEmpty ? "对面已够" : "对面还缺仰角 \(ThicknessGrid.bandsText(there))")
        // 抬的范围只取这一侧还缺的仰角（2026-10-05 起；原来总是整组 5° 到 33°）
        let (lo, hi) = thicknessSpan(here)
        if here.isEmpty {
            return lead + "绕到桨的对面（隔着桨与现在相对的一侧），在侧面从低到高慢慢抬。" + need
        }
        if ThicknessGrid.side(forAzimuth: view.az) == nil {
            return lead + "走到桨的侧面，正对桨的中段、与桨垂直（左右差 \(Int(ThicknessGrid.halfWidth))° 以内），"
                + "镜头从约 \(lo)° 慢慢抬到约 \(hi)°" + heightText(here, distance: view.distance) + "。" + need
        }
        let move = view.el >= Float(hi) ? "放低到约 \(lo)°，再慢慢抬到约 \(hi)°"
            : view.el < Float(lo) ? "抬高到约 \(lo)°，再慢慢抬到约 \(hi)°" : "慢慢抬到约 \(hi)°，再放低到约 \(lo)°"
        return lead + "这一侧的位置对了，把手机" + move + heightText(here, distance: view.distance) + "。" + need
    }
}

/// 记下计入覆盖的相机位置；桨的位置更新后按新位置重算分格。
/// 测厚度的格子（ThicknessGrid）要知道相机什么时候离开一格，所以另记每一帧的相机位置（相邻两条至少隔 2 mm）和这一帧能否计入，
/// 重算时按顺序再过一遍。
public struct CoverageTracker {
    public private(set) var grid = CoverageGrid()
    public private(set) var positions: [SIMD3<Float>] = []
    public private(set) var thickness = ThicknessGrid()
    private var observations: [(position: SIMD3<Float>, counted: Bool)] = []
    private var reference: PropLocation?
    public var minSpacing: Float = 0.005
    public var raised: Bool {
        get { grid.raised }
        set { grid.raised = newValue }
    }

    public init() {}

    public mutating func add(position: SIMD3<Float>, location: PropLocation) {
        if let last = positions.last, simd_length(last - position) < minSpacing { return }
        positions.append(position)
        if needsRebuild(location) {
            rebuild(location)
        } else {
            let a = reference!.viewAngles(from: position)
            grid.add(az: a.az, el: a.el)
        }
    }

    /// 每一帧（追踪正常、桨的位置已知）调用一次，给测厚度的格子用。counted：这一帧可以计入（ViewAssessment.countable，且会保存）。
    /// 返回这一帧让哪一格的一段刚够数，没有时为 nil。
    @discardableResult
    public mutating func observe(position: SIMD3<Float>, location: PropLocation, counted: Bool) -> Int? {
        if needsRebuild(location) { rebuild(location) }
        // 记录只为重算用：不计入、离上一条不到 2 mm 的不记，省内存（重算时差别在 0.4° 以内）
        if counted || observations.last.map({ $0.counted || simd_length($0.position - position) >= 0.002 }) ?? true {
            observations.append((position, counted))
        }
        let a = reference!.viewAngles(from: position)
        return thickness.observe(az: a.az, el: a.el, position: position, counted: counted)
    }

    /// 位置变动超过 10 mm、高度变动超过 3 mm 或展向变动超过 3° 时，按新的位置重算全部分格。
    /// 高度另设 3 mm（2026-10-03）：板模式定下后按低角度的上下沿修正中间高度，每次改 3 mm 以上；
    /// 30 cm 处 3 mm 约是仰角 0.6°，测厚度的格子按仰角分段，高度变了要重算。
    public mutating func relocate(_ location: PropLocation) {
        if needsRebuild(location) { rebuild(location) }
    }

    private func needsRebuild(_ loc: PropLocation) -> Bool {
        guard let r = reference else { return true }
        return simd_length(r.centre - loc.centre) > 0.01 || abs(r.centre.y - loc.centre.y) > 0.003
            || abs(simd_dot(r.axis, loc.axis)) < 0.9986
    }

    private mutating func rebuild(_ loc: PropLocation) {
        var ref = loc
        if let r = reference, simd_dot(r.axis, loc.axis) < 0 { ref.axis = -loc.axis }
        reference = ref
        var g = CoverageGrid()
        g.minFrames = grid.minFrames
        g.raised = grid.raised
        for p in positions {
            let a = ref.viewAngles(from: p)
            g.add(az: a.az, el: a.el)
        }
        grid = g
        var t = ThicknessGrid()
        t.minPasses = thickness.minPasses
        t.minFramesPerPass = thickness.minFramesPerPass
        t.minElSpan = thickness.minElSpan
        for o in observations {
            let a = ref.viewAngles(from: o.position)
            t.observe(az: a.az, el: a.el, position: o.position, counted: o.counted)
        }
        thickness = t
    }
}

// MARK: - 板模式找桨（桌面上有 iPad 显示的标记板，2026-09-23）

// 2026-09-23 第一次带 iPad 标记板的真机试采里，按颜色找桨全程没有定住（coverage.json：找桨 133 次、成功 75 次、没有定位）。
// 两种颜色判据都假设桌面是单一颜色、桨是唯一的中性色物体：黑白板让饱和度判据直接跳过（范围内饱和度中位 26 到 38，低于 40 的门槛），
// 色度判据把板当成桌面、把棕色桌面当成物体，掩码反了。会话 meta.json 的 pose_source 为 board 时改用下面的做法，不用颜色判据：
//
// 1. 找板：画面里最亮的一大块是板。白格、6 mm 白边和间隙连成一片，黑格是其中的洞；板外是黑（2026-09-23 起）或中灰（旧数据）。
//    亮度阈值从最亮处往下试几档；桨横在板上会把白格分成几块，所以从最大的亮块出发，把拼上去以后仍不超过板大小的亮块并进来。
//    凸包投到水平面上，外接矩形的两边要像 230×174 mm 的板（85% 到 112%），亮的部分占凸包的 25% 到 85%，凸包不碰画面边；
//    凸包里还要有至少 12 个四周被亮格围住、大小像一个标记（22 mm 见方的 0.25 到 2.5 倍）的暗块。只看大小和亮的比例时，
//    9-22 那份没有板的数据里有 60 次把白色充电宝、地板上的亮斑当成了板。
// 2. 板面高度：同一个图形投到不同高度的水平面上，是以相机为中心的位似，所以按板的已知尺寸可以反推板面高度，多帧取中位数。
//    9-23 的数据上它比 LiDAR 定的桌面高约 10 mm（iPad 的厚度），与 ArUco 解出的板面相差约 1 mm。
//    2026-10-03 起不再以 LiDAR 定的桌面高度为前提：桌上杂物多时桌面高度求不出，找板就一直不开始。找板用的投影平面先按画面中间的
//    LiDAR 点高度的中位数估计（BoardGuide.planeGuess，量不到时按相机下方 0.45 m）；在这个平面上找不到像板的亮块时，
//    按亮块的大小反推它所在的高度再判断（BoardDetector 的 rescale）。板找到后立刻用按尺寸反推的板面高度。LiDAR 桌面高度只写进汇总。
// 3. 桨心：默认在板中心的正上方（README 要求把桨或瓶子放在板中央），半径用型号里的标称半径（用标记板时型号必填）。
// 4. 桨的方向：板周围亮度介于黑格与白格之间、饱和度低的像素是桨（瓶子是彩色的，不算），取最大一块，
//    另一片桨叶被毂或瓶盖隔开时把与它共线的块并进来，沿长轴分段取中线。
// 5. 采集前定位分三个视角（2026-10-03，Andy 定；原来是“从桨的两侧斜看、按中线一致性定高”，求得的高度偏向上表面，
//    而且要绕到对面，桌子靠墙时做不到）：
//    第 1 步 正上方：板定下（完整看到 4 次、板中心一致），再分出 6 条方向一致的中线、其中 3 条是从正上方附近（仰角 60° 以上）看的。
//    第 2 步 低角度：正前方（与展向垂直，仰角 3° 到 28°）量桨的上下沿，得中间高度；一端（沿展向，仰角 3° 到 18°）量弦向宽度，
//    并核对中间高度。做法见下面“低角度量桨的上下沿”一节。三个都通过才定下；定下的桨心在正前方量到的中间高度上，
//    水平位置是板中心加上各条中线在这个高度上的垂向偏移。
//    定下前先给暂定位置（完整看到板 4 次就给）：高度按正前方量到的，没量到时按 LiDAR（板中心上方的九成分位减 5 mm），
//    都没有时贴着板面；方向有 3 条以上中线时按中线，之前按板的长边。
//    定下后：仰角 20° 以下的正前方画面继续量，最近 7 次（至少 5 次）的中位数与现在的差超过 3 mm 就改高度，覆盖统计按新位置重算。
// 6. 板已知之后不必再看到整块板（2026-09-23 晚加）：16:45 那次操作者压低手机以后，板的下边一直被画面底边切掉，
//    找板全部失败，中线也就没有了。板中心、板面高度和长边方向定下后，每一帧把板的外形按当前相机投到画面里当范围，
//    在范围里找桨的中线；为了不把桌上的笔、线当成桨，范围限在板外形放大 1.4 倍以内，中线方向要与已有中线相差 20° 以内。
//    LiDAR 高度也照样累计。
// 7. 找板失败分原因（看不到亮块、亮块不像板、板被画面边缘切掉、板被挡住一部分、亮块比板大、看不清标记），
//    提示按原因写；另按手机离板面的高度判断太近、太远。亮块投到板面上的大小与距离无关（投影按米算），所以太近、太远看高度，不看亮块大小。
//
// 限制：桨心不在板中心时框沿桨的长度方向会偏（垂直方向由中线修正）；桨的颜色接近黑格或白格时分不出中线；
// 板被挡住一大半、或整块板始终没有完整进过画面时找不到板。

/// 一帧里看到的板。
public struct BoardSighting {
    public var camera: SIMD3<Float>
    /// 板的外接矩形中心投到 planeY 高度的水平面上（世界系 x、z，米）。
    public var centre: SIMD2<Float>
    public var planeY: Float
    /// 板长边方向（世界系 x、z，单位向量）。
    public var longDir: SIMD2<Float>
    /// 在 planeY 上量得的长边与短边（米）。
    public var long: Float
    public var short: Float
    /// 按板的已知尺寸反推的板面高度（世界 Y，米）；两边比例与板不符（有边被挡住）时为 nil。
    public var sizePlaneY: Float?
    /// 小图上亮块的凸包（像素）。
    public var hull: [SIMD2<Float>]
    public var threshold: Float
    public var fill: Float

    /// 板中心投到另一个高度 y 的平面上：以相机为中心的位似。
    public func centre(atY y: Float) -> SIMD2<Float> {
        let c = SIMD2<Float>(camera.x, camera.z)
        return c + (camera.y - y) / (camera.y - planeY) * (centre - c)
    }
}

/// 重新锚定用的一次板位姿（2026-10-04 加）：这一帧解出的标记板原点（板中心）在当时 ARKit 世界系里的位置与朝向。
/// iPhone 与 Mac 端由 Core/Sources/Board/BoardAnchorSolver.swift（OpenCV ArUco + PnP，与流水线 board.py 同一做法）在缩小的灰度图上解；
/// 回放程序从流水线导出的文件读。本文件不依赖 OpenCV，只用这个结果。
public struct BoardAnchorSighting {
    public var time: Double
    /// 板原点（板中心、标记所在的屏幕面）的世界坐标（米）
    public var origin: SIMD3<Float>
    /// 板 x 轴（标记的列方向）与法向（朝屏幕外）的世界方向，单位向量
    public var xAxis: SIMD3<Float>
    public var normal: SIMD3<Float>
    /// 用到的标记数、重投影 RMS（折算到原图像素）
    public var markers: Int
    public var rmsPx: Float
    public init(time: Double, origin: SIMD3<Float>, xAxis: SIMD3<Float>, normal: SIMD3<Float>, markers: Int, rmsPx: Float) {
        self.time = time; self.origin = origin; self.xAxis = xAxis; self.normal = normal; self.markers = markers; self.rmsPx = rmsPx
    }
}

/// 一帧里分出的桨的中线。视线都在世界系。
public struct PropLineSighting {
    public var camera: SIMD3<Float>
    /// 中线上两点的视线。
    public var ray1: SIMD3<Float>
    public var ray2: SIMD3<Float>
    /// 分出的两端的视线：只作记录，没有型号时用来估半径；叶尖常分不全，不用于定高。
    public var tip1: SIMD3<Float>
    public var tip2: SIMD3<Float>
    /// 小图上中线的一点、方向（单位向量）、分出的长与宽（像素）。
    public var point: SIMD2<Float>
    public var dir: SIMD2<Float>
    public var lengthPx: Float
    public var widthPx: Float
    public var areaCells: Int
    /// 分出这条中线时用的桨的饱和度上限（2026-10-10 加）：等于 BoardDetector.maxPropSaturation 是按原规则分出的，更大是暖色灯光下放宽后分出的；
    /// 合成的记录为 0。
    public var satCap: Int = 0

    /// 视线与水平面 y 的交点（x、z）。视线不朝下或平面不在相机下方时返回 nil。
    static func hit(_ camera: SIMD3<Float>, _ ray: SIMD3<Float>, _ y: Float) -> SIMD2<Float>? {
        guard ray.y < -1e-6, camera.y - y > 0.01 else { return nil }
        let t = (y - camera.y) / ray.y
        return SIMD2(camera.x + t * ray.x, camera.z + t * ray.z)
    }
}

/// 找板失败的原因。几个候选亮块各有不同的原因时，取最像板的那一个的原因（rank 大的）。
public enum BoardDetectFailure: String, Error, CaseIterable {
    case lookingAway            // 光轴没有朝向桌面
    case noBrightBlob           // 画面里没有够大的亮块（iPad 没显示板、太暗，或板不在画面里）
    case notBoardLike           // 有亮块，但大小、形状或亮暗比例不像板，里面也没有几个像标记的暗块
    case tooLarge               // 亮块里有标记，但投到板面上比板大：板和旁边的白色东西连成了一片
    case fewMarkers             // 亮块大小、形状像板，但里面像标记的暗块不够：太远、画面模糊或反光
    case tooSmall               // 亮块里有标记、不碰画面边，但投到板面上比板小：板被挡住了一部分
    case cutByEdge              // 亮块里有标记，但碰到画面边：板被画面边缘切掉了

    var rank: Int {
        switch self {
        case .lookingAway, .noBrightBlob: return 0
        case .notBoardLike: return 1
        case .tooLarge: return 2
        case .fewMarkers: return 3
        case .tooSmall: return 4
        case .cutByEdge: return 5
        }
    }
}

/// 二值图的连通块（8 邻接）。extremes 是每行最左、最右的点，求凸包用。
struct GuideBlob {
    var area: Int
    var extremes: [SIMD2<Float>]
    var pixels: [Int32]

    static func find(_ mask: [UInt8], _ w: Int, _ h: Int, minArea: Int, keepPixels: Bool = false) -> [GuideBlob] {
        var label = [Bool](repeating: false, count: w * h)
        var rowMin = [Int](repeating: Int.max, count: h), rowMax = [Int](repeating: -1, count: h)
        var stack: [Int] = []
        var out: [GuideBlob] = []
        for start in 0..<(w * h) where mask[start] == 1 && !label[start] {
            label[start] = true
            stack.removeAll(keepingCapacity: true)
            stack.append(start)
            var area = 0
            var rows: [Int] = []
            var px: [Int32] = []
            while let k = stack.popLast() {
                area += 1
                let x = k % w, y = k / w
                if rowMax[y] < 0 { rows.append(y) }
                rowMin[y] = min(rowMin[y], x); rowMax[y] = max(rowMax[y], x)
                if keepPixels { px.append(Int32(k)) }
                for dy in -1...1 {
                    for dx in -1...1 where dx != 0 || dy != 0 {
                        let xx = x + dx, yy = y + dy
                        guard xx >= 0, xx < w, yy >= 0, yy < h else { continue }
                        let kk = yy * w + xx
                        if mask[kk] == 1, !label[kk] { label[kk] = true; stack.append(kk) }
                    }
                }
            }
            var ext: [SIMD2<Float>] = []
            ext.reserveCapacity(rows.count * 2)
            for y in rows {
                ext.append(SIMD2(Float(rowMin[y]), Float(y)))
                if rowMax[y] != rowMin[y] { ext.append(SIMD2(Float(rowMax[y]), Float(y))) }
                rowMin[y] = Int.max; rowMax[y] = -1
            }
            if area >= minArea { out.append(GuideBlob(area: area, extremes: ext, pixels: px)) }
        }
        return out
    }
}

/// 在一帧的彩色小图里找板与桨的中线。
public struct BoardDetector {
    /// 含白边的板的尺寸（米）。
    public var boardWidth: Float
    public var boardHeight: Float
    /// 投到平面上的外接矩形两边相对板的允许范围。
    public var sizeRange: ClosedRange<Float> = 0.85...1.12
    /// 亮的部分占凸包的比例：板是白格加黑格，白的部分约四成到六成。
    public var fillRange: ClosedRange<Float> = 0.25...0.85
    /// 亮度阈值：从最亮处往下这么多级依次试。
    public var drops: [Float] = [12, 25, 40, 60, 85]
    /// 凸包里至少要有这么多个像标记的暗块（板上 48 个，桨和瓶子挡住一部分）。
    public var minMarkerHoles = 12
    /// 找板失败时，亮块里有这么多个像标记的暗块就算“是板，只是被切掉、挡住或连上了别的东西”，提示按这几种原因写。
    /// 16:45 的会话里被画面底边切掉的板数到 9 到 41 个（一成分位 20）；9-22 没有板的会话里别的亮块数到的九成分位是 15 到 23，
    /// 所以取与完整的板相同的 12：提示偶尔会把别的亮块说成被切掉的板，但不会因此认成板。
    public var minPartialMarkerHoles = 12
    public var markerMM: Float = 22
    /// 找桨的范围：板的凸包绕中心放大这么多倍（叶尖伸出板外）。
    public var propSearchGrow: Float = 1.4
    /// 桨的饱和度上限（与 OpenCV 的 HSV 饱和度同一定义）。9-23 的数据上桨 30 到 50，棕色桌面 120 以上，瓶子是彩色的。
    public var maxPropSaturation = 70
    /// 暖色灯光下放宽饱和度上限（2026-10-10 加）：按 maxPropSaturation 找不到桨时，取板外形与放大范围之间（主要是桌面）亮度在桨的范围里的
    /// 像素的饱和度中位数 s，上限改为 min(maxPropSaturationRelaxed, propSaturationOfTable × s) 再找一次；桌面像素不足 200 个或新上限不比原来高时不找。
    /// 10-09 夜里暖色灯光的会话：桨叶 126 到 149、木桌面 251（原上限把桨叶整体排除，正上方一直没通过，框没有重新锚定）；
    /// 10-04 日光：桨叶 59、米色桌面 86（0.7 × 86 = 60 不比 70 高，不放宽）；9-23：桨 30 到 50、棕色桌面 120 以上。
    public var maxPropSaturationRelaxed = 200
    public var propSaturationOfTable: Float = 0.7
    /// 桨的亮度范围：在板内暗、亮两级（一成与九成分位）之间的这一段。9-23 的数据上黑格约 38、白格约 254、桨 73 到 110。
    public var propLumaRange: ClosedRange<Float> = 0.12...0.75

    public init(board: BoardSpec) {
        let m = board.margin_mm
        boardWidth = Float(Double(board.cols) * board.marker_mm + Double(board.cols - 1) * board.gap_mm + 2 * m) / 1000
        boardHeight = Float(Double(board.rows) * board.marker_mm + Double(board.rows - 1) * board.gap_mm + 2 * m) / 1000
    }

    /// 每格 3 个字节 R、G、B 的小图 → 亮度（BT.601）。
    public static func luma(_ rgb: [UInt8], count: Int) -> [Float] {
        var out = [Float](repeating: 0, count: count)
        for k in 0..<count {
            out[k] = 0.299 * Float(rgb[3 * k]) + 0.587 * Float(rgb[3 * k + 1]) + 0.114 * Float(rgb[3 * k + 2])
        }
        return out
    }

    /// 凸包投到水平面 y 上，求外接矩形（世界 x、z）。
    func planeRect(_ hull: [SIMD2<Float>], _ cam: GuideCamera, _ y: Float) -> PropDetector.MinRect? {
        var pts: [SIMD2<Float>] = []
        pts.reserveCapacity(hull.count)
        for p in hull {
            guard let q = cam.hitTable(u: p.x, v: p.y, tableY: y) else { return nil }
            pts.append(SIMD2(q.x, q.z))
        }
        let hh = PropDetector.convexHull(pts)
        guard hh.count >= 3 else { return nil }
        return PropDetector.minAreaRect(hh)
    }

    /// luma：行主序亮度小图；camera 的内参对应原图；planeY：投影用的水平面（板面高度求出之前是估计值，见 BoardGuide.planeGuess）。
    /// planeKnown 为 false（板面高度还没按板的尺寸反推出来）时，在 planeY 上找不到像板的亮块，就按亮块的大小反推它所在的高度再判断
    /// （2026-10-03 加，不再依赖 LiDAR 定的桌面高度）。失败时返回原因（BoardDetectFailure），提示按原因写。
    public func detectBoard(luma: [Float], width w: Int, height h: Int, camera: GuideCamera, planeY: Float, planeKnown: Bool = true)
        -> Result<BoardSighting, BoardDetectFailure> {
        detectBoardDiagnosed(luma: luma, width: w, height: h, camera: camera, planeY: planeY, planeKnown: planeKnown).result
    }

    /// 同 detectBoard，另给出失败原因对应的那个亮块里数到几个像标记的暗块（没数时为 -1），检查判据用。
    public func detectBoardDiagnosed(luma: [Float], width w: Int, height h: Int, camera: GuideCamera, planeY: Float, planeKnown: Bool = true)
        -> (result: Result<BoardSighting, BoardDetectFailure>, markers: Int) {
        guard luma.count == w * h, camera.forward.y < -0.34, camera.position.y - planeY > 0.05 else { return (.failure(.lookingAway), -1) }
        let cam = camera.scaled(toWidth: w, height: h)
        var hist = [Int](repeating: 0, count: 256)
        for v in luma { hist[min(255, max(0, Int(v)))] += 1 }
        var acc = 0, top: Float = 255
        for v in stride(from: 255, through: 0, by: -1) {
            acc += hist[v]
            if acc * 200 >= w * h { top = Float(v); break }            // 99.5% 分位
        }
        let maxW = sizeRange.upperBound * boardWidth, maxH = sizeRange.upperBound * boardHeight
        var best: (sighting: BoardSighting, score: Float)?
        // 失败时报告的原因：各候选里最像板的那个（rank 大），同样的原因取面积大的
        var fail: (reason: BoardDetectFailure, area: Int, markers: Int) = (.noBrightBlob, 0, -1)
        func note(_ r: BoardDetectFailure, _ area: Int, _ markers: Int = -1) {
            if r.rank > fail.reason.rank || (r.rank == fail.reason.rank && area > fail.area) { fail = (r, area, markers) }
        }
        func holes(_ hull: [SIMD2<Float>], _ rect: PropDetector.MinRect, _ thr: Float) -> Int {
            let markerPx = PropDetector.polygonArea(hull) * (markerMM / 1000) * (markerMM / 1000) / max(rect.long * rect.short, 1e-6)
            return Self.markerHoles(luma, w, h, hull: hull, brightThreshold: thr, markerAreaPx: markerPx)
        }
        // rescale：板面高度未知、在 planeY 上没找到时再试一遍。同一个图形投到不同高度的水平面上是以相机为中心的位似，
        // 所以先在 planeY 上把亮块并好（大小放宽到 1.6 倍），再按板的面积反推这一块所在的高度，在那个高度上照常检查形状、亮的比例和标记。
        // 大小本身这时不再起筛选作用，靠两边比例、亮的比例和标记数；离相机 0.12 到 1.2 m 以外的不要。
        func attempt(rescale: Bool) {
        for drop in drops {
            let thr = top - drop
            guard thr > 60 else { break }
            var mask = [UInt8](repeating: 0, count: w * h)
            for k in 0..<(w * h) where luma[k] >= thr { mask[k] = 1 }
            var blobs = GuideBlob.find(mask, w, h, minArea: 20)
            blobs.sort { $0.area > $1.area }
            if blobs.count > 40 { blobs.removeLast(blobs.count - 40) }
            for s in 0..<min(3, blobs.count) where blobs[s].area >= 150 {
                var hull = PropDetector.convexHull(blobs[s].extremes)
                var planeY = planeY
                guard hull.count >= 3, var rect = planeRect(hull, cam, planeY) else { continue }
                var area = blobs[s].area
                let grow: Float = rescale ? 1.6 : 1
                if !rescale, rect.long > maxW || rect.short > maxH {
                    let k = holes(hull, rect, thr)
                    note(k >= minPartialMarkerHoles ? .tooLarge : .notBoardLike, area, k)
                    continue
                }
                // 桨把白格分成几块：拼上去以后仍不超过板大小的亮块并进来。
                for (j, o) in blobs.enumerated() where j != s && o.area * 100 >= blobs[s].area {
                    let h2 = PropDetector.convexHull(hull + o.extremes)
                    guard let r2 = planeRect(h2, cam, planeY), r2.long <= grow * maxW, r2.short <= grow * maxH else { continue }
                    hull = h2; rect = r2; area += o.area
                }
                if rescale {
                    let k = (rect.long * rect.short / (boardWidth * boardHeight)).squareRoot()
                    let y2 = camera.position.y - (camera.position.y - planeY) / max(k, 1e-3)
                    let above = camera.position.y - y2
                    guard k > 0.1, above >= 0.12, above <= 1.2, let r2 = planeRect(hull, cam, y2) else { note(.notBoardLike, area); continue }
                    planeY = y2; rect = r2
                }
                let fill = Float(area) / max(PropDetector.polygonArea(hull), 1)
                let touches = hull.contains { $0.x <= 1 || $0.y <= 1 || $0.x >= Float(w - 2) || $0.y >= Float(h - 2) }
                if touches {
                    let k = holes(hull, rect, thr)
                    note(k >= minPartialMarkerHoles ? .cutByEdge : .notBoardLike, area, k)
                    continue
                }
                if rect.long < sizeRange.lowerBound * boardWidth || rect.short < sizeRange.lowerBound * boardHeight {
                    let k = holes(hull, rect, thr)
                    note(k >= minPartialMarkerHoles ? .tooSmall : .notBoardLike, area, k)
                    continue
                }
                guard fillRange.contains(fill) else { note(.notBoardLike, area); continue }
                let score = abs(rect.long / boardWidth - 1) + abs(rect.short / boardHeight - 1)
                guard best == nil || score < best!.score else { continue }
                // 标记：凸包里四周被亮格围住、大小像一个标记的暗块
                let k = holes(hull, rect, thr)
                guard k >= minMarkerHoles else { note(.fewMarkers, area, k); continue }
                var sizeY: Float?
                let ratio = (rect.long / boardWidth) / (rect.short / boardHeight)
                if abs(ratio - 1) < 0.03 {
                    let k = (rect.long * rect.short / (boardWidth * boardHeight)).squareRoot()
                    sizeY = camera.position.y - (camera.position.y - planeY) / k
                }
                best = (BoardSighting(camera: camera.position, centre: rect.centre, planeY: planeY, longDir: rect.dir,
                                      long: rect.long, short: rect.short, sizePlaneY: sizeY, hull: hull, threshold: thr, fill: fill), score)
            }
            if let b = best, b.score < 0.06 { break }
        }
        }
        attempt(rescale: false)
        if best == nil, !planeKnown { attempt(rescale: true) }
        guard let b = best else { return (.failure(fail.reason), fail.markers) }
        return (.success(b.sighting), -1)
    }

    /// 凸包里像标记的暗块数：比暗级与亮度阈值的中点还暗、不碰凸包边、面积为一个标记的 0.25 到 2.5 倍。
    /// 暗级取凸包里亮度的一成分位。标记之间的亮缝把各个标记分开；模糊的边缘是中间亮度，不会把相邻标记连起来。
    static func markerHoles(_ luma: [Float], _ w: Int, _ h: Int, hull: [SIMD2<Float>], brightThreshold: Float, markerAreaPx: Float) -> Int {
        let rows = polygonRows(hull, w, h)
        var hist = [Int](repeating: 0, count: 256), n = 0
        for (y, r) in rows.enumerated() {
            guard let r else { continue }
            for x in r.0...r.1 { hist[min(255, max(0, Int(luma[y * w + x])))] += 1; n += 1 }
        }
        guard n >= 100 else { return 0 }
        let darkThr = 0.5 * (percentile(hist, n, 0.10) + brightThreshold)
        var mask = [UInt8](repeating: 0, count: w * h)
        var edge = [Bool](repeating: false, count: w * h)
        let firstRow = rows.firstIndex { $0 != nil } ?? 0, lastRow = rows.lastIndex { $0 != nil } ?? 0
        for (y, r) in rows.enumerated() {
            guard let r else { continue }
            for x in r.0...r.1 where luma[y * w + x] < darkThr {
                mask[y * w + x] = 1
                if x == r.0 || x == r.1 || y == firstRow || y == lastRow { edge[y * w + x] = true }
            }
        }
        var count = 0
        for b in GuideBlob.find(mask, w, h, minArea: max(3, Int(0.25 * markerAreaPx)), keepPixels: true)
            where Float(b.area) <= 2.5 * markerAreaPx && !b.pixels.contains(where: { edge[Int($0)] }) {
            count += 1
        }
        return count
    }

    /// 凸多边形在每一行（像素中心）覆盖的列范围；不覆盖的行为 nil。
    static func polygonRows(_ poly: [SIMD2<Float>], _ w: Int, _ h: Int) -> [(Int, Int)?] {
        var out = [(Int, Int)?](repeating: nil, count: h)
        guard poly.count >= 3 else { return out }
        let y0 = max(0, Int(poly.map { $0.y }.min()!.rounded(.up))), y1 = min(h - 1, Int(poly.map { $0.y }.max()!.rounded(.down)))
        guard y0 <= y1 else { return out }
        for y in y0...y1 {
            let fy = Float(y)
            var lo = Float.greatestFiniteMagnitude, hi = -Float.greatestFiniteMagnitude
            for i in 0..<poly.count {
                let a = poly[i], b = poly[(i + 1) % poly.count]
                if a.y == b.y {
                    if a.y == fy { lo = min(lo, a.x, b.x); hi = max(hi, a.x, b.x) }
                    continue
                }
                guard fy >= min(a.y, b.y), fy <= max(a.y, b.y) else { continue }
                let x = a.x + (fy - a.y) * (b.x - a.x) / (b.y - a.y)
                lo = min(lo, x); hi = max(hi, x)
            }
            let c0 = max(0, Int(lo.rounded(.up))), c1 = min(w - 1, Int(hi.rounded(.down)))
            if c0 <= c1 { out[y] = (c0, c1) }
        }
        return out
    }

    static func percentile(_ hist: [Int], _ n: Int, _ q: Float) -> Float {
        var acc = 0
        for v in 0..<hist.count {
            acc += hist[v]
            if Float(acc) >= q * Float(n) { return Float(v) }
        }
        return Float(hist.count - 1)
    }

    static func median(_ v: [Float]) -> Float {
        let s = v.sorted()
        return s[s.count / 2]
    }

    /// 在板周围找桨的中线。分不出时返回 nil。
    public func detectPropLine(rgb: [UInt8], luma: [Float], width w: Int, height h: Int, camera: GuideCamera,
                               board: BoardSighting) -> PropLineSighting? {
        detectPropLine(rgb: rgb, luma: luma, width: w, height: h, camera: camera, region: board.hull)
    }

    /// 在给定的板外形（小图像素坐标的凸多边形）周围找桨的中线。region 可以是这一帧认出的亮块凸包，
    /// 也可以是已知的板按当前相机投到画面里的四边形（可以有一部分在画面外）。分不出时返回 nil。
    public func detectPropLine(rgb: [UInt8], luma: [Float], width w: Int, height h: Int, camera: GuideCamera,
                               region: [SIMD2<Float>]) -> PropLineSighting? {
        guard rgb.count == w * h * 3, luma.count == w * h, region.count >= 3 else { return nil }
        let cam = camera.scaled(toWidth: w, height: h)
        // 板内暗、亮两级（只统计画面里的那一部分）
        var hist = [Int](repeating: 0, count: 256), n = 0
        for (y, r) in Self.polygonRows(region, w, h).enumerated() {
            guard let r else { continue }
            for x in r.0...r.1 { hist[min(255, max(0, Int(luma[y * w + x])))] += 1; n += 1 }
        }
        guard n >= 200 else { return nil }
        let dark = Self.percentile(hist, n, 0.10), white = Self.percentile(hist, n, 0.90)
        guard white - dark >= 60 else { return nil }
        let lo = dark + propLumaRange.lowerBound * (white - dark), hi = dark + propLumaRange.upperBound * (white - dark)
        // 板的凸包绕中心放大，叶尖伸出板外也在范围里
        var c = SIMD2<Float>(0, 0)
        for p in region { c += p }
        c /= Float(region.count)
        let grown = region.map { c + propSearchGrow * ($0 - c) }
        let boardRect = PropDetector.minAreaRect(region)
        if let s = propLine(rgb: rgb, luma: luma, w: w, h: h, cam: cam, camera: camera, grown: grown, boardRect: boardRect,
                            lo: lo, hi: hi, satCap: maxPropSaturation) { return s }
        // 2026-10-10：暖色灯光下灰色桨叶的饱和度会超过上限，按桌面（板外形与放大范围之间）的饱和度放宽一次再找
        guard let cap = relaxedSaturationCap(rgb: rgb, luma: luma, w: w, h: h, region: region, grown: grown, lo: lo, hi: hi) else { return nil }
        return propLine(rgb: rgb, luma: luma, w: w, h: h, cam: cam, camera: camera, grown: grown, boardRect: boardRect,
                        lo: lo, hi: hi, satCap: cap)
    }

    /// 放宽后的饱和度上限（2026-10-10）：板外形之外、放大范围之内、亮度在桨的范围里的像素（主要是桌面）的饱和度中位数乘 propSaturationOfTable，
    /// 不超过 maxPropSaturationRelaxed；像素不足 200 个或结果不比 maxPropSaturation 高时为 nil。
    func relaxedSaturationCap(rgb: [UInt8], luma: [Float], w: Int, h: Int, region: [SIMD2<Float>], grown: [SIMD2<Float>],
                              lo: Float, hi: Float) -> Int? {
        let inner = Self.polygonRows(region, w, h), outer = Self.polygonRows(grown, w, h)
        var sats: [Float] = []
        for y in 0..<h {
            guard let o = outer[y] else { continue }
            let i = inner[y]
            for x in o.0...o.1 {
                if let i, x >= i.0, x <= i.1 { continue }
                let k = y * w + x
                guard luma[k] > lo, luma[k] < hi else { continue }
                sats.append(Float(GuideColour.saturation(r: Int(rgb[3 * k]), g: Int(rgb[3 * k + 1]), b: Int(rgb[3 * k + 2]))))
            }
        }
        guard sats.count >= 200 else { return nil }
        let cap = Int(min(Float(maxPropSaturationRelaxed), propSaturationOfTable * Self.median(sats)))
        return cap > maxPropSaturation ? cap : nil
    }

    /// 在放大后的板范围里按亮度与饱和度分出桨、拟中线（detectPropLine 的后半段，2026-10-10 拆出以便换上限重找）。
    private func propLine(rgb: [UInt8], luma: [Float], w: Int, h: Int, cam: GuideCamera, camera: GuideCamera, grown: [SIMD2<Float>],
                          boardRect: PropDetector.MinRect, lo: Float, hi: Float, satCap: Int) -> PropLineSighting? {
        var mask = [UInt8](repeating: 0, count: w * h)
        for (y, r) in Self.polygonRows(grown, w, h).enumerated() {
            guard let r else { continue }
            for x in r.0...r.1 {
                let k = y * w + x
                guard luma[k] > lo, luma[k] < hi else { continue }
                if Int(GuideColour.saturation(r: Int(rgb[3 * k]), g: Int(rgb[3 * k + 1]), b: Int(rgb[3 * k + 2]))) < satCap {
                    mask[k] = 1
                }
            }
        }
        mask = PropDetector.open3x3(mask, w, h)
        let blobs = GuideBlob.find(mask, w, h, minArea: 15, keepPixels: true)
        guard let bi = blobs.indices.max(by: { blobs[$0].area < blobs[$1].area }), blobs[bi].area >= 40 else { return nil }
        var rect = PropDetector.minAreaRect(PropDetector.convexHull(blobs[bi].extremes))
        // 另一片桨叶被毂或瓶盖隔开时，与最大块共线的块并进来
        var pix = blobs[bi].pixels, ext = blobs[bi].extremes
        let n0 = SIMD2<Float>(-rect.dir.y, rect.dir.x)
        let band = max(3, 0.6 * rect.short)
        var merged = false
        for (j, b) in blobs.enumerated() where j != bi && b.area >= max(15, blobs[bi].area / 10) {
            let offs = b.pixels.map { k -> Float in
                abs(simd_dot(SIMD2(Float(Int(k) % w), Float(Int(k) / w)) - rect.centre, n0))
            }
            if Self.median(offs) <= band { pix += b.pixels; ext += b.extremes; merged = true }
        }
        if merged { rect = PropDetector.minAreaRect(PropDetector.convexHull(ext)) }
        guard rect.long >= 3 * max(rect.short, 1), rect.long >= 0.4 * boardRect.long else { return nil }
        // 中线：沿长轴分 24 段，每段取垂向坐标的中位数；再用各段的点稳健地拟直线（两两斜率的中位数）
        let d = rect.dir, nn = SIMD2<Float>(-d.y, d.x)
        var along = [Float](repeating: 0, count: pix.count), across = along
        var amin = Float.greatestFiniteMagnitude, amax = -Float.greatestFiniteMagnitude
        for (i, k) in pix.enumerated() {
            let p = SIMD2(Float(Int(k) % w), Float(Int(k) / w)) - rect.centre
            along[i] = simd_dot(p, d); across[i] = simd_dot(p, nn)
            amin = min(amin, along[i]); amax = max(amax, along[i])
        }
        let nb = 24
        let step = max((amax - amin) / Float(nb), 1e-3)
        var bins = [[Float]](repeating: [], count: nb)
        for i in 0..<pix.count { bins[min(nb - 1, Int((along[i] - amin) / step))].append(across[i]) }
        var centres: [SIMD2<Float>] = []
        for (j, b) in bins.enumerated() where b.count >= 3 { centres.append(SIMD2(amin + (Float(j) + 0.5) * step, Self.median(b))) }
        guard centres.count >= 6 else { return nil }
        var slopes: [Float] = []
        for p in 0..<centres.count {
            for q in (p + 1)..<centres.count where abs(centres[q].x - centres[p].x) > 0.25 * rect.long {
                slopes.append((centres[q].y - centres[p].y) / (centres[q].x - centres[p].x))
            }
        }
        let slope = slopes.isEmpty ? 0 : Self.median(slopes)
        let offset = Self.median(centres.map { $0.y - slope * $0.x })
        let p0 = rect.centre + offset * nn
        let dd = simd_normalize(d + slope * nn)
        var t0 = Float.greatestFiniteMagnitude, t1 = -Float.greatestFiniteMagnitude
        for k in pix {
            let t = simd_dot(SIMD2(Float(Int(k) % w), Float(Int(k) / w)) - p0, dd)
            t0 = min(t0, t); t1 = max(t1, t)
        }
        let q1 = p0 + 0.25 * rect.long * dd, q2 = p0 - 0.25 * rect.long * dd
        let e1 = p0 + t1 * dd, e2 = p0 + t0 * dd
        return PropLineSighting(camera: camera.position, ray1: cam.ray(u: q1.x, v: q1.y), ray2: cam.ray(u: q2.x, v: q2.y),
                                tip1: cam.ray(u: e1.x, v: e1.y), tip2: cam.ray(u: e2.x, v: e2.y),
                                point: p0, dir: dd, lengthPx: rect.long, widthPx: rect.short, areaCells: pix.count, satCap: satCap)
    }
}

// MARK: - 低角度量桨的上下沿（2026-10-03）

// 2026-10-03 Andy 定：采集前的定位改为三个视角：正上方、正前方低角度、一端低角度。
// 原来按各帧中线的一致性求桨高，俯视、斜看时中线偏向桨的上表面：9-23 两次会话手机定的桨高 103.5、111.5 mm，
// 回放里低角度量的中间高度是 99.8、105.4 mm（低 4 到 6 mm；DESIGN.md §13.34）。从低角度（仰角约 5° 到 25°）看过去，
// 桨在背景前的轮廓有上沿和下沿；
// 把上沿、下沿的视线投到过桨轴的竖直平面上，两者的中点就是桨在那一处的中间高度。上沿的切点在平面后方、下沿的切点在平面前方
// （或反过来），投影的偏差一正一负，取中点时抵消（截面关于弦的中点近似对称时）。
//
// 做法（ProfileSampler.run）：在量的竖直平面里取一组竖线（正前方：沿展向离桨心 0.22R 到 0.5R，两边各 8 条，避开桨毂和支撑物；
// 一端：横向 −30 到 30 mm，每 2.5 mm 一条），每条从板面以上 6 mm 到 300 mm 每 0.5 mm 取一个点，投到画面上取颜色。
// 1. 先用 LiDAR 粗分前景：取样点在深度图里那一格的 LiDAR 点离量的平面不超过 40 mm（一端是 R + 20 mm）、比板面高 8 mm 以上，
//    而且画面上那一点的饱和度低于 70（桨是灰色的；瓶子、瓶盖是彩色的），算桨。LiDAR 只用来找出桨大致在竖线的哪一段，
//    不用它的深度值算高度：LiDAR 的分辨率低，薄的物体边上会糊。
// 2. 再按颜色定准两端：桨的颜色取这一段中间的中位数，背景取这一段外 4 到 8 像素的中位数；从这一段里往外找，
//    颜色与桨的差超过桨与背景之差的一半处就是边（在两个取样点之间线性插值）。两端的反差都要不小于 20（RGB 距离）。
// 3. 一段长 2 到 45 mm 才算；一条竖线上有几段时取离先验高度（LiDAR 或已量到的高度）最近的一段。
// 一帧的结果：正前方要至少 6 条竖线有效、两边各至少 2 条，各线中点的中位绝对偏差不超过 3 mm；一端要至少 5 条、不超过 4 mm。

/// 采集前定位的三个视角。
public enum LocateView: String {
    case top, front, end
}

/// 一条剖线上找到的桨的一段。
public struct ProfileLine {
    /// 剖线在量的平面里的位置（米）：竖线是沿平面横向离桨心的距离，横线是相对板面的高度。
    public var offset: Float
    /// 两端（米）：竖线是相对板面的下沿、上沿高度；横线是沿平面横向的两端。
    public var low: Float
    public var high: Float
    /// 两端在小图上的位置（像素），画叠加图用。
    public var lowPx: SIMD2<Float>
    public var highPx: SIMD2<Float>
    /// 剖线在小图上的起止（像素），画叠加图用。
    public var fromPx: SIMD2<Float>
    public var toPx: SIMD2<Float>
    /// 两端颜色反差中较小的一个（RGB 距离）。
    public var contrast: Float
    /// 剖线所在的竖直平面沿法向离量的平面多远（米）；一端看时远处、近处叶尖的竖线不在过桨心的平面上。
    public var shift: Float = 0
    /// 用到哪一端：0 两端都用，1 只用上端（远处叶尖），−1 只用下端（近处叶尖）。
    public var edge = 0
    /// 这条线是只按颜色找到的（LiDAR 粗分不出时，2026-10-03 加）
    public var colourOnly = false
}

/// 一帧低角度画面的测量结果。
public struct ProfileMeasurement {
    public var view: LocateView
    public var time: Double = 0
    public var camera: SIMD3<Float> = .zero
    /// 相机相对当时的桨心的方位、仰角（度）与距离（米）。
    public var az: Float = 0
    public var el: Float = 0
    public var distance: Float = 0
    /// 各竖线上沿、下沿的中位数，各线中点的中位数与中位绝对偏差（相对板面，米）。
    public var top: Float
    public var bottom: Float
    public var mid: Float
    public var spread: Float
    /// 一端看过去时，在中间高度上横量的宽度（米）。
    public var width: Float?
    public var lines: [ProfileLine]
    public var widthLine: ProfileLine?
    /// 量的竖直平面：过 origin（板面高度上的一点），横向 along，法向 normal（都是水平单位向量）。
    public var origin: SIMD3<Float>
    public var along: SIMD3<Float>
    public var normal: SIMD3<Float>
    /// 正前方：各竖线中点随沿展向位置的斜率（中点 = mid + slope × 沿展向离桨心的距离，2026-10-03 加）。
    /// 桨绕弦向歪了（一片叶尖高、一片低）时不为 0，atan(slope) 就是歪的角度。一端看时为 0。
    public var slope: Float = 0
    /// 桨绕弦向歪的角度（度），由 slope 换算。
    public var tiltDeg: Float { atan(slope) * 180 / .pi }

    /// 画面上要画的线（世界系）：每条有效竖线从下沿到上沿一段，中间高度一条线（桨歪时跟着斜）；一端看的再加量宽度的那条横线。
    public func marks() -> [[SIMD3<Float>]] {
        let up = SIMD3<Float>(0, 1, 0)
        var out: [[SIMD3<Float>]] = lines.map { l in
            let b = origin + l.offset * along + l.shift * normal
            switch l.edge {
            case 1: return [b + (l.high - 0.004) * up, b + l.high * up]
            case -1: return [b + l.low * up, b + (l.low + 0.004) * up]
            default: return [b + l.low * up, b + l.high * up]
            }
        }
        if let lo = lines.map({ $0.offset }).min(), let hi = lines.map({ $0.offset }).max() {
            out.append([origin + lo * along + (mid + slope * lo) * up, origin + hi * along + (mid + slope * hi) * up])
        }
        if let wl = widthLine {
            out.append([origin + wl.low * along + wl.offset * up, origin + wl.high * along + wl.offset * up])
        }
        return out
    }
}

public enum ProfileFailure: String, Error {
    /// 有效的竖线太少：没找到桨的上下沿。
    case fewLines
    /// 正前方只有一边的竖线有效。
    case oneSided
    /// 各竖线的中间高度不一致。
    case inconsistent
}

/// 一条剖线没有找到桨的原因（2026-10-03 加）。
public enum RunFailure: String, Error, CaseIterable {
    /// 剖线不在画面里（或两端取不到背景）
    case offImage
    /// LiDAR 在这条线上没有前景（离量的平面太远、或比板面低、或颜色太艳）
    case noForeground
    /// 有前景，但长度不对或贴着画面边
    case badLength
    /// 背景处也是前景（贴着支撑物等别的东西）
    case touching
    /// 桨与背景的颜色反差不够
    case lowContrast
    /// 两端找不到颜色变化的地方
    case noEdge
}

/// 在一帧画面上沿剖线取样。小图与深度图的内参由同一个相机换算。
public struct ProfileSampler {
    let rgb: [UInt8]
    let w: Int, h: Int
    let cam: GuideCamera
    let depth: [Float]
    let dw: Int, dh: Int
    let dcam: GuideCamera
    public let planeY: Float
    public var maxSaturation = 70
    public var minContrast: Float = 20
    /// LiDAR 点比板面高这么多才算前景：板面、桌面不算。
    public var minPointHeight: Float = 0.008
    /// 紧贴桨毂下方的支撑物（2026-10-03 加，细柱、镀铬笔帽这一类）：LiDAR 点离 supportAxis（世界 x、z）的水平距离不超过
    /// supportRadius、且比板面高不到 supportTop（米）时算支撑物，不算桨。nil 时不排除。
    /// 为什么要它：碘伏瓶是彩色的，靠“饱和度低于 70”就排除了；镀铬、灰、白的支撑物饱和度也低，颜色门槛排除不了。
    public var supportAxis: SIMD2<Float>?
    public var supportRadius: Float = 0.025
    public var supportTop: Float = 0
    /// 调试用：每条剖线取样后交出各取样点的画面位置、是否前景、颜色（回放程序画叠加图用；手机上为 nil）
    public var onSamples: (([SIMD2<Float>], [Bool], [SIMD3<Float>]) -> Void)?

    public init?(rgb: [UInt8], width: Int, height: Int, camera: GuideCamera, depth: [Float], depthWidth: Int, depthHeight: Int,
                 planeY: Float) {
        guard rgb.count == width * height * 3, depth.count == depthWidth * depthHeight, width > 8, height > 8,
              depthWidth > 4, depthHeight > 4 else { return nil }
        self.rgb = rgb; w = width; h = height; cam = camera.scaled(toWidth: width, height: height)
        self.depth = depth; dw = depthWidth; dh = depthHeight; dcam = camera.scaled(toWidth: depthWidth, height: depthHeight)
        self.planeY = planeY
    }

    func colour(_ u: Float, _ v: Float) -> SIMD3<Float> {
        let x0 = min(w - 2, max(0, Int(u))), y0 = min(h - 2, max(0, Int(v)))
        let fx = min(1, max(0, u - Float(x0))), fy = min(1, max(0, v - Float(y0)))
        func px(_ x: Int, _ y: Int) -> SIMD3<Float> {
            let k = 3 * (y * w + x)
            return SIMD3(Float(rgb[k]), Float(rgb[k + 1]), Float(rgb[k + 2]))
        }
        let top = px(x0, y0) * (1 - fx) + px(x0 + 1, y0) * fx
        let bot = px(x0, y0 + 1) * (1 - fx) + px(x0 + 1, y0 + 1) * fx
        return top * (1 - fy) + bot * fy
    }

    /// 世界点 p 投到深度图上那一格周围 (2r+1)×(2r+1) 格的 LiDAR 点（世界系）。
    func depthPoints(_ p: SIMD3<Float>, radius r: Int) -> [SIMD3<Float>] {
        guard let q = dcam.project(p) else { return [] }
        let x0 = Int(q.u.rounded()), y0 = Int(q.v.rounded())
        var out: [SIMD3<Float>] = []
        for y in (y0 - r)...(y0 + r) where y >= 0 && y < dh {
            for x in (x0 - r)...(x0 + r) where x >= 0 && x < dw {
                let z = depth[y * dw + x]
                if z.isFinite, z > 0.05, z < 3 { out.append(dcam.position + z * dcam.ray(u: Float(x), v: Float(y))) }
            }
        }
        return out
    }

    /// 世界点 p 投到深度图上那一格的 LiDAR 点（世界系）。没有时为 nil。ARKit 的深度是沿光轴的距离。
    func depthPoint(_ p: SIMD3<Float>) -> SIMD3<Float>? {
        guard let q = dcam.project(p) else { return nil }
        let x = Int(q.u.rounded()), y = Int(q.v.rounded())
        guard x >= 0, y >= 0, x < dw, y < dh else { return nil }
        let z = depth[y * dw + x]
        guard z.isFinite, z > 0.05, z < 3 else { return nil }
        return dcam.position + z * dcam.ray(u: Float(x), v: Float(y))
    }

    /// 沿 a + t·d（t 从 t0 到 t1，步长 dt）取样，找桨的一段。gate：LiDAR 点是否在桨所在的范围里。
    /// prior：有几段时取中点离它最近的一段（与 t 同单位）；没有时取最长的一段。找不到或两端不清楚时为 nil。
    /// clearBackground（2026-10-03 加）：两端外 4 到 8 像素处取背景颜色的那一段里，过半的取样点也算前景时不要这条线：
    /// 那里不是背景，是贴着桨的别的东西（例如竖线落到了支撑物上，桨的下沿贴着它），两端的颜色反差量的不是桨的边。
    public func run(a: SIMD3<Float>, d: SIMD3<Float>, t0: Float, t1: Float, dt: Float, gate: (SIMD3<Float>) -> Bool,
                    prior: Float?, minLen: Float, maxLen: Float, clearBackground: Bool = false) -> ProfileLine? {
        if case .success(let l) = runDiagnosed(a: a, d: d, t0: t0, t1: t1, dt: dt, gate: gate, prior: prior, minLen: minLen, maxLen: maxLen,
                                               clearBackground: clearBackground) { return l }
        return nil
    }

    /// 同 run，失败时给出原因（2026-10-03 加；提示与回放统计用）。
    /// colourWindow（2026-10-03 加）：LiDAR 粗分不出合用的一段、或按它定不出两端时，在 t 的这个范围里只按颜色找（见 colourRun）。
    public func runDiagnosed(a: SIMD3<Float>, d: SIMD3<Float>, t0: Float, t1: Float, dt: Float, gate: (SIMD3<Float>) -> Bool,
                             prior: Float?, minLen: Float, maxLen: Float, clearBackground: Bool = false,
                             colourWindow: ClosedRange<Float>? = nil) -> Result<ProfileLine, RunFailure> {
        let r = lidarRun(a: a, d: d, t0: t0, t1: t1, dt: dt, gate: gate, prior: prior, minLen: minLen, maxLen: maxLen,
                         clearBackground: clearBackground, colourWindow: colourWindow)
        return r
    }

    func lidarRun(a: SIMD3<Float>, d: SIMD3<Float>, t0: Float, t1: Float, dt: Float, gate: (SIMD3<Float>) -> Bool,
                  prior: Float?, minLen: Float, maxLen: Float, clearBackground: Bool, colourWindow: ClosedRange<Float>?)
        -> Result<ProfileLine, RunFailure> {
        let n = Int(((t1 - t0) / dt).rounded()) + 1
        guard n >= 8 else { return .failure(.offImage) }
        var uv = [SIMD2<Float>](repeating: .zero, count: n)
        var inImg = [Bool](repeating: false, count: n)
        var col = [SIMD3<Float>](repeating: .zero, count: n)
        var fg = [Bool](repeating: false, count: n)
        var firstIn = -1, lastIn = -1
        for i in 0..<n {
            let p = a + (t0 + Float(i) * dt) * d
            guard let q = cam.project(p), q.u >= 1, q.v >= 1, q.u <= Float(w - 2), q.v <= Float(h - 2) else { continue }
            uv[i] = SIMD2(q.u, q.v); inImg[i] = true
            if firstIn < 0 { firstIn = i }
            lastIn = i
            let c = colour(q.u, q.v)
            col[i] = c
            guard Int(GuideColour.saturation(r: Int(c.x), g: Int(c.y), b: Int(c.z))) < maxSaturation,
                  let x = depthPoint(p), x.y - planeY >= minPointHeight, gate(x) else { continue }
            if let ax = supportAxis, x.y - planeY < supportTop, simd_length(SIMD2(x.x, x.z) - ax) <= supportRadius { continue }
            fg[i] = true
        }
        onSamples?(uv, fg, col)
        guard lastIn > firstIn else { return .failure(.offImage) }
        let pxLen = simd_length(uv[lastIn] - uv[firstIn])
        guard pxLen > 1 else { return .failure(.offImage) }
        let s1 = max(1, Int((Float(lastIn - firstIn) / pxLen).rounded()))     // 一个像素约几个取样点
        // 前景的几段：中间断开不超过 3 个取样点的连成一段
        var runs: [(Int, Int)] = []
        var i = 0
        while i < n {
            if !fg[i] { i += 1; continue }
            var j = i, k = i + 1
            while k < n, k - j <= 3 { if fg[k] { j = k }; k += 1 }
            runs.append((i, j))
            i = j + 1
        }
        let m = 8 * s1 + 1
        let cands = runs.filter { r in
            let len = Float(r.1 - r.0) * dt
            return len >= minLen && len <= maxLen && r.0 - m >= 0 && r.1 + m < n && inImg[r.0 - m] && inImg[r.1 + m]
        }
        // LiDAR 这一步失败时，在 colourWindow 里只按颜色再找一次（touching、offImage 不再找）
        func fallback(_ e: RunFailure) -> Result<ProfileLine, RunFailure> {
            guard let win = colourWindow else { return .failure(e) }
            switch colourRun(uv: uv, inImg: inImg, col: col, n: n, s1: s1, t0: t0, dt: dt, window: win, prior: prior,
                             minLen: minLen, maxLen: maxLen, firstIn: firstIn, lastIn: lastIn) {
            case .success(let l): return .success(l)
            case .failure: return .failure(e)
            }
        }
        guard !cands.isEmpty else { return fallback(runs.isEmpty ? .noForeground : .badLength) }
        func centre(_ r: (Int, Int)) -> Float { t0 + Float(r.0 + r.1) * dt / 2 }
        let (i0, j0) = prior.map { pr in cands.min { abs(centre($0) - pr) < abs(centre($1) - pr) }! }
            ?? cands.max { $0.1 - $0.0 < $1.1 - $1.0 }!
        func median(_ idx: [Int]) -> SIMD3<Float>? {
            let cs = idx.filter { $0 >= 0 && $0 < n && inImg[$0] }.map { col[$0] }
            guard !cs.isEmpty else { return nil }
            func med(_ v: [Float]) -> Float { let s = v.sorted(); return s[s.count / 2] }
            return SIMD3(med(cs.map { $0.x }), med(cs.map { $0.y }), med(cs.map { $0.z }))
        }
        if clearBackground {
            func fgShare(_ lo: Int, _ hi: Int) -> Float {
                let idx = (lo...hi).filter { $0 >= 0 && $0 < n && inImg[$0] }
                return idx.isEmpty ? 0 : Float(idx.filter { fg[$0] }.count) / Float(idx.count)
            }
            if fgShare(i0 - 8 * s1, i0 - 4 * s1) > 0.5 || fgShare(j0 + 4 * s1, j0 + 8 * s1) > 0.5 { return .failure(.touching) }
        }
        let inner = i0 + s1 <= j0 - s1 ? Array((i0 + s1)...(j0 - s1)) : [(i0 + j0) / 2]
        guard let prop = median(inner), let bgHi = median(Array((j0 + 4 * s1)...(j0 + 8 * s1))),
              let bgLo = median(Array((i0 - 8 * s1)...(i0 - 4 * s1))) else { return .failure(.offImage) }
        let cHi = simd_length(bgHi - prop), cLo = simd_length(bgLo - prop)
        guard cHi >= minContrast, cLo >= minContrast else { return fallback(.lowContrast) }
        func f(_ k: Int) -> Float { simd_length(col[k] - prop) }
        let midI = (i0 + j0) / 2
        var hiEdge: Float?, loEdge: Float?
        // 上端：从这一段里往外（t 增大的方向）找颜色差第一次超过一半的地方
        let a0 = max(midI, j0 - 4 * s1), a1 = min(n - 1, j0 + 4 * s1)
        if a0 < a1, f(a0) < cHi / 2 {
            for k in (a0 + 1)...a1 where f(k) >= cHi / 2 {
                hiEdge = Float(k - 1) + (cHi / 2 - f(k - 1)) / max(f(k) - f(k - 1), 1e-3)
                break
            }
        }
        let b0 = min(midI, i0 + 4 * s1), b1 = max(0, i0 - 4 * s1)
        if b1 < b0, f(b0) < cLo / 2 {
            for k in stride(from: b0 - 1, through: b1, by: -1) where f(k) >= cLo / 2 {
                loEdge = Float(k + 1) - (cLo / 2 - f(k + 1)) / max(f(k) - f(k + 1), 1e-3)
                break
            }
        }
        guard let he = hiEdge, let le = loEdge, he > le else { return fallback(.noEdge) }
        let len = (he - le) * dt
        guard len >= minLen, len <= maxLen else { return fallback(.badLength) }
        func px(_ x: Float) -> SIMD2<Float> {
            let k = min(n - 2, max(0, Int(x)))
            let fr = x - Float(k)
            return uv[k] * (1 - fr) + uv[k + 1] * fr
        }
        return .success(ProfileLine(offset: 0, low: t0 + le * dt, high: t0 + he * dt, lowPx: px(le), highPx: px(he),
                                    fromPx: uv[firstIn], toPx: uv[lastIn], contrast: min(cHi, cLo)))
    }

    /// 只按颜色找桨的一段（2026-10-03 加）。为什么要它：2026-10-03 13:08 的真机笔帽会话里，离桨 31 cm、仰角 4° 到 12°，
    /// 桨叶在小图里只有几个像素高，LiDAR 把桨叶和后面 1 到 5 m 的办公室混在一起，有的桨叶上一个前景点都没有（左边那片桨叶后面是
    /// 黑色显示器，LiDAR 量成 0.6 到 0.8 m）；但画面上灰色的桨叶与后面的颜色差别很清楚。
    /// 做法：只在先验高度附近的 window 里找。逐点算颜色梯度（前后各一个像素的颜色差），取不低于 minContrast 的局部最大处为边；
    /// 两条边之间长度在 minLen 到 maxLen、里面颜色的饱和度低于 maxSaturation、里外两侧的颜色差（外侧取边外 4 到 8 像素）
    /// 都不小于 minContrast、里面颜色均匀（各点离里面颜色中位数的中位距离不超过较小反差的 0.4 倍）的一对，按较小的反差打分，
    /// 分数不低于最好的 0.7 倍的里面取中点离先验最近的一对。边的位置在梯度最大处，用前后两点抛物线插值到小于一个取样点。
    /// 桨后面背景杂时，只看一条竖线可能挑到背景里的一段；多条竖线拟合直线、按残差判一致（PropProfiler.summarise）会把这种线挡住。
    func colourRun(uv: [SIMD2<Float>], inImg: [Bool], col: [SIMD3<Float>], n: Int, s1: Int, t0: Float, dt: Float,
                   window: ClosedRange<Float>, prior: Float?, minLen: Float, maxLen: Float, firstIn: Int, lastIn: Int)
        -> Result<ProfileLine, RunFailure> {
        let m = 8 * s1 + 1
        let w0 = max(firstIn + m, Int(((window.lowerBound - t0) / dt).rounded(.down)))
        let w1 = min(lastIn - m, Int(((window.upperBound - t0) / dt).rounded(.up)))
        guard w1 - w0 > 4 else { return .failure(.offImage) }
        for k in (w0 - m)...(w1 + m) where !inImg[k] { return .failure(.offImage) }
        func g(_ k: Int) -> Float { simd_length(col[k + s1] - col[k - s1]) }
        var grad = [Float](repeating: 0, count: n)
        for k in (w0 - 1)...(w1 + 1) { grad[k] = g(k) }
        var peaks: [Int] = []
        for k in w0...w1 where grad[k] >= minContrast && grad[k] >= grad[k - 1] && grad[k] > grad[k + 1] { peaks.append(k) }
        guard peaks.count >= 2 else { return .failure(.noEdge) }
        func median(_ idx: [Int]) -> SIMD3<Float> {
            let cs = idx.map { col[$0] }
            func med(_ v: [Float]) -> Float { let s = v.sorted(); return s[s.count / 2] }
            return SIMD3(med(cs.map { $0.x }), med(cs.map { $0.y }), med(cs.map { $0.z }))
        }
        func vertex(_ k: Int) -> Float {
            let a = grad[k - 1], b = grad[k], c = grad[k + 1]
            let den = a - 2 * b + c
            return den < 0 ? Float(k) + min(0.5, max(-0.5, 0.5 * (a - c) / den)) : Float(k)
        }
        var cands: [(lo: Int, hi: Int, score: Float, prop: SIMD3<Float>)] = []
        for (ia, p) in peaks.enumerated() {
            for q in peaks[(ia + 1)...] {
                let len = Float(q - p) * dt
                guard len >= minLen, len <= maxLen, q - p >= 2 * s1 + 1 else { continue }
                let inner = Array((p + s1)...(q - s1))
                let prop = median(inner)
                guard Int(GuideColour.saturation(r: Int(prop.x), g: Int(prop.y), b: Int(prop.z))) < maxSaturation else { continue }
                let bgLo = median(Array((p - 8 * s1)...(p - 4 * s1))), bgHi = median(Array((q + 4 * s1)...(q + 8 * s1)))
                let c = min(simd_length(bgLo - prop), simd_length(bgHi - prop))
                guard c >= minContrast else { continue }
                let dev = inner.map { simd_length(col[$0] - prop) }.sorted()
                guard dev[dev.count / 2] <= 0.4 * c else { continue }
                cands.append((p, q, c, prop))
            }
        }
        guard let best = cands.map({ $0.score }).max() else { return .failure(.lowContrast) }
        func centre(_ x: (lo: Int, hi: Int, score: Float, prop: SIMD3<Float>)) -> Float { t0 + Float(x.lo + x.hi) * dt / 2 }
        let good = cands.filter { $0.score >= 0.7 * best }
        let pick = prior.map { pr in good.min { abs(centre($0) - pr) < abs(centre($1) - pr) }! } ?? good.max { $0.score < $1.score }!
        let le = vertex(pick.lo), he = vertex(pick.hi)
        func px(_ x: Float) -> SIMD2<Float> {
            let k = min(n - 2, max(0, Int(x)))
            let fr = x - Float(k)
            return uv[k] * (1 - fr) + uv[k + 1] * fr
        }
        var l = ProfileLine(offset: 0, low: t0 + le * dt, high: t0 + he * dt, lowPx: px(le), highPx: px(he),
                            fromPx: uv[firstIn], toPx: uv[lastIn], contrast: pick.score)
        l.colourOnly = true
        return .success(l)
    }
}

/// 一次低角度测量里每条剖线的情况（2026-10-03 加）：失败原因的次数、取样段，提示与画面叠加用。
public struct ProfileDiagnostics {
    public var view: LocateView
    public var reasons: [RunFailure: Int] = [:]
    public var okLines = 0
    public var okNeg = 0
    public var okPos = 0
    /// 每条竖线在先验高度附近的取样段（世界系，两点）
    public var segments: [[SIMD3<Float>]] = []
    /// 找到了上下沿的竖线：上下沿之间一段（世界系，两点）
    public var found: [[SIMD3<Float>]] = []
    public init(view: LocateView) { self.view = view }

    /// 失败最多的原因（没有失败时为 nil）
    public var mainReason: RunFailure? { reasons.max { $0.value < $1.value || ($0.value == $1.value && $0.key.rawValue > $1.key.rawValue) }?.key }
}

/// 正前方、一端两种低角度测量。
public enum PropProfiler {
    /// 正前方竖线沿展向离桨心的范围（×R），两边各 frontLinesPerSide 条。0.22R 以内是桨毂和支撑物
    /// （README 要求支撑物顶面直径不超过 50 mm，11 英寸的桨上约 0.18R）。
    public static let frontSpan: ClosedRange<Float> = 0.22...0.50
    public static let frontLinesPerSide = 8
    /// 正前方：LiDAR 点离过桨轴的竖直平面不超过这么多（米）算前景。桨叶弦长约 25 mm，加上 LiDAR 边上的模糊。
    public static let frontGate: Float = 0.04
    /// 正前方：LiDAR 点在量的平面后方（离相机远的一侧）时，离平面不超过这么多（米）也算前景（2026-10-03 加）。
    /// 2026-10-03 13:08 的真机笔帽会话（离桨 31 cm、仰角 4° 到 12°，桨后面 1 到 5 m 是办公室）里，桨叶在画面里只有几个像素高，
    /// LiDAR 把它和后面远处的东西混在一起，桨叶上的点比量的平面远 60 到 170 mm（同一帧画面与位姿是对的，竖线正好穿过桨叶），
    /// 按 ±40 mm 的门槛全部算背景，96 次只有 6 次有效。桨后面的背景在 0.5 m 以外，板面、桌面由“比板面高 8 mm 以上”排除，
    /// 所以后方放宽到 200 mm；靠相机一侧仍是 40 mm。
    public static let frontGateFar: Float = 0.20
    /// 正前方：LiDAR 分不出时只按颜色找的范围，先验高度上下这么多（米）。先验来自 LiDAR 柱高（偏低约 5 mm）或已量到的高度。
    public static let colourWindowHalf: Float = 0.025
    /// 竖线取样的高度范围（相对板面，米）与步长。
    public static let heightRange: ClosedRange<Float> = 0.006...0.30
    public static let step: Float = 0.0005
    /// 一段的长度范围（米）。
    public static let runLength: ClosedRange<Float> = 0.002...0.045
    public static let minFrontLines = 6
    public static let minFrontPerSide = 2
    public static let maxFrontSpread: Float = 0.003
    /// 一端：远处、近处叶尖各至少这么多条竖线有效。
    public static let minEndLines = 3
    public static let maxEndSpread: Float = 0.004
    /// 一端：LiDAR 点沿展向离桨心不超过 R 加这么多（米）算前景（两片桨叶前后都在里面）。
    public static let endGateExtra: Float = 0.02
    public static let widthLength: ClosedRange<Float> = 0.005...0.08
    /// 一端：一段的长度上限（米），远近两片桨叶投到平面上拉长了。
    public static let endRunMax: Float = 0.7
    public static let endHeightRange: ClosedRange<Float> = -0.25...0.55
    /// 一端：叶尖竖线的 LiDAR 点沿展向离叶尖平面不超过这么多（米）。
    public static let endTipGate: Float = 0.035
    /// 一端：远处、近处叶尖平面上竖线的横向位置（米），叶尖的宽度以内。
    public static let endTipOffsets: [Float] = [-0.005, -0.0025, 0, 0.0025, 0.005]
    /// 桨允许的最大倾斜（度，2026-10-03 加）：正前方各竖线中点拟合的斜率超过它时判为不一致；一端看时远处叶尖的上沿
    /// 可以比近处叶尖的下沿低（桨绕弦向歪、近处叶尖高时），只要不低过 2R·tan(这个角)。
    public static let maxTiltDeg: Float = 10
    /// 一端看时排除桨毂下方的支撑物（2026-10-03 加）：离桨轴水平 supportRadius 以内、比先验的中间高度低 supportBelowMid
    /// 以上的 LiDAR 点不算桨。一端看过去，支撑物正好在近处叶尖的后下方，画面上紧贴近处叶尖的下沿（仰角 20° 以下、
    /// 支撑物 60 mm 以上时总是这样）；彩色的瓶子由饱和度排除了，镀铬或灰白的柱子要靠这一条。
    /// 半径取 README 允许的顶面直径 50 mm 的一半。毂的下半在一端的视线里被近处桨叶挡住，不会被这一条切开。
    public static let supportRadius: Float = 0.025
    public static let supportBelowMid: Float = 0.008

    /// 正前方：centre 桨心（世界 x、z），axis 展向（世界 x、z 单位向量），radius 半径；prior 先验的中间高度（相对板面，米）。
    public static func front(_ s: ProfileSampler, centre c: SIMD2<Float>, axis a: SIMD2<Float>, radius r: Float, prior: Float?)
        -> Result<ProfileMeasurement, ProfileFailure> {
        frontDiagnosed(s, centre: c, axis: a, radius: r, prior: prior).result
    }

    /// 同 front，另给出每条竖线的结果（2026-10-03 加）：失败的原因、取样段（世界系，画在画面上让操作者看到程序在哪里找）。
    public static func frontDiagnosed(_ s: ProfileSampler, centre c: SIMD2<Float>, axis a: SIMD2<Float>, radius r: Float, prior: Float?)
        -> (result: Result<ProfileMeasurement, ProfileFailure>, diag: ProfileDiagnostics) {
        let along = SIMD3<Float>(a.x, 0, a.y), normal = SIMD3<Float>(-a.y, 0, a.x)
        let origin = SIMD3<Float>(c.x, s.planeY, c.y), up = SIMD3<Float>(0, 1, 0)
        var lines: [ProfileLine] = []
        var diag = ProfileDiagnostics(view: .front)
        let camSide: Float = simd_dot(s.cam.position - origin, normal) >= 0 ? 1 : -1      // 相机在平面的哪一侧
        var neg = 0, pos = 0
        for side in [Float(-1), 1] {
            for k in 0..<frontLinesPerSide {
                let f = frontSpan.lowerBound + (frontSpan.upperBound - frontSpan.lowerBound) * Float(k) / Float(frontLinesPerSide - 1)
                let off = side * f * r
                let base = origin + off * along
                // 画面上画的取样段：先验高度上下 25 mm（没有先验时整段）
                let lo = prior.map { max(heightRange.lowerBound, $0 - colourWindowHalf) } ?? heightRange.lowerBound
                let hi = prior.map { min(heightRange.upperBound, $0 + colourWindowHalf) } ?? heightRange.upperBound
                diag.segments.append([base + lo * up, base + hi * up])
                // 先按原来的门槛（LiDAR 点离平面 ±40 mm）找；找不到再把平面后方放宽到 frontGateFar，并在先验高度附近只按颜色找
                // （2026-10-03 加）。原来能找到的线结果不变
                var r = s.runDiagnosed(a: base, d: up, t0: heightRange.lowerBound, t1: heightRange.upperBound, dt: step,
                                       gate: { abs(simd_dot($0 - base, normal)) <= frontGate }, prior: prior,
                                       minLen: runLength.lowerBound, maxLen: runLength.upperBound, clearBackground: true)
                if case .failure(let e0) = r, e0 != .offImage {
                    r = s.runDiagnosed(a: base, d: up, t0: heightRange.lowerBound, t1: heightRange.upperBound, dt: step,
                                       gate: { x in
                                           let o = simd_dot(x - base, normal) * camSide
                                           return o >= -frontGateFar && o <= frontGate }, prior: prior,
                                       minLen: runLength.lowerBound, maxLen: runLength.upperBound, clearBackground: true,
                                       colourWindow: prior.map { max(heightRange.lowerBound, $0 - colourWindowHalf)...($0 + colourWindowHalf) })
                    if case .failure = r { r = .failure(e0) }        // 报原来那一步的原因
                }
                switch r {
                case .success(var l):
                    l.offset = off
                    lines.append(l)
                    diag.found.append([base + l.low * up, base + l.high * up])
                    if side < 0 { neg += 1 } else { pos += 1 }
                case .failure(let e):
                    diag.reasons[e, default: 0] += 1
                }
            }
        }
        diag.okLines = lines.count
        diag.okNeg = neg; diag.okPos = pos
        return (summarise(.front, lines, origin, along, normal, minLines: minFrontLines, maxSpread: maxFrontSpread,
                          oneSided: min(neg, pos) < minFrontPerSide), diag)
    }

    /// 一端：沿展向看过去。仰角不为 0 时，过桨心、与展向垂直的平面上的一条竖线里桨的一段很长（11 英寸的桨在 12° 时约 70 mm）：
    /// 上沿来自远处的叶尖、下沿来自近处的叶尖，投到过桨心的平面上，透视使近处的被压低得比远处的被抬高得多，两者的中点偏低十几毫米
    /// （合成画面里 12° 时偏低 20 mm）。所以上沿用过远处叶尖（沿展向离桨心 R、在相机的另一侧）的竖直平面上的竖线量，
    /// 下沿用过近处叶尖的竖直平面上的竖线量（各取横向 −5 到 5 mm 五条，叶尖的宽度以内），两者的中位数取中点。
    /// 这依赖叶尖在标称半径处、桨心沿展向在板中心（偏 δ 时约偏 δ·0.2），所以一端的中间高度只作核对，定位用正前方的。
    /// 宽度：在中间高度上下每 4 mm 一条横线（共 13 条），横量桨的两条边；两条边按视线投到平面上时近处的被放大、远处的被缩小，
    /// 用边内侧 2 像素处的 LiDAR 深度把边挪回它实际的距离（只用深度的比例改宽度，不用它算高度），取各横线中最宽的，约是弦长在横向的投影。
    public static func end(_ s0: ProfileSampler, centre c: SIMD2<Float>, axis a: SIMD2<Float>, radius r: Float, prior: Float?)
        -> Result<ProfileMeasurement, ProfileFailure> {
        var s = s0
        if let pr = prior { s.supportAxis = c; s.supportRadius = supportRadius; s.supportTop = pr - supportBelowMid }
        let along = SIMD3<Float>(-a.y, 0, a.x), normal = SIMD3<Float>(a.x, 0, a.y)
        let origin = SIMD3<Float>(c.x, s.planeY, c.y), up = SIMD3<Float>(0, 1, 0)
        let gate = r + endGateExtra
        // 远处、近处叶尖所在的竖直平面：沿展向离桨心 ±R，相机所在的一侧是近处
        let camSide: Float = simd_dot(s.cam.position - origin, normal) >= 0 ? 1 : -1
        var tops: [ProfileLine] = [], bottoms: [ProfileLine] = []
        for edge in [1, -1] {
            let shift = Float(-edge) * camSide * r
            for off in endTipOffsets {
                let base = origin + off * along + shift * normal
                // 取样范围放宽到板面以下：画面上同一段桨投到远处叶尖的平面上，近处叶尖那一头落到板面以下很多（只是取样位置）
                guard var l = s.run(a: base, d: up, t0: endHeightRange.lowerBound, t1: endHeightRange.upperBound, dt: step,
                                    gate: { abs(simd_dot($0 - origin, normal)) <= gate }, prior: prior,
                                    minLen: runLength.lowerBound, maxLen: endRunMax) else { continue }
                // 用到的那一端内侧 2 像素处的 LiDAR 点要在叶尖附近（沿展向离叶尖平面 endTipGate 以内）：
                // 9-23 的回放里有远处叶尖的竖线落到了桨后面的纸上
                let in2 = 2 * (l.high - l.low) / max(simd_length(l.highPx - l.lowPx), 1)
                // 2026-10-03 改：原来只看那一格；叶尖在画面里只有几个像素宽，LiDAR 把它和后面远处的东西平均（合成画面做 5×5 平均时
                // 一端一次也量不成），改为周围 5×5 格里有一个点在叶尖平面附近就算
                guard s.depthPoints(base + (edge == 1 ? l.high - in2 : l.low + in2) * up, radius: 2)
                        .contains(where: { abs(simd_dot($0 - origin, normal) - shift) <= endTipGate }) else { continue }
                l.offset = off; l.shift = shift; l.edge = edge
                if edge == 1 { tops.append(l) } else { bottoms.append(l) }
            }
        }
        guard tops.count >= minEndLines, bottoms.count >= minEndLines else { return .failure(.fewLines) }
        let top = median(tops.map { $0.high }), bottom = median(bottoms.map { $0.low })
        let spread = max(median(tops.map { abs($0.high - top) }), median(bottoms.map { abs($0.low - bottom) }))
        // 原来要求 top > bottom。桨绕弦向歪 θ、近处叶尖高时，远处叶尖的上沿比近处叶尖的下沿低约 2R·sinθ 减厚度（4° 时约 17 mm），
        // 中点仍是桨心的高度，所以只要求不低过 2R·tan(maxTiltDeg)
        guard spread <= maxEndSpread, top - bottom > -2 * r * tan(maxTiltDeg * .pi / 180) else { return .failure(.inconsistent) }
        var m = ProfileMeasurement(view: .end, top: top, bottom: bottom, mid: 0.5 * (top + bottom), spread: spread, width: nil,
                                   lines: tops + bottoms, widthLine: nil, origin: origin, along: along, normal: normal)
        func edge(_ base: SIMD3<Float>, _ t: Float, inward: Float) -> Float? {
            let p = base + t * along
            guard let x = s.depthPoint(base + (t + inward) * along) else { return nil }
            let dp = simd_dot(p - s.cam.position, s.cam.forward), dx = simd_dot(x - s.cam.position, s.cam.forward)
            guard dp > 0.05, dx > 0.05, dx / dp > 0.4, dx / dp < 2.5 else { return nil }
            return simd_dot(s.cam.position + (dx / dp) * (p - s.cam.position) - origin, along)
        }
        for j in -6...6 {
            let y = m.mid + Float(j) * 0.004
            guard y > heightRange.lowerBound else { continue }
            let base = origin + y * up
            guard var wl = s.run(a: base, d: along, t0: -0.08, t1: 0.08, dt: step, gate: { abs(simd_dot($0 - base, normal)) <= gate },
                                 prior: 0, minLen: widthLength.lowerBound, maxLen: widthLength.upperBound) else { continue }
            let px2 = 2 * (wl.high - wl.low) / max(simd_length(wl.highPx - wl.lowPx), 1)
            guard let hi = edge(base, wl.high, inward: -px2), let lo = edge(base, wl.low, inward: px2), hi - lo <= widthLength.upperBound,
                  hi > lo else { continue }
            wl.offset = y
            if m.width.map({ hi - lo > $0 }) ?? true { m.width = hi - lo; m.widthLine = wl }
        }
        return .success(m)
    }

    static func median(_ v: [Float]) -> Float { let s = v.sorted(); return s[s.count / 2] }

    static func summarise(_ view: LocateView, _ lines: [ProfileLine], _ origin: SIMD3<Float>, _ along: SIMD3<Float>,
                          _ normal: SIMD3<Float>, minLines: Int, maxSpread: Float, oneSided: Bool)
        -> Result<ProfileMeasurement, ProfileFailure> {
        guard lines.count >= minLines else { return .failure(.fewLines) }
        if oneSided { return .failure(.oneSided) }
        guard let f = fitMids(lines), abs(f.slope) <= tan(maxTiltDeg * .pi / 180), f.spread <= maxSpread else {
            return .failure(.inconsistent)
        }
        var m = ProfileMeasurement(view: view, top: median(lines.map { $0.high }), bottom: median(lines.map { $0.low }),
                                   mid: f.mid, spread: f.spread, width: nil, lines: lines, widthLine: nil,
                                   origin: origin, along: along, normal: normal)
        m.slope = f.slope
        return .success(m)
    }

    /// 正前方各竖线的中点按沿展向的位置拟一条直线：中点 = mid + slope × offset（2026-10-03 加）。
    /// 原来取各线中点的中位数、按中位绝对偏差判一致。桨绕弦向歪 θ 时，离桨心 x 处的中点高 x·tanθ，两边一高一低：
    /// 11 英寸的桨歪 4° 时竖线（0.22R 到 0.5R）的中点离桨心高度 2.1 到 4.9 mm，中位绝对偏差约 3.5 mm，超过 3 mm 的门槛，
    /// 正前方永远不通过；中位数也会偏向竖线多的一边。现在：斜率取两边各一条的线对两两斜率的中位数，
    /// mid 取各线减去斜率项后的中位数（就是桨心处的中间高度），离散按残差的中位绝对偏差算。桨不歪时斜率接近 0，与原来相同。
    static func fitMids(_ lines: [ProfileLine]) -> (mid: Float, slope: Float, spread: Float)? {
        let pts = lines.map { SIMD2<Float>($0.offset, 0.5 * ($0.low + $0.high)) }
        var slopes: [Float] = []
        for i in 0..<pts.count {
            for j in (i + 1)..<pts.count where pts[i].x * pts[j].x < 0 {
                slopes.append((pts[j].y - pts[i].y) / (pts[j].x - pts[i].x))
            }
        }
        guard !slopes.isEmpty else { return nil }
        let k = median(slopes)
        let mid = median(pts.map { $0.y - k * $0.x })
        let spread = median(pts.map { abs($0.y - k * $0.x - mid) })
        return (mid, k, spread)
    }
}

/// 多帧的板与桨的中线、低角度的上下沿 → 板面高度、板中心、桨的中间高度与方向 → 桨的位置。
/// 2026-10-03 起分三个视角（Andy 定）：正上方看清板和桨（板中心、板面高度、展向），正前方低角度量桨的中间高度，
/// 一端低角度量弦向宽度并核对中间高度；三个都通过才定下。定下的桨心在桨的中间高度上。原来"从桨的两侧斜看、按中线一致性定高"
/// 求得的高度偏向桨的上表面（见上面"低角度量桨的上下沿"一节），现在只在定下时算一次，写进汇总作核对。
public struct BoardPropLocator {
    public struct LineFit {
        /// 桨比板面高多少（米）。
        public var height: Float
        /// 各帧中线相对板中心垂向距离的离散（中位绝对偏差，米）。
        public var score: Float
        /// 桨的轴线偏离板中心的垂向距离（米）。
        public var offset: Float
        /// 桨的展向（世界 x、z，单位向量）。
        public var axis: SIMD2<Float>
        /// 相机在桨轴线两侧的视线斜率的范围（九成分位减一成分位）；越大越能区分高度。
        public var viewSpread: Float
        /// 离最优高度 20 mm 以外的候选比最优差多少（米）。
        public var separation: Float = 0
        public var inliers: Int
    }

    public var nominalRadius: Float?
    public var maxKept = 80
    /// 板中心：完整看到板这么多次、六成以上的中心在中位数 15 mm 以内后定下。
    public var minBoards = 4
    /// 板面高度：按板的尺寸反推出这么多个值后取中位数。
    public var minPlaneSamples = 3
    /// 定下时顺带算的中线一致性（只作核对）至少要这么多条中线。
    public var minLines = 12
    /// 暂定位置的高度：LiDAR 在板中心上方量到这么多次后按 LiDAR（多次时取中位数），之前按贴着板面。
    public var provisionalMinColumns = 1
    /// 暂定位置的方向：分出这么多条中线后按中线，之前按板的长边。
    public var provisionalMinLines = 3
    /// 正上方通过：分出至少 topMinLines 条方向一致的中线，其中至少 topMinOverhead 条是相机在桨的正上方附近
    /// （相对桨心的仰角不低于 overheadEl）时分出的。
    public var topMinLines = 6
    public var topMinOverhead = 3
    public var overheadEl: Float = 60
    /// 正前方通过：最近 frontNeeded 次有效测量在 passWindow 秒以内，中间高度最大最小差不超过 frontMaxRange。
    public var frontNeeded = 4
    public var frontMaxRange: Float = 0.005
    /// 一端通过：最近 endNeeded 次有效测量在 passWindow 秒以内，中间高度、宽度的最大最小差都不超过 endMaxRange。
    public var endNeeded = 3
    public var endMaxRange: Float = 0.006
    /// 2026-10-03 改：原来 3 秒（要连续 4 次），2026-10-03 13:08 的真机笔帽会话里 36 秒没有一次连续 4 次，提示却显示过“已有 4/4 次”。
    /// 桨不动，测量不必连续：最近 passWindow 秒以内累计够数、极差在门槛以内就通过；提示里的次数也只数这段时间以内的。
    public var passWindow = 20.0
    /// 正前方通过只数仰角不超过这么多（度）的测量（2026-10-03 加）：桨心在平面法向上偏 δ 时中间高度偏 δ·tanθ，
    /// 13:08 会话里桨毂离板中心约 9 mm，仰角 18° 量得比 8° 低约 2 mm（回放核对）。
    public var frontPassMaxEl: Float = 16
    /// 定下是否要求一端也通过。2026-10-04 Andy 定：只用正上方和正前方两步定位（正上方给方向和桨心的水平位置、长度按标称，
    /// 正前方给中间高度），一端那一步在三份真机数据里一次都没量成，去掉；默认 false。一端的代码留着，回放加 --require-end 可以打开作对照。
    public var requireEnd = false
    /// 一端等待的上限（秒，2026-10-03 晚加）：正前方通过后，使用者在一端的位置上累计这么久仍没有通过，就按正前方的结果定下。
    /// 三份真机数据里一端一次都没量成（9-23 正面 58 次、反面 40 次 fewLines，10-03 13:08 试了 2 次），不能让采集停在第 2 步。
    public var endTimeout = 15.0
    /// 按 endTimeout 定下的（一端没有量到）
    public private(set) var endTimedOut = false
    public private(set) var endTimedOutAt: Double?
    /// 正前方通过后、在一端的位置上累计的时间（秒）与在一端量的次数
    public private(set) var endDwell = 0.0
    public private(set) var endAttempts = 0
    private var endLastTick: Double?
    /// 正前方通过时、按它的中间高度算的中线拟合（一端超时定下用）
    private var frontPassFit: LineFit?
    /// 定下后继续修正中间高度：仰角低于 refineMaxEl 的正前方测量，按下面的规则与现在用的差超过 refineThreshold 就更新。
    /// 2026-10-03 由 20° 改为 16°，与 frontPassMaxEl 相同（仰角越高，桨心位置的误差对中间高度的影响越大）
    public var refineMaxEl: Float = 16
    /// 2026-10-04 改（原来最近 7 次、至少 5 次取中位数）：最近 refineKeep 次（至少 refineMin 次）里找最大的一簇（与某一次相差不超过
    /// refineClusterTol 的那些），这一簇要占 refineClusterFrac 以上，取这一簇的中位数；与现在用的差超过 refineThreshold 才改。
    /// 10-04 18:09 会话重新锚定后，好的测量在 69.5 到 70.3 mm，坏的（只在一片叶上按颜色找到、下沿找到镜中像或桨毂上、仰角 10° 以上）
    /// 常连着 3 到 6 次，原来的 7 次中位数会被拉到 64.9 mm；这个规则下不改（定下 68.8 mm），定下值故意设成 76 或 63 mm 时第 15 秒改到 70.0 mm。
    public var refineKeep = 15
    public var refineMin = 9
    public var refineClusterTol: Float = 0.002
    public var refineClusterFrac: Float = 0.6
    public var refineThreshold: Float = 0.003

    public private(set) var boards: [BoardSighting] = []
    public private(set) var lines: [PropLineSighting] = []
    /// LiDAR 在板中心上方量到的高度（相对板面，米），每次一个。
    public private(set) var columns: [Float] = []
    public private(set) var boardCount = 0
    public private(set) var lineCount = 0
    /// 分出中线时用过的桨的饱和度上限的最大值（2026-10-10 加）：暖色灯光下 BoardDetector 放宽上限后分出的中线带着更大的上限，
    /// 低角度量上下沿（ProfileSampler.maxSaturation）也按它放宽，不然同一盏灯下桨叶又会被当成背景。
    public private(set) var propSatCap = 0
    /// 其中板没有完整进画面、在投影的板外形里分出的中线。
    public private(set) var partialLineCount = 0
    public private(set) var columnCount = 0
    public private(set) var planeY: Float?
    /// planeY 是按板的尺寸反推的；false 时暂用各次找板所在的平面（估计值）的中位数。
    public private(set) var planeFromSize = false
    public private(set) var centre: SIMD2<Float>?
    /// 定下时算的中线一致性（只作核对，不用于定位）。
    public private(set) var lastFit: LineFit?
    /// 定下的桨的中间高度（相对板面，米）。
    public private(set) var heightAboveBoard: Float?
    public private(set) var location: PropLocation?
    /// 位置是暂定的：三个视角还没都通过。
    public private(set) var provisional = false
    public private(set) var directionFromBoard = false
    /// 位置里用的桨高（相对板面，米）。
    public private(set) var usedHeight: Float?
    public private(set) var usedOffset: Float = 0
    // 三个视角
    public private(set) var topPassed = false
    public private(set) var frontPassed = false
    public private(set) var endPassed = false
    public private(set) var topPassedAt: Double?
    public private(set) var frontPassedAt: Double?
    public private(set) var endPassedAt: Double?
    /// 正前方量到的中间高度（相对板面，米）。
    public private(set) var frontHeight: Float?
    /// 一端量到的中间高度与宽度（米）。
    public private(set) var endHeight: Float?
    public private(set) var endWidth: Float?
    /// 正前方量到的桨绕弦向的倾斜（度，2026-10-03 加）：通过时那几次的中位数。正值是沿展向（location.axis）正方向的叶尖高。
    public private(set) var frontTilt: Float?
    public private(set) var frontRecent: [ProfileMeasurement] = []
    public private(set) var endRecent: [ProfileMeasurement] = []
    public private(set) var frontValid = 0
    /// 正前方有效、但仰角高于 frontPassMaxEl、不算进通过的测量次数
    public private(set) var frontTooHigh = 0
    public private(set) var endValid = 0
    public private(set) var lastMeasurement: ProfileMeasurement?
    /// 定下后的修正
    public private(set) var refineRecent: [Float] = []
    public private(set) var refineTilts: [Float] = []
    public private(set) var refineValid = 0
    public private(set) var refineUpdates = 0
    /// 锚定旧了、没有用的修正测量次数（2026-10-04 加）
    public private(set) var refineStale = 0
    /// 定下时的中间高度（相对板面，米），修正前的。
    public private(set) var settledHeight: Float?

    // MARK: 重新锚定（2026-10-04 加，DESIGN.md §13.37）
    // 10-04 18:09 的真机会话里 ARKit 世界系相对实物的标记板漂了：第 140 到 178 秒约 20 mm，第 265 到 372 秒约 77 mm，
    // 之后又差约 30 mm。原来板与桨的位置定下后就固定在世界系里，ARKit 一漂，画面上的框就离开桨。
    // 改为：正上方通过时把板（板中心、板面高度）与已分出的中线定为参照；之后每次解到板（ArUco 板位姿，没有时用小图找到的整块板），
    // 算出板相对参照平移了多少（shift），桨的位置、板的外形、低角度测量用的平面都跟着平移。只平移、不转：
    // 这份数据里板相对 ARKit 的转角在 3.0° 到 3.5° 之间，转动的影响在叶尖上不到 1.5 mm。
    /// 板在当前世界系里相对参照的平移（米）。
    public private(set) var shift = SIMD3<Float>(repeating: 0)
    /// 最近一次接受板位姿的时刻（秒）；没有过时为 nil。
    public private(set) var anchorTime: Double?
    /// 新的板位姿与现在的平移相差不超过 anchorNear 就直接接受；超过时要 anchorConfirmWindow 秒内另有一次与它相差不超过 anchorAgree 才接受
    /// （ARKit 真的跳了一下时两次都在新位置；PnP 偶尔解错的一次不会被采用）。ARKit 在几秒里连续改正（10-04 会话第 372 到 375 秒，
    /// 平移每 0.25 秒变 20 mm 以上）时相邻两次也对不上，所以 anchorConfirmWindow 秒内连续 anchorRunCount 次都离现在的平移很远，就用最近一次。
    public var anchorNear: Float = 0.010
    public var anchorAgree: Float = 0.005
    public var anchorConfirmWindow = 1.5
    public var anchorRunCount = 3
    private var anchorFarRun: [Double] = []
    /// 平移变化小于这个值（米）时不重画
    public var anchorMinStep: Float = 0.001
    /// 板位姿的门槛：重投影 RMS（折算到原图像素）、标记数、板面法向离竖直的角度（板平放在桌上；PnP 解成翻过来的那一种时法向偏得很远）。
    /// RMS 8：1/4 灰度图上解、不补偿标记向内偏差时，这份数据的 RMS 中位 4.1、九成 6.1、九九 141（解错的）；按 4 会丢掉一半
    public var anchorMaxRmsPx: Float = 8
    public var anchorMinMarkers = 6
    public var anchorMaxTiltDeg: Float = 10
    /// 定下后修正中间高度只用这么久以内重新锚定过的测量（秒）；有板位姿来源（anchorExpected）时才看
    public var refineMaxAnchorAge = 1.0
    /// 有没有板位姿来源（引擎设了 BoardAnchorSolver，或回放给了板位姿文件）。没有时用小图找到的整块板作来源，修正不看锚定时刻。
    public var anchorExpected = false
    private var anchorPending: [(t: Double, p: SIMD3<Float>)] = []
    public private(set) var anchorSightings = 0
    public private(set) var anchorAccepted = 0
    public private(set) var anchorRejectedGate = 0
    public private(set) var anchorRejectedFar = 0
    public private(set) var anchorJumps = 0
    public private(set) var anchorMaxShift: Float = 0
    /// 平移的变化记录（时刻、平移），coverage.json 里给离线工具按时刻还原框的位置
    public private(set) var anchorHistory: [(t: Double, shift: SIMD3<Float>)] = []
    /// 参照世界系里的桨的位置；location 是它平移 shift 之后的（当前世界系）。
    public private(set) var baseLocation: PropLocation?
    /// 参照定住了：正上方通过之后板中心、板面高度不再按新看到的整块板改，新分出的中线先减去 shift 再存。
    public var referenceFrozen: Bool { topPassed }
    /// 当前世界系里的板面高度与板中心（参照加上平移）
    public var currentPlaneY: Float? { planeY.map { $0 + shift.y } }
    public var currentCentre: SIMD2<Float>? { centre.map { $0 + SIMD2(shift.x, shift.z) } }

    public init(nominalRadius: Float?) { self.nominalRadius = nominalRadius }

    /// 加一次板位姿（当前世界系）。参照定住之前不用。返回桨的位置有没有变。
    @discardableResult
    public mutating func addAnchor(_ a: BoardAnchorSighting) -> Bool {
        guard referenceFrozen, let py = planeY, let c = centre else { return false }
        anchorSightings += 1
        guard a.markers >= anchorMinMarkers, a.rmsPx <= anchorMaxRmsPx, a.normal.y >= cos(anchorMaxTiltDeg * .pi / 180) else {
            anchorRejectedGate += 1
            return false
        }
        let cand = a.origin - SIMD3(c.x, py, c.y)
        if simd_length(cand - shift) <= anchorNear {
            anchorPending.removeAll(); anchorFarRun.removeAll()
            return setShift(cand, time: a.time)
        }
        anchorFarRun.removeAll { a.time - $0 > anchorConfirmWindow }
        anchorFarRun.append(a.time)
        if anchorFarRun.count >= anchorRunCount {          // 连续几次都远：ARKit 正在连续改正，跟上最近一次
            anchorPending.removeAll(); anchorFarRun.removeAll(); anchorJumps += 1
            return setShift(cand, time: a.time)
        }
        anchorPending.removeAll { a.time - $0.t > anchorConfirmWindow || simd_length($0.p - cand) > anchorAgree }
        anchorPending.append((a.time, cand))
        guard anchorPending.count >= 2 else { anchorRejectedFar += 1; return false }
        let ps = anchorPending.map { $0.p }
        let m = SIMD3<Float>(Self.median(ps.map { $0.x }), Self.median(ps.map { $0.y }), Self.median(ps.map { $0.z }))
        anchorPending.removeAll(); anchorFarRun.removeAll()
        anchorJumps += 1
        return setShift(m, time: a.time)
    }

    /// 没有 ArUco 板位姿时：小图上找到的整块板（BoardSighting，按尺寸反推出板面高度的才用）当作板位姿。
    @discardableResult
    public mutating func addAnchor(board b: BoardSighting, time: Double) -> Bool {
        guard let sy = b.sizePlaneY else { return false }
        let c = b.centre(atY: sy)
        let a = BoardAnchorSighting(time: time, origin: SIMD3(c.x, sy, c.y), xAxis: SIMD3(b.longDir.x, 0, b.longDir.y),
                                    normal: SIMD3(0, 1, 0), markers: anchorMinMarkers, rmsPx: 0)
        return addAnchor(a)
    }

    private mutating func setShift(_ v: SIMD3<Float>, time: Double) -> Bool {
        anchorAccepted += 1
        anchorTime = time
        guard simd_length(v - shift) >= anchorMinStep else { return false }
        shift = v
        anchorMaxShift = max(anchorMaxShift, simd_length(v))
        if anchorHistory.count < 5000 { anchorHistory.append((time, v)) }
        guard let b = baseLocation else { return false }
        location = Self.shifted(b, v)
        return true
    }

    static func shifted(_ b: PropLocation, _ v: SIMD3<Float>) -> PropLocation {
        PropLocation(centre: b.centre + v, axis: b.axis, radius: b.radius, detections: b.detections, aboveBoard: b.aboveBoard)
    }

    /// 当前世界系的相机位置换到参照世界系（减去平移）。
    public func toReference(_ p: SIMD3<Float>) -> SIMD3<Float> { p - shift }

    static func median(_ v: [Float]) -> Float { let s = v.sorted(); return s[s.count / 2] }
    static func quantile(_ v: [Float], _ q: Float) -> Float {
        let s = v.sorted()
        return s[min(s.count - 1, max(0, Int((Float(s.count - 1) * q).rounded())))]
    }

    /// 三个视角都通过后定下；之后只按低角度测量修正中间高度。
    public var settled: Bool { location != nil && !provisional }
    /// 板中心与板面高度已定：之后每一帧可以把板的外形投到画面里，不必再看到整块板。
    public var boardKnown: Bool { planeY != nil && centre != nil }
    public var radius: Float { nominalRadius ?? estimatedRadius((planeY ?? 0) + (usedHeight ?? 0)) ?? 0.12 }

    /// 加一帧。board 为 nil 时是板没有完整进画面、但板已知的一帧（line 在投影的板外形里分出）。
    /// 返回位置是否有变化（新给出或暂定位置更新）。
    @discardableResult
    public mutating func add(board: BoardSighting?, line: PropLineSighting?, column: Float?, time: Double = 0) -> Bool {
        guard !settled else { return false }
        if let b = board, referenceFrozen {
            boardCount += 1           // 参照定住以后只计数（重新锚定另走 addAnchor）
            _ = b
        } else if let b = board {
            boards.append(b); boardCount += 1
            if boards.count > maxKept { boards.removeFirst(boards.count - maxKept) }
            // 板面高度：按尺寸反推的中位数。两边比例与板不符（有一边被桨或边缘挡住一点）时反推不了，
            // 这时先用各次找板所在平面的中位数（板面高度未知时由亮块大小反推，见 BoardDetector），反推出来后替换
            let ys = boards.compactMap { $0.sizePlaneY }
            if ys.count >= minPlaneSamples {
                planeY = Self.median(ys); planeFromSize = true
            } else if !planeFromSize, boards.count >= minBoards {
                planeY = Self.median(boards.map { $0.planeY })
            }
            // 板中心：各帧投到板面上，六成以上在中位数 15 mm 以内才算；这一次不一致时保留上一次的
            if let py = planeY, boards.count >= minBoards {
                let cs = boards.map { $0.centre(atY: py) }
                let c0 = SIMD2<Float>(Self.median(cs.map { $0.x }), Self.median(cs.map { $0.y }))
                let near = cs.filter { simd_length($0 - c0) <= 0.015 }
                if near.count * 5 >= cs.count * 3 {
                    centre = SIMD2<Float>(Self.median(near.map { $0.x }), Self.median(near.map { $0.y }))
                }
            }
        }
        if var l = line {
            if referenceFrozen { l.camera -= shift }       // 参照定住以后：中线换到参照世界系再存（视线方向不变）
            lines.append(l); lineCount += 1
            propSatCap = max(propSatCap, l.satCap)
            if board == nil { partialLineCount += 1 }
            if lines.count > maxKept { lines.removeFirst(lines.count - maxKept) }
        }
        if let c = column {
            columns.append(c); columnCount += 1
            if columns.count > maxKept { columns.removeFirst(columns.count - maxKept) }
        }
        guard let py = planeY, let c = centre else { return false }
        // 正上方：方向一致的中线够数，其中够数的是从正上方附近看的
        if !topPassed, lines.count >= topMinLines, let f = evaluate(provisionalHeight(), py, c, minCount: topMinLines) {
            let y = py + provisionalHeight()
            let overhead = lines.filter { l in
                let d = l.camera - SIMD3(c.x, y, c.y)
                return atan2(d.y, simd_length(SIMD2(d.x, d.z))) * 180 / .pi >= overheadEl
            }.count
            if overhead >= topMinOverhead, f.inliers >= topMinLines { topPassed = true; topPassedAt = time }
        }
        return updateProvisional(py, c)
    }

    /// 加一次低角度测量（正前方或一端）。返回位置是否有变化。
    @discardableResult
    public mutating func add(measurement m: ProfileMeasurement) -> Bool {
        guard !settled, let py = planeY, let c = centre else { return false }
        lastMeasurement = m
        switch m.view {
        case .front:
            frontValid += 1
            guard m.el <= frontPassMaxEl else { frontTooHigh += 1; break }
            frontRecent.append(m)
            frontRecent.removeAll { m.time - $0.time > passWindow }
            if frontRecent.count > frontNeeded { frontRecent.removeFirst(frontRecent.count - frontNeeded) }
            if !frontPassed, frontRecent.count == frontNeeded, frontRecent.last!.time - frontRecent.first!.time <= passWindow {
                let mids = frontRecent.map { $0.mid }
                if mids.max()! - mids.min()! <= frontMaxRange {
                    frontPassed = true; frontPassedAt = m.time; frontHeight = Self.median(mids)
                    frontPassFit = evaluate(frontHeight!, py, c, minCount: provisionalMinLines)
                    frontTilt = Self.median(frontRecent.map { $0.tiltDeg })
                }
            }
        case .end:
            guard m.width != nil else { break }
            endValid += 1
            endRecent.append(m)
            endRecent.removeAll { m.time - $0.time > passWindow }
            if endRecent.count > endNeeded { endRecent.removeFirst(endRecent.count - endNeeded) }
            if !endPassed, endRecent.count == endNeeded, endRecent.last!.time - endRecent.first!.time <= passWindow {
                let mids = endRecent.map { $0.mid }, ws = endRecent.compactMap { $0.width }
                if mids.max()! - mids.min()! <= endMaxRange, ws.max()! - ws.min()! <= endMaxRange {
                    endPassed = true; endPassedAt = m.time; endHeight = Self.median(mids); endWidth = Self.median(ws)
                }
            }
        case .top:
            break
        }
        if topPassed, frontPassed, endPassed || !requireEnd, let h = frontHeight {
            settle(py, c, h)
            return true
        }
        return updateProvisional(py, c)
    }

    /// 正前方通过后、一端还没通过时，GuideEngine 的节奏每一拍调一次：atEnd 是相机在一端的位置上（提示里“一端位置对了”），
    /// attempted 是这一拍量了一端。在一端的位置上累计满 endTimeout 秒就按正前方的结果定下（中间高度、桨心用正前方的，一端的宽度没有），
    /// 返回位置是否有变化。相邻两拍隔 1 秒以上时不计那一段（离开过又回来）。
    @discardableResult
    public mutating func noteEndView(atEnd: Bool, attempted: Bool, time: Double) -> Bool {
        guard !settled, frontPassed, !endPassed, requireEnd else { endLastTick = nil; return false }
        guard atEnd else { endLastTick = nil; return false }
        if attempted { endAttempts += 1 }
        if let t0 = endLastTick, time - t0 > 0, time - t0 <= 1.0 { endDwell += time - t0 }
        endLastTick = time
        guard endDwell >= endTimeout, topPassed, let py = planeY, let c = centre, let h = frontHeight else { return false }
        endTimedOut = true
        endTimedOutAt = time
        // 方向与垂向偏移用正前方通过时的中线拟合：之后一直在加中线（绕圈时斜看、板没完整进画面的），
        // 9-23 正面回放里第 333.9 秒才超时，按那时的中线定的方向差 5.5°、桨心差 6.9 mm
        settle(py, c, h, fit: frontPassFit)
        return true
    }

    /// 定下后：仰角低于 refineMaxEl 的正前方测量。最近几次的中位数与现在用的中间高度差超过 3 mm 就更新。返回位置是否有变化。
    @discardableResult
    public mutating func refine(_ m: ProfileMeasurement) -> Bool {
        guard settled, m.view == .front, m.el < refineMaxEl, let py = planeY, let c = centre, let loc = location else { return false }
        lastMeasurement = m
        // 有板位姿来源时，只用最近 refineMaxAnchorAge 秒内重新锚定过的测量：测量是相对当前的板面算的，锚定旧了，
        // ARKit 在这段时间里的漂移就混进高度（10-04 会话第 148 到 176 秒 ARKit 漂了约 17 mm，那段测量全比别处高 12 mm）
        if anchorExpected {
            guard let ta = anchorTime, abs(m.time - ta) <= refineMaxAnchorAge else { refineStale += 1; return false }
        }
        refineValid += 1
        refineRecent.append(m.mid)
        if refineRecent.count > refineKeep { refineRecent.removeFirst(refineRecent.count - refineKeep) }
        refineTilts.append(m.tiltDeg)
        if refineTilts.count > refineKeep { refineTilts.removeFirst(refineTilts.count - refineKeep) }
        guard refineRecent.count >= refineMin else { return false }
        // 最大的一簇（与某一次相差不超过 refineClusterTol）
        var best: [Float] = []
        for x in refineRecent {
            let inl = refineRecent.filter { abs($0 - x) <= refineClusterTol }
            if inl.count > best.count { best = inl }
        }
        guard Float(best.count) >= refineClusterFrac * Float(refineRecent.count) else { return false }
        let h = Self.median(best)
        guard abs(h - (usedHeight ?? 0)) > refineThreshold else { return false }
        let f = evaluate(h, py, c, minCount: provisionalMinLines)
        heightAboveBoard = h
        place(c, py, h, f?.offset ?? usedOffset, f?.axis ?? SIMD2(loc.axis.x, loc.axis.z), fromBoard: false, provisional: false)
        refineUpdates += 1
        return true
    }

    /// 三个视角都通过：桨心放在正前方量到的中间高度上；水平位置 = 板中心 + 各条中线在这个高度上的垂向偏移（中位数）。
    private mutating func settle(_ py: Float, _ c: SIMD2<Float>, _ h: Float, fit: LineFit? = nil) {
        let f = fit ?? evaluate(h, py, c, minCount: provisionalMinLines)
        let axis = f?.axis ?? location.map { SIMD2($0.axis.x, $0.axis.z) } ?? boardAxis()
        heightAboveBoard = h
        settledHeight = h
        place(c, py, h, f?.offset ?? 0, axis, fromBoard: false, provisional: false)
        if lines.count >= minLines { lastFit = solveHeight(py, c) }       // 原来的中线一致性，只作核对
    }

    /// 暂定位置（未定下时）的桨高：正前方量过就用它，否则 LiDAR（九成分位减 5 mm），都没有时贴着板面。
    func provisionalHeight() -> Float {
        if let h = frontHeight { return h }
        let col = columns.count >= provisionalMinColumns ? max(0, Self.median(columns) - 0.005) : 0
        return col < 0.020 ? 0 : col
    }

    /// 暂定位置：板中心与板面一定就给。高度见 provisionalHeight；方向有 3 条以上中线时按中线，否则按板的长边。
    /// 桨心取板中心：高度不准时由中线求的垂向偏移也不准（9-23 的数据上会偏 7 mm），板中心本身在 1 mm 以内。
    private mutating func updateProvisional(_ py: Float, _ c: SIMD2<Float>) -> Bool {
        let h = provisionalHeight()
        var axis = boardAxis(), fromBoard = true
        if lines.count >= provisionalMinLines, let f = evaluate(h, py, c, minCount: provisionalMinLines) {
            axis = f.axis; fromBoard = false
        } else if let old = location, !directionFromBoard {
            axis = SIMD2(old.axis.x, old.axis.z); fromBoard = false        // 这一次中线不够一致时沿用上次的方向
        }
        if let old = baseLocation {
            let sameAxis = abs(simd_dot(axis, SIMD2(old.axis.x, old.axis.z))) >= cos(Float(2) * .pi / 180)
            if sameAxis, fromBoard == directionFromBoard, abs(h - (usedHeight ?? 0)) <= 0.003,
               abs(old.centre.y - (py + h)) <= 0.001, simd_length(SIMD2(old.centre.x, old.centre.z) - c) <= 0.001 {
                return false
            }
        }
        place(c, py, h, 0, axis, fromBoard: fromBoard, provisional: true)
        return true
    }

    private mutating func place(_ c: SIMD2<Float>, _ py: Float, _ h: Float, _ offset: Float, _ axis: SIMD2<Float>,
                                fromBoard: Bool, provisional p: Bool) {
        var a = axis
        // 展向的正负按世界 X（或 Z）取，替换时与原来的一致，覆盖图不会转 180°
        if let old = location, simd_dot(a, SIMD2(old.axis.x, old.axis.z)) < 0 { a = -a }
        else if location == nil, (abs(a.x) >= abs(a.y) ? a.x : a.y) < 0 { a = -a }
        let n = SIMD2<Float>(-a.y, a.x)
        let xz = c + offset * n
        let base = PropLocation(centre: SIMD3(xz.x, py + h, xz.y), axis: SIMD3(a.x, 0, a.y),
                                radius: nominalRadius ?? estimatedRadius(py + h) ?? 0.12, detections: lines.count, aboveBoard: h)
        baseLocation = base
        location = Self.shifted(base, shift)
        provisional = p
        directionFromBoard = fromBoard
        usedHeight = h
        usedOffset = offset
    }

    /// 低角度测量用的桨心（世界 x、z）、中间高度（相对板面）与展向。定下后就是定下的位置；之前桨心取板中心，
    /// 正前方量过高度后加上中线在那个高度上的垂向偏移。板或方向还不知道时为 nil。
    public func workingFrame() -> (centre: SIMD2<Float>, height: Float, axis: SIMD2<Float>)? {
        guard let py = planeY, let c = centre, let loc = baseLocation else { return nil }
        let axis = SIMD2(loc.axis.x, loc.axis.z)
        if settled { return (SIMD2(loc.centre.x, loc.centre.z), loc.centre.y - py, axis) }
        let h = provisionalHeight()
        if frontHeight != nil, let f = evaluate(h, py, c, minCount: provisionalMinLines) {
            return (c + f.offset * SIMD2(-f.axis.y, f.axis.x), h, axis)
        }
        return (c, h, axis)
    }

    /// 板长边方向的平均（倍角平均，不分正负）。
    public func boardAxis() -> SIMD2<Float> {
        var sx: Float = 0, sy: Float = 0
        for b in boards { let a = 2 * atan2(b.longDir.y, b.longDir.x); sx += cos(a); sy += sin(a) }
        let t = 0.5 * atan2(sy, sx)
        return SIMD2(cos(t), sin(t))
    }

    /// 各条中线投到高度 y 上的方向的平均（倍角平均）；不到 provisionalMinLines 条时为 nil。
    func lineAxis(_ y: Float) -> SIMD2<Float>? {
        var sx: Float = 0, sy: Float = 0, n = 0
        for l in lines {
            guard let a = PropLineSighting.hit(l.camera, l.ray1, y), let b = PropLineSighting.hit(l.camera, l.ray2, y),
                  simd_length(b - a) > 1e-4 else { continue }
            let d = simd_normalize(b - a)
            let t = 2 * atan2(d.y, d.x)
            sx += cos(t); sy += sin(t); n += 1
        }
        guard n >= provisionalMinLines, sx * sx + sy * sy > 1e-8 else { return nil }
        let t = 0.5 * atan2(sy, sx)
        return SIMD2(cos(t), sin(t))
    }

    /// 核对新中线方向用的桨轴方向：位置的方向来自中线时用它，否则用各条中线的平均。没有中线时为 nil。
    public func referenceAxis(atY y: Float) -> SIMD2<Float>? {
        if let loc = location, !directionFromBoard { return SIMD2(loc.axis.x, loc.axis.z) }
        return lineAxis(y)
    }

    /// 没有标称半径时：各帧两端投到桨所在高度，距离一半的中位数。叶尖常分不全，偏短。
    func estimatedRadius(_ y: Float) -> Float? {
        var r: [Float] = []
        for l in lines {
            guard let a = PropLineSighting.hit(l.camera, l.tip1, y), let b = PropLineSighting.hit(l.camera, l.tip2, y) else { continue }
            r.append(0.5 * simd_length(a - b))
        }
        return r.isEmpty ? nil : Self.median(r)
    }

    /// 在候选高度 h（相对板面）上把各帧中线投下去，求一致程度。
    public func evaluate(_ h: Float, _ py: Float, _ c: SIMD2<Float>, minCount: Int) -> LineFit? {
        let y = py + h
        var dirs: [SIMD2<Float>] = [], pts: [SIMD2<Float>] = [], cams: [SIMD3<Float>] = []
        for l in lines {
            guard let a = PropLineSighting.hit(l.camera, l.ray1, y), let b = PropLineSighting.hit(l.camera, l.ray2, y),
                  simd_length(b - a) > 1e-4 else { continue }
            dirs.append(simd_normalize(b - a)); pts.append(a); cams.append(l.camera)
        }
        guard dirs.count >= minCount else { return nil }
        var sx: Float = 0, sy: Float = 0
        for d in dirs { let a = 2 * atan2(d.y, d.x); sx += cos(a); sy += sin(a) }
        let t = 0.5 * atan2(sy, sx)
        let axis = SIMD2<Float>(cos(t), sin(t)), n = SIMD2<Float>(-axis.y, axis.x)
        let cos10: Float = 0.985
        let inl = dirs.indices.filter { abs(simd_dot(dirs[$0], axis)) >= cos10 }
        guard inl.count >= max(minCount, Int((0.7 * Float(dirs.count)).rounded(.up))) else { return nil }
        let offs = inl.map { simd_dot(pts[$0] - c, n) }
        let e = Self.median(offs)
        let score = Self.median(offs.map { abs($0 - e) })
        let slopes = inl.map { i -> Float in
            simd_dot(c - SIMD2(cams[i].x, cams[i].z), n) / max(0.01, cams[i].y - y)
        }
        let spread = Self.quantile(slopes, 0.9) - Self.quantile(slopes, 0.1)
        return LineFit(height: h, score: score, offset: e, axis: axis, viewSpread: spread, inliers: inl.count)
    }

    /// 中线一致性（原来的定高方法，2026-10-03 起只作核对）：0 到 300 mm 每 2 mm 试一次，最优处前后 3 mm 再每 0.5 mm 细找。
    func solveHeight(_ py: Float, _ c: SIMD2<Float>) -> LineFit? {
        let coarse = stride(from: Float(0), through: 0.3, by: 0.002).compactMap { evaluate($0, py, c, minCount: minLines) }
        guard let b0 = coarse.min(by: { $0.score < $1.score }) else { return nil }
        let fine = stride(from: max(0, b0.height - 0.003), through: b0.height + 0.003, by: 0.0005)
            .compactMap { evaluate($0, py, c, minCount: minLines) }
        guard var best = fine.min(by: { $0.score < $1.score }) else { return nil }
        let alt = coarse.filter { abs($0.height - best.height) >= 0.020 }.map { $0.score }.min() ?? .infinity
        best.separation = alt - best.score
        if best.height > 0.295 { best.separation = 0 }
        return best
    }

    /// LiDAR 在板中心上方量到的高度（相对板面，米）：水平距离板中心 20 mm 以内、比板面高 15 mm 以上的点的九成分位。
    /// 9-23 的数据上约 100 mm，是毂顶附近；9-22 的记录里 LiDAR 对架高的小物体量得偏低 15 到 25 mm。只作暂定与核对。
    public static func columnHeight(depth: [Float], width: Int, height: Int, camera: GuideCamera,
                                    centre: SIMD2<Float>, planeY: Float, radius: Float = 0.02) -> Float? {
        guard depth.count == width * height, width > 0, height > 0 else { return nil }
        let cam = camera.scaled(toWidth: width, height: height)
        let m = cam.transform.columns
        var hs: [Float] = []
        for row in 0..<height {
            for col in 0..<width {
                let z = depth[row * width + col]
                guard z.isFinite, z > 0.05, z < 1.5 else { continue }
                let x = (Float(col) - cam.cx) / cam.fx * z
                let y = -(Float(row) - cam.cy) / cam.fy * z
                let wx = m.0.x * x + m.1.x * y - m.2.x * z + m.3.x
                let wz = m.0.z * x + m.1.z * y - m.2.z * z + m.3.z
                let dx = wx - centre.x, dz = wz - centre.y
                guard dx * dx + dz * dz <= radius * radius else { continue }
                let hgt = m.0.y * x + m.1.y * y - m.2.y * z + m.3.y - planeY
                if hgt >= 0.015, hgt <= 0.30 { hs.append(hgt) }
            }
        }
        guard hs.count >= 5 else { return nil }
        return quantile(hs, 0.9)
    }

    /// 定位的说明，状态里显示；定下的位置没有说明。
    public var note: String? {
        guard location != nil, provisional else { return nil }
        let h = Int(((usedHeight ?? 0) * 1000).rounded())
        if frontHeight != nil { return "位置暂定：高度按正前方量的约 \(h) mm" }
        let height = columns.count >= provisionalMinColumns ? "高度按 LiDAR 约 \(h) mm" : "还没有 LiDAR 高度，先按贴着板面"
        return directionFromBoard ? "位置暂定：框的方向按板的长边（还没分出桨的方向），\(height)" : "位置暂定：\(height)"
    }

    /// 写进 coverage.json 的板模式部分。
    public func summary() -> [String: Any] {
        var out: [String: Any] = ["board_sightings": boardCount, "prop_line_sightings": lineCount,
                                  "partial_line_sightings": partialLineCount, "lidar_column_samples": columnCount,
                                  "provisional": provisional, "direction_from_board": directionFromBoard]
        if let y = planeY { out["board_plane_y_m"] = Double(y); out["board_plane_from_size"] = planeFromSize }
        if let c = centre { out["board_centre_world_xz_m"] = [Double(c.x), Double(c.y)] }
        if let h = heightAboveBoard { out["prop_above_board_m"] = Double(h) }
        if let h = usedHeight { out["prop_above_board_used_m"] = Double(h) }
        out["prop_axis_offset_from_board_centre_m"] = Double(usedOffset)
        out["height_method"] = heightAboveBoard != nil ? "front_profile_mid"
            : (location == nil ? "none" : (frontHeight != nil ? "front_profile_provisional"
                : (columns.count >= provisionalMinColumns ? "lidar_column" : "board_surface")))
        if !columns.isEmpty { out["lidar_column_p90_median_m"] = Double(Self.median(columns)) }
        var views: [String: Any] = ["top_passed": topPassed, "front_passed": frontPassed, "end_passed": endPassed,
                                    "front_valid_measurements": frontValid, "end_valid_measurements": endValid,
                                    "thresholds": ["top_min_lines": topMinLines, "top_min_overhead": topMinOverhead,
                                                   "overhead_el_deg": Double(overheadEl),
                                                   "front_needed": frontNeeded, "front_max_range_m": Double(frontMaxRange),
                                                   "end_needed": endNeeded, "end_max_range_m": Double(endMaxRange),
                                                   "pass_window_s": passWindow, "front_pass_max_el_deg": Double(frontPassMaxEl)],
                                    "front_valid_too_high": frontTooHigh]
        if let h = frontHeight { views["front_mid_m"] = Double(h) }
        if let t = frontTilt { views["front_tilt_deg"] = Double(t) }
        if let h = endHeight { views["end_mid_m"] = Double(h) }
        if let w = endWidth { views["end_width_m"] = Double(w) }
        views["end_timed_out"] = endTimedOut
        views["end_attempts"] = endAttempts
        views["end_dwell_s"] = endDwell
        views["end_timeout_s"] = endTimeout
        if let t = endTimedOutAt { views["end_timed_out_at"] = t }
        if let m = frontRecent.last {
            views["front_last"] = ["mid_m": Double(m.mid), "top_m": Double(m.top), "bottom_m": Double(m.bottom),
                                   "spread_m": Double(m.spread), "lines": m.lines.count, "el_deg": Double(m.el),
                                   "tilt_deg": Double(m.tiltDeg)]
        }
        out["views"] = views
        if let h = settledHeight {
            var r: [String: Any] = ["settled_mid_m": Double(h), "valid_measurements": refineValid, "updates": refineUpdates,
                                    "max_el_deg": Double(refineMaxEl), "threshold_m": Double(refineThreshold)]
            if !refineTilts.isEmpty { r["recent_tilt_deg"] = Double(Self.median(refineTilts)) }
            r["stale_anchor"] = refineStale
            r["max_anchor_age_s"] = refineMaxAnchorAge
            out["refine"] = r
        }
        // 重新锚定（2026-10-04）
        var an: [String: Any] = ["source": anchorExpected ? "aruco" : "board_detector", "sightings": anchorSightings,
                                 "accepted": anchorAccepted, "rejected_gate": anchorRejectedGate, "rejected_far": anchorRejectedFar,
                                 "jumps": anchorJumps, "max_shift_m": Double(anchorMaxShift),
                                 "shift_m": [Double(shift.x), Double(shift.y), Double(shift.z)],
                                 "thresholds": ["near_m": Double(anchorNear), "agree_m": Double(anchorAgree),
                                                "confirm_window_s": anchorConfirmWindow, "run_count": anchorRunCount, "max_rms_px": Double(anchorMaxRmsPx),
                                                "min_markers": anchorMinMarkers, "max_tilt_deg": Double(anchorMaxTiltDeg)]]
        if let t = anchorTime { an["last_time"] = t }
        an["history"] = anchorHistory.map { [$0.t, Double($0.shift.x), Double($0.shift.y), Double($0.shift.z)] }
        out["anchor"] = an
        out["prop_sat_cap"] = propSatCap
        if let f = lastFit {
            out["line_consistency_check"] = ["height_m": Double(f.height), "spread_m": Double(f.score), "offset_m": Double(f.offset),
                                             "view_spread": Double(f.viewSpread), "separation_m": Double(f.separation),
                                             "inliers": f.inliers]
        }
        return out
    }
}

/// 板模式的一次找桨：GuideEngine 与回放程序（Core/Tests/GuideReplay.swift）调用同一个函数。
/// 同时给出这一步的提示和画面上要画的东西（板外形、程序找到的中线和上下沿）。
public struct BoardGuide {
    public var detector: BoardDetector
    public var locator: BoardPropLocator
    /// 板已知、板没有完整进画面时，在投影的板外形里分出的中线，方向要与已有中线相差不超过这么多（度）。
    public var maxPartialAngleDeg: Float = 20
    /// 手机离板面的高度（米）低于 closeLimit 算太近、高于 farLimit 算太远，只在找板失败时用来写提示。
    /// 建议 40 到 50 cm：画面竖向视场约 44°，板短边 174 mm 在 40 cm 高时占画面高度一半多一点，架高 100 mm 的 279 mm 长的桨也放得下。
    public var closeLimit: Float = 0.28
    public var farLimit: Float = 0.70
    /// 低角度测量的视角范围：仰角（度，相对当时的桨心；正前方 3° 到 28°，一端 3° 到 18°），方位离正前方（90°、270°）
    /// 或一端（0°、180°）不超过 viewHalfWidth 度，相机离桨心不超过 maxViewDistance 米。一端的仰角上限低：远近两个叶尖投到过桨心的
    /// 平面上上下拉开约 ±R·tanθ，θ 大了近处叶尖的下沿会落到板面以下（见 PropProfiler.end）。
    public var viewEl: ClosedRange<Float> = 3...28
    public var endViewEl: ClosedRange<Float> = 3...18
    /// 一端：相机离桨心至少这么远（米），两个叶尖都要在画面里；太近时近处的桨叶占满画面。
    public var minEndDistance: Float = 0.30
    public var viewHalfWidth: Float = 30
    public var maxViewDistance: Float = 0.65

    // 统计，写进 coverage.json 的 board 一节
    public private(set) var failureCounts: [String: Int] = [:]
    public private(set) var tooCloseCount = 0
    public private(set) var tooFarCount = 0
    public private(set) var partialAttempts = 0
    public private(set) var partialRejectedByDirection = 0
    public private(set) var profileAttempts: [String: Int] = [:]
    public private(set) var profileFailures: [String: Int] = [:]
    /// 正前方各条竖线失败的原因与次数（2026-10-03 加），回放统计用
    public var lineFailures: [String: Int] = [:]
    /// 最近一次正前方测量的逐线情况（提示与画面叠加用）
    public var lastDiagnostics: ProfileDiagnostics?
    /// 调试用，见 ProfileSampler.onSamples
    public var onSamples: (([SIMD2<Float>], [Bool], [SIMD3<Float>]) -> Void)?

    public struct Step {
        public var board: BoardSighting?
        public var line: PropLineSighting?
        /// 这条中线是板没有完整进画面时，在投影的板外形里分出的。
        public var partial = false
        public var failure: BoardDetectFailure?
        public var column: Float?
        public var locationChanged = false
        /// 1：正上方找板、看清桨；2：低角度，正前方与一端；3：三个视角都通过，绕圈采集。
        public var step = 1
        public var hint = ""
        /// 画面上要画的板外形（世界系，米）：板已知时是板的四个角；否则是这一帧认出的亮块凸包投到板面上；都没有时为 nil。
        public var outline: [SIMD3<Float>]?
        /// 这一帧的视角（只在第 2 步和定下后的修正里判断）与低角度测量的结果。
        public var view: LocateView?
        public var measurement: ProfileMeasurement?
        public var profileFailure: ProfileFailure?
        /// 画面上要画的程序找到的东西（世界系折线）：第 1 步是分出的中线，低角度是各竖线的上下沿和中间高度。
        public var marks: [[SIMD3<Float>]]?
    }

    public init(board: BoardSpec, nominalRadius: Float?) {
        detector = BoardDetector(board: board)
        locator = BoardPropLocator(nominalRadius: nominalRadius)
    }

    /// 开始时（还没看到板）的提示。
    public static let startHint = "第一个位置：桨的正上方。手机横着拿，举到桨的正上方约 40 到 50 cm，镜头朝下，让 iPad 上整块标记板的四条边都在画面里"
    public static let settledHint = "已定位。现在可以自由绕圈采集，按覆盖图走"
    /// 一端等满 endTimeout 秒仍没量到、按正前方的结果定下时的提示（2026-10-03 晚加）
    public static let endTimedOutHint = "一端没量到，按正前方的结果定下，继续采集。现在可以自由绕圈采集，按覆盖图走"

    /// 投影平面的初值（板面高度还没按板的尺寸求出时用）：画面中间一半范围里 LiDAR 点高度的中位数；
    /// 量不到或不像桌面（离相机不到 10 cm 或超过 1.5 m）时按相机下方 0.45 m。板找到后由按板的尺寸反推的板面高度替换。
    public static func planeGuess(depth: [Float]?, width: Int, height: Int, camera: GuideCamera) -> Float {
        let fallback = camera.position.y - 0.45
        guard let depth, depth.count == width * height, width > 4, height > 4, camera.forward.y < -0.34 else { return fallback }
        let cam = camera.scaled(toWidth: width, height: height)
        var ys: [Float] = []
        for row in stride(from: height / 4, to: 3 * height / 4, by: 2) {
            for col in stride(from: width / 4, to: 3 * width / 4, by: 2) {
                let z = depth[row * width + col]
                guard z.isFinite, z > 0.05, z < 2 else { continue }
                ys.append((cam.position + z * cam.ray(u: Float(col), v: Float(row))).y)
            }
        }
        guard ys.count >= 50 else { return fallback }
        let y = BoardPropLocator.median(ys)
        let above = camera.position.y - y
        return above >= 0.10 && above <= 1.5 ? y : fallback
    }

    /// 已知的板的四个角（当前世界系，米，在板面高度上；重新锚定后跟着板平移）。板还没定下时为 nil。
    public func knownCorners() -> [SIMD3<Float>]? {
        guard let py = locator.currentPlaneY, let c = locator.currentCentre else { return nil }
        let a = locator.boardAxis(), n = SIMD2<Float>(-a.y, a.x)
        let hw = detector.boardWidth / 2, hh = detector.boardHeight / 2
        let signs: [(Float, Float)] = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        return signs.map { s in
            let p = c + s.0 * hw * a + s.1 * hh * n
            return SIMD3(p.x, py, p.y)
        }
    }

    /// 已知的板按这一帧的相机投到小图上的四边形（可以有一部分在画面外）。板未知、或有角在相机后方时为 nil。
    func projectedBoard(_ camera: GuideCamera, _ w: Int, _ h: Int) -> [SIMD2<Float>]? {
        guard let corners = knownCorners() else { return nil }
        let cam = camera.scaled(toWidth: w, height: h)
        var out: [SIMD2<Float>] = []
        for p in corners {
            guard let q = cam.project(p) else { return nil }
            out.append(SIMD2(q.u, q.v))
        }
        return out
    }

    /// 板没有完整进画面时分出的中线：投到现在用的桨高上，方向要与已有中线相差不超过 maxPartialAngleDeg。没有已有中线时不用。
    func acceptsPartial(_ l: PropLineSighting) -> Bool {
        guard let py = locator.planeY else { return false }
        let y = py + (locator.usedHeight ?? 0)
        let cam = locator.referenceFrozen ? locator.toReference(l.camera) : l.camera     // 中线换到参照世界系比较
        guard let ref = locator.referenceAxis(atY: y), let a = PropLineSighting.hit(cam, l.ray1, y),
              let b = PropLineSighting.hit(cam, l.ray2, y), simd_length(b - a) > 1e-4 else { return false }
        return abs(simd_dot(simd_normalize(b - a), ref)) >= cos(maxPartialAngleDeg * .pi / 180)
    }

    /// 相机相对桨（低角度测量用的桨心与展向）的方位、仰角、距离，以及这是哪个低角度视角（不在范围里时为 nil）。
    public func lowView(camera: SIMD3<Float>) -> (az: Float, el: Float, distance: Float, view: LocateView?)? {
        guard let py = locator.planeY, let f = locator.workingFrame() else { return nil }
        let loc = PropLocation(centre: SIMD3(f.centre.x, py + f.height, f.centre.y), axis: SIMD3(f.axis.x, 0, f.axis.y),
                               radius: locator.radius, detections: 0)
        let a = loc.viewAngles(from: locator.toReference(camera))      // workingFrame 在参照世界系里，相机也换过去
        guard a.distance <= maxViewDistance else { return (a.az, a.el, a.distance, nil) }
        let front = min(abs(ThicknessGrid.azDiff(a.az, 90)), abs(ThicknessGrid.azDiff(a.az, 270)))
        let end = min(abs(ThicknessGrid.azDiff(a.az, 0)), abs(ThicknessGrid.azDiff(a.az, 180)))
        let v: LocateView? = front <= viewHalfWidth && viewEl.contains(a.el) ? .front
            : (end <= viewHalfWidth && endViewEl.contains(a.el) && a.distance >= minEndDistance ? .end : nil)
        return (a.az, a.el, a.distance, v)
    }

    /// 低角度测量。
    mutating func measure(_ view: LocateView, rgb: [UInt8], width w: Int, height h: Int, camera: GuideCamera,
                          depth: [Float], depthWidth: Int, depthHeight: Int, angles: (az: Float, el: Float, distance: Float),
                          time: Double) -> Result<ProfileMeasurement, ProfileFailure>? {
        // 取样在当前世界系里做：板面与桨心都加上重新锚定的平移；量得的高度相对板面，与世界系无关
        guard let py = locator.currentPlaneY, let f0 = locator.workingFrame(),
              var s = ProfileSampler(rgb: rgb, width: w, height: h, camera: camera, depth: depth, depthWidth: depthWidth,
                                     depthHeight: depthHeight, planeY: py) else { return nil }
        let f = (centre: f0.centre + SIMD2(locator.shift.x, locator.shift.z), height: f0.height, axis: f0.axis)
        s.onSamples = onSamples
        s.maxSaturation = max(s.maxSaturation, locator.propSatCap)     // 暖色灯光下与找中线用同一个放宽后的上限（2026-10-10）
        profileAttempts[view.rawValue, default: 0] += 1
        var r: Result<ProfileMeasurement, ProfileFailure>
        if view == .end {
            r = PropProfiler.end(s, centre: f.centre, axis: f.axis, radius: locator.radius, prior: f.height)
            lastDiagnostics = nil
        } else {
            let fd = PropProfiler.frontDiagnosed(s, centre: f.centre, axis: f.axis, radius: locator.radius, prior: f.height)
            r = fd.result
            lastDiagnostics = fd.diag
            for (k, v) in fd.diag.reasons { lineFailures[k.rawValue, default: 0] += v }
        }
        switch r {
        case .success(var m):
            m.time = time; m.camera = camera.position; m.az = angles.az; m.el = angles.el; m.distance = angles.distance
            r = .success(m)
        case .failure(let e):
            profileFailures["\(view.rawValue)_\(e.rawValue)", default: 0] += 1
        }
        return r
    }

    /// rgb：行主序的彩色小图（每格 R、G、B），这一拍没取时为空数组；planeGuess：板面高度求出之前投影用的平面（planeGuess(depth:...)）；
    /// time：这一帧的时间（秒）；anchor：这一帧解出的板位姿（重新锚定用，2026-10-04 加；没有时为 nil）。
    public mutating func step(rgb: [UInt8], width w: Int, height h: Int, camera: GuideCamera, planeGuess: Float,
                              depth: [Float]?, depthWidth: Int, depthHeight: Int, time: Double = 0,
                              anchor: BoardAnchorSighting? = nil) -> Step {
        var st = Step()
        // 重新锚定（正上方通过、参照定住之后）：先用这一帧的板位姿更新平移，后面的取样与画线都在当前世界系里
        if let a = anchor, locator.addAnchor(a) { st.locationChanged = true }
        let haveRGB = rgb.count == w * h * 3 && w > 0 && h > 0
        // 定下后：只在低角度的正前方修正中间高度；没有板位姿来源时用小图找整块板重新锚定
        if locator.settled {
            st.step = 3
            st.hint = locator.endTimedOut ? Self.endTimedOutHint : Self.settledHint
            if anchor == nil, !locator.anchorExpected, haveRGB, let py = locator.currentPlaneY,
               case .success(let b) = detector.detectBoard(luma: BoardDetector.luma(rgb, count: w * h), width: w, height: h,
                                                          camera: camera, planeY: py, planeKnown: true) {
                st.board = b
                if locator.addAnchor(board: b, time: time) { st.locationChanged = true }
            }
            st.outline = knownCorners()
            if haveRGB, let d = depth, let lv = lowView(camera: camera.position), lv.view == .front, lv.el < locator.refineMaxEl,
               let r = measure(.front, rgb: rgb, width: w, height: h, camera: camera, depth: d, depthWidth: depthWidth,
                               depthHeight: depthHeight, angles: (lv.az, lv.el, lv.distance), time: time) {
                st.view = .front
                switch r {
                case .success(let m):
                    st.measurement = m; st.marks = m.marks()
                    if locator.refine(m) { st.locationChanged = true }
                case .failure(let e):
                    st.profileFailure = e
                }
            }
            return st
        }
        guard haveRGB else { return st }
        let luma = BoardDetector.luma(rgb, count: w * h)
        let planeY = locator.currentPlaneY ?? planeGuess
        switch detector.detectBoard(luma: luma, width: w, height: h, camera: camera, planeY: planeY, planeKnown: locator.planeFromSize) {
        case .success(let b):
            st.board = b
            st.line = detector.detectPropLine(rgb: rgb, luma: luma, width: w, height: h, camera: camera, region: b.hull)
            // 参照定住以后、没有板位姿来源时，整块板当作板位姿重新锚定
            if locator.referenceFrozen, anchor == nil, !locator.anchorExpected, locator.addAnchor(board: b, time: time) {
                st.locationChanged = true
            }
        case .failure(let e):
            st.failure = e
            failureCounts[e.rawValue, default: 0] += 1
            if e != .lookingAway {
                let above = camera.position.y - planeY
                if above < closeLimit { tooCloseCount += 1 } else if above > farLimit { tooFarCount += 1 }
            }
            // 板已知：把板的外形投到画面里当范围找中线，板被画面边缘切掉的帧也能用
            if e != .lookingAway, let region = projectedBoard(camera, w, h) {
                partialAttempts += 1
                if let l = detector.detectPropLine(rgb: rgb, luma: luma, width: w, height: h, camera: camera, region: region) {
                    if acceptsPartial(l) { st.line = l; st.partial = true } else { partialRejectedByDirection += 1 }
                }
            }
        }
        // LiDAR 在板中心上方量高度：板已知后每一帧都量，板没有完整进画面的帧也量（当前世界系里的板中心与板面）
        if let c = locator.currentCentre, let py = locator.currentPlaneY, let d = depth {
            st.column = BoardPropLocator.columnHeight(depth: d, width: depthWidth, height: depthHeight, camera: camera,
                                                      centre: c, planeY: py)
        }
        let knewBoard = locator.centre != nil
        if st.board != nil || st.line != nil || st.column != nil {
            if locator.add(board: st.board, line: st.line, column: st.column, time: time) { st.locationChanged = true }
        }
        // 这一帧刚把板定下：马上量一次 LiDAR，第一个暂定框就按 LiDAR 高度画，不先画在板面上
        if !knewBoard, st.column == nil, let c = locator.centre, let py = locator.planeY, let d = depth,
           let col = BoardPropLocator.columnHeight(depth: d, width: depthWidth, height: depthHeight, camera: camera, centre: c, planeY: py) {
            st.column = col
            if locator.add(board: nil, line: nil, column: col, time: time) { st.locationChanged = true }
        }
        // 第 2 步：低角度的正前方、一端
        var lv: (az: Float, el: Float, distance: Float, view: LocateView?)?
        if locator.topPassed {
            lv = lowView(camera: camera.position)
            if let v = lv, let view = v.view, let d = depth,
               (view == .front && !locator.frontPassed) || (view == .end && !locator.endPassed),
               let r = measure(view, rgb: rgb, width: w, height: h, camera: camera, depth: d, depthWidth: depthWidth,
                               depthHeight: depthHeight, angles: (v.az, v.el, v.distance), time: time) {
                st.view = view
                switch r {
                case .success(let m):
                    st.measurement = m; st.marks = m.marks()
                    if locator.add(measurement: m) { st.locationChanged = true }
                case .failure(let e):
                    st.profileFailure = e
                    st.marks = lastDiagnostics.map { $0.segments + $0.found }
                }
            } else {
                st.view = lv?.view
            }
            // 正前方通过后、一端还没通过：在一端的位置上累计满 endTimeout 秒就按正前方的结果定下（2026-10-03 晚加）
            if locator.frontPassed, !locator.endPassed, !locator.settled {
                let atEnd = lv?.view == .end
                if locator.noteEndView(atEnd: atEnd, attempted: atEnd && st.view == .end && depth != nil, time: time) {
                    st.locationChanged = true
                }
            }
        } else if let l = st.line, let py = locator.currentPlaneY, let f = locator.workingFrame() {
            // 第 1 步：把分出的中线按现在用的桨高画出来（第 1 步里平移还是 0）
            let y = py + f.height
            if let a = PropLineSighting.hit(l.camera, l.tip1, y), let b = PropLineSighting.hit(l.camera, l.tip2, y) {
                st.marks = [[SIMD3(a.x, y, a.y), SIMD3(b.x, y, b.y)]]
            }
        }
        st.step = locator.settled ? 3 : (locator.topPassed ? 2 : 1)
        st.hint = hint(st, above: camera.position.y - planeY, low: lv)
        if let k = knownCorners() {
            st.outline = k
        } else if let b = st.board {
            let cam = camera.scaled(toWidth: w, height: h)
            let pts = b.hull.compactMap { cam.hitTable(u: $0.x, v: $0.y, tableY: b.planeY) }
            if pts.count == b.hull.count { st.outline = pts }
        }
        return st
    }

    /// 第 2 步的视角说明。front：正前方还是一端。
    static func viewInstruction(_ v: LocateView) -> String {
        v == .front
            ? "站到桨的正前方：桨横在你面前，你对着一片桨叶的中段、与桨垂直（自己这一侧就行）。蹲低，让手机只比桨略高（镜头仰角约 5° 到 15°，高于 16° 量的不算数），离桨约 30 到 40 cm，整支桨在画面里，拿稳 2 秒"
            : "走到桨的一端（左端、右端都可以）：沿着桨的长度方向看过去，桨的一端正对着你。蹲得比正前方更低，手机只比桨高一点（仰角约 5° 到 15°），离桨心约 30 到 40 cm，拿稳 2 秒"
    }

    /// 低角度测量失败时给操作者的话（2026-10-03 改）：按逐条竖线失败最多的原因如实说，不再一律说“靠近”。
    /// 13:08 的真机会话里 Andy 已在 31 cm，原来的提示仍让他“靠近到约 30 到 40 cm”。
    static func failureText(_ e: ProfileFailure, _ d: ProfileDiagnostics?) -> String {
        let look = "画面上的青色竖线是程序在找桨叶上下沿的地方"
        switch e {
        case .inconsistent:
            return "各条竖线量到的高度不一致：拿稳不动，等 1 秒。" + look
        case .oneSided:
            let side = d.map { "（左右两边找到 \($0.okNeg) 条、\($0.okPos) 条）" } ?? ""
            return "只在一片桨叶上找到上下沿\(side)：另一片桨叶后面的背景与桨叶颜色太接近或太乱。左右挪几厘米或稍微升高、降低手机，"
                + "让两片桨叶后面都是离得远、颜色与桨叶不同的东西。" + look
        case .fewLines:
            switch d?.mainReason {
            case .lowContrast?, .noEdge?:
                return "桨叶的上下沿与后面的背景分不清（颜色太接近，或背景太乱）：左右挪几厘米或稍微升高、降低手机，"
                    + "让桨叶后面是离得远、颜色与桨叶不同的东西（深色或浅色的墙都可以）。" + look
            case .touching?:
                return "竖线上桨叶贴着别的东西（例如支撑物或后面的杂物）：左右挪几厘米，让桨叶上下都露出背景。" + look
            case .noForeground?, .badLength?:
                return "竖线上没认出桨叶（LiDAR 量不出桨叶，颜色上也分不出）：拿稳 2 秒；如果竖线没有穿过桨叶，"
                    + "说明程序记的桨位置不对，回到正上方再看一次。" + look
            default:
                return "没找到桨的上下沿：拿稳 2 秒。" + look
            }
        }
    }

    /// 这一步给操作者的提示。above：手机比板面（板面还没求出时比估计的平面）高多少，米。low：第 2 步里相机相对桨的角度。
    func hint(_ st: Step, above: Float, low: (az: Float, el: Float, distance: Float, view: LocateView?)?) -> String {
        let cm = Int((above * 100).rounded())
        let close = "手机离板面只有约 \(cm) cm，太近：抬高到约 40 到 50 cm，让板的四条边都在画面里"
        let far = "手机离板面约 \(cm) cm，太远：靠近到约 40 到 50 cm"
        let L = locator
        switch st.step {
        case 3:
            return L.endTimedOut ? Self.endTimedOutHint : Self.settledHint
        case 2:
            // 先做还没通过的那一个：正前方优先
            let target: LocateView = !L.frontPassed ? .front : .end
            let done = L.frontPassed ? "正前方已量好（桨的中间比板面高约 \(Int(((L.frontHeight ?? 0) * 1000).rounded())) mm）。"
                : (L.endPassed ? "一端已看好。" : "")
            let lead = L.requireEnd ? "第 2 步之" + (target == .front ? "一" : "二") + "，" + done : "第 2 步，" + done
            guard let lv = low else { return lead + Self.viewInstruction(target) }
            let elText = "现在仰角约 \(Int(lv.el.rounded()))°"
            if lv.distance > maxViewDistance {
                return lead + "离桨太远（约 \(Int((lv.distance * 100).rounded())) cm）：靠近到约 30 到 40 cm。" + Self.viewInstruction(target)
            }
            if lv.el > (target == .front ? viewEl : endViewEl).upperBound {
                return lead + "太高（\(elText)）：蹲低，让手机只比桨略高。" + Self.viewInstruction(target)
            }
            if lv.el < viewEl.lowerBound {
                return lead + "太低（\(elText)），镜头比桨还低：稍微抬高。" + Self.viewInstruction(target)
            }
            // 方位：要转到哪个方位（离现在最近的那一个）；方位角增大的方向是操作者的右手边
            let centres: [Float] = target == .front ? [90, 270] : [0, 180]
            let goal = centres.min { abs(ThicknessGrid.azDiff(lv.az, $0)) < abs(ThicknessGrid.azDiff(lv.az, $1)) }!
            let off = ThicknessGrid.azDiff(goal, lv.az)
            if lv.view != target {
                let side = off > 0 ? "右" : "左"
                let what = target == .front ? "正对桨叶中段、与桨垂直" : "正对桨的一端、沿着桨看过去"
                return lead + "往\(side)绕约 \(Int(abs(off).rounded()))°，" + what + "。" + Self.viewInstruction(target)
            }
            let recent = target == .front ? L.frontRecent : L.endRecent
            let n = recent.count
            let need = target == .front ? L.frontNeeded : L.endNeeded
            let name = target == .front ? "正前方" : "一端"
            if target == .front, lv.el > L.frontPassMaxEl {
                return lead + "\(name)位置对了（\(elText)），再蹲低一点，让仰角在 \(Int(L.frontPassMaxEl))° 以下：仰角高时量得的高度受桨心位置影响大，不算数"
            }
            let wait = target == .end && L.requireEnd
                ? "（在这里再等约 \(max(0, Int((L.endTimeout - L.endDwell).rounded(.up)))) 秒仍量不到，就按正前方的结果定下）" : ""
            if let e = st.profileFailure {
                return lead + "\(name)位置对了（\(elText)、离桨约 \(Int((lv.distance * 100).rounded())) cm），但" + Self.failureText(e, lastDiagnostics) + wait
            }
            if n >= need {
                let mids = recent.map { $0.mid }
                let range = (mids.max()! - mids.min()!) * 1000
                return lead + "\(name)最近 \(Int(L.passWindow)) 秒内已量 \(n) 次，但高度最多相差 \(Int(range.rounded())) mm（要 \(Int((target == .front ? L.frontMaxRange : L.endMaxRange) * 1000)) mm 以内）：拿稳不动，再量几次"
            }
            return lead + "\(name)位置对了（\(elText)），正在量：最近 \(Int(L.passWindow)) 秒内已有 \(n)/\(need) 次，拿稳。画面上的青色竖线是程序找到的桨的上沿和下沿"
        default:
            if L.boardKnown {
                let n = L.lines.count
                if st.failure == .lookingAway { return "已找到板。镜头朝下，在桨的正上方对着桨，整支桨留在画面里" }
                return "已找到板。在桨的正上方拿稳，整支桨留在画面里，等程序看清桨的方向（已分出 \(min(n, L.topMinLines))/\(L.topMinLines) 次；"
                    + "画面上青色的线是程序找到的桨）"
            }
            if st.board != nil {
                return "已看到整块标记板（\(min(L.boardCount, L.minBoards))/\(L.minBoards) 次）：手机拿稳，板留在画面里"
            }
            guard let e = st.failure else { return Self.startHint }
            switch e {
            case .lookingAway:
                return "镜头朝下：" + Self.startHint
            case .noBrightBlob:
                if above > farLimit { return far }
                return "画面里没有像标记板的亮块：确认 iPad 已显示标记板、亮度够，从桨的正上方约 40 到 50 cm 对着它"
            case .notBoardLike:
                if above < closeLimit { return close }
                if above > farLimit { return far }
                return "画面里的亮块不像标记板：" + Self.startHint
            case .cutByEdge:
                if above < closeLimit { return close }
                return "标记板被画面边缘切掉了：后退一点或抬高手机，让板的四条边都在画面里"
            case .tooLarge:
                return "认出的亮块比标记板大：板旁边不要放白色的东西，iPad 上板外应是黑色"
            case .tooSmall:
                return "标记板被挡住了一部分：手和别的东西从板上拿开，桨和瓶子放在板中央"
            case .fewMarkers:
                if above > farLimit { return far }
                return "看不清板上的标记：手机拿稳、等对焦清楚，板上不要有反光"
            }
        }
    }

    /// 写进 coverage.json 的 board 一节：定位的结果加上各种失败原因的次数、低角度测量的次数。
    public func summary() -> [String: Any] {
        var out = locator.summary()
        out["board_failures"] = failureCounts
        out["board_failures_too_close"] = tooCloseCount
        out["board_failures_too_far"] = tooFarCount
        out["partial_attempts"] = partialAttempts
        out["partial_rejected_by_direction"] = partialRejectedByDirection
        out["profile_attempts"] = profileAttempts
        if !lineFailures.isEmpty { out["profile_line_failures"] = lineFailures }
        out["profile_failures"] = profileFailures
        return out
    }
}

// MARK: - 两端共用的调度（iPhone 端用 ARFrame 喂，Mac 端用实时收到的帧喂）

/// 提示的当前状态，给界面显示用；也能编码后在两端之间传。
public struct GuideStatus: Codable, Equatable {
    public var located = false
    public var hint = "正在确定桌面高度：请从上方对着桌面"
    /// 几个字的原因，给小窗用；还没找到桨时为空。
    public var brief = ""
    public var summary = ""
    public var qualifies = false
    public var az: Float?
    public var el: Float?
    /// 各圈各格的帧数，顺序同 CoverageGrid.bands。旧版只发前三圈。
    public var counts: [[Int]] = CoverageGrid.bands.map { [Int](repeating: 0, count: $0.sectors) }
    public var minFrames = 3
    /// 桨是否垫高了：决定覆盖图上平视圈画成要求的（实线）还是不要求的（虚线）。
    public var raised = false
    /// 固定下来的桨的位置（世界系，米）与画框线用的半径：Mac 端用它把框线画在收到的画面上，与手机上看到的相同。
    public var centre: [Float]?
    public var axis: [Float]?
    public var radius: Float?
    /// 板模式的步骤：1 正上方找板、看清桨，2 低角度从正前方和一端看（2026-10-03 起；原来是从桨的两侧斜看），
    /// 3 已定位、绕圈采集，4 四环都已够、补测厚度的格子（2026-09-28 加；测厚度的格子也够了仍是 4，提示是可以结束）。
    /// 颜色模式为 nil（旧版手机也不发）。
    public var step: Int?
    /// 画面上要画的标记板外形（世界系，米；每个点 x、y、z，按顺序连成闭合折线）。板已知时是板的四个角，还不知道时是
    /// 最近 1.5 秒内认出的亮块凸包投到板面上；没有时为 nil。两端都按各自这一帧的相机投到画面上画，与框线同一个做法：
    /// 状态约每 0.2 到 0.5 秒才发一次，其间相机在动，按像素坐标发会画偏。
    public var boardOutline: [[Float]]?
    /// 测厚度的格子（ThicknessGrid，2026-09-28）：各格够数的段数、计入的位置数，顺序同 ThicknessGrid 的下标；一格要 thickMinPasses 段。
    /// 旧版手机不发，这时覆盖图不画这组格子。
    public var thickPasses: [Int]?
    public var thickFrames: [Int]?
    public var thickMinPasses: Int?
    /// 板模式定位时程序找到的东西（2026-10-03 加；世界系折线，每条是若干个 x、y、z）：第 1 步是分出的桨的中线，
    /// 第 2 步和定下后的修正是低角度量到的各处上下沿和中间高度。最近 1.5 秒内没有新结果时为 nil；旧版手机不发。
    public var locateMarks: [[[Float]]]?
    /// 明暗格（闪光灯按位姿触发，2026-10-10 加；Andy 10-10 定：四环的一格位置够了但这一格闪光灯还没记到，不算完成、不标绿）：
    /// 各格已记到的开关帧对数、每格要几对、各环格数（TorchCellsSpec.ring_sectors；环的仰角范围与四环的低、中、高圈相同）。
    /// 不按位姿触发或旧版手机不发，为 nil，这时四环只按位置。
    public var torchPairs: [Int]?
    public var torchMinPairs: Int?
    public var torchRingSectors: [Int]?
    /// 板模式（2026-10-25，Andy 定：覆盖图只认合格板位姿）：这一拍发状态时，最近一次解板位姿是否合格（≥ 4 个标记、RMS 过门槛、不旧于 0.6 秒）。
    /// 不合格时这些帧不计入覆盖，hint 说明原因。颜色模式、没有板位姿求解器或旧版手机为 nil。
    public var boardPoseOK: Bool?

    public init() {}

    /// 四环的一格对应的明暗格：按这一格方位中点所在的明暗格（低、中圈 15° 一格对 30° 一格，高圈 30° 对 45°）；平视圈或没有明暗格时为 nil。
    public static func torchCell(ringSectors: [Int]?, band: Int, sector: Int) -> Int? {
        guard let rs = ringSectors, band < rs.count, band < CoverageGrid.levelBand, band < CoverageGrid.bands.count else { return nil }
        let n = CoverageGrid.bands[band].sectors
        let azMid = (Double(sector) + 0.5) * 360.0 / Double(n)
        let start = rs.prefix(band).reduce(0, +)
        return start + min(rs[band] - 1, Int(azMid / (360.0 / Double(rs[band]))))
    }
    public func torchCell(band: Int, sector: Int) -> Int? { Self.torchCell(ringSectors: torchRingSectors, band: band, sector: sector) }
    public func torchDone(cell c: Int) -> Bool {
        guard let p = torchPairs, c < p.count else { return false }
        return p[c] >= (torchMinPairs ?? 1)
    }
    /// 这一格算完成：位置够了，而且有明暗格时这一格的闪光灯也记到了（2026-10-10）。
    public func sectorComplete(band: Int, sector: Int) -> Bool {
        guard covered(band: band, sector: sector) else { return false }
        guard torchPairs != nil, let c = torchCell(band: band, sector: sector) else { return true }
        return torchDone(cell: c)
    }

    public func thickDone(_ c: Int) -> Bool {
        guard let p = thickPasses, c < p.count else { return false }
        return p[c] >= (thickMinPasses ?? 5)
    }

    public var boardOutlinePoints: [SIMD3<Float>]? {
        guard let o = boardOutline, o.count >= 3, o.allSatisfy({ $0.count == 3 }) else { return nil }
        return o.map { SIMD3($0[0], $0[1], $0[2]) }
    }

    /// 板模式各步的标题，两端界面共用。
    public static func stepTitle(_ step: Int) -> String {
        switch step {
        case 1: return "第 1 步（共 4 步）：在桨的正上方，找板、看清桨"
        case 2: return "第 2 步（共 4 步）：蹲低，从桨的正前方看一次"
        case 3: return "第 3 步（共 4 步）：绕圈采集"
        default: return "第 4 步（共 4 步）：测厚度，在桨的两侧从低到高抬"
        }
    }

    public var propLocation: PropLocation? {
        guard let c = centre, let a = axis, c.count == 3, a.count == 3, let r = radius else { return nil }
        return PropLocation(centre: SIMD3(c[0], c[1], c[2]), axis: SIMD3(a[0], a[1], a[2]), radius: r, detections: 0)
    }

    public func covered(band: Int, sector: Int) -> Bool {
        band < counts.count && sector < counts[band].count && counts[band][sector] >= minFrames
    }

    /// 缺哪个键就用默认值：旧版手机发来的状态没有 raised、step、boardOutline。
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        located = try c.decodeIfPresent(Bool.self, forKey: .located) ?? false
        hint = try c.decodeIfPresent(String.self, forKey: .hint) ?? ""
        brief = try c.decodeIfPresent(String.self, forKey: .brief) ?? ""
        summary = try c.decodeIfPresent(String.self, forKey: .summary) ?? ""
        qualifies = try c.decodeIfPresent(Bool.self, forKey: .qualifies) ?? false
        az = try c.decodeIfPresent(Float.self, forKey: .az)
        el = try c.decodeIfPresent(Float.self, forKey: .el)
        counts = try c.decodeIfPresent([[Int]].self, forKey: .counts) ?? counts
        minFrames = try c.decodeIfPresent(Int.self, forKey: .minFrames) ?? 3
        raised = try c.decodeIfPresent(Bool.self, forKey: .raised) ?? false
        centre = try c.decodeIfPresent([Float].self, forKey: .centre)
        axis = try c.decodeIfPresent([Float].self, forKey: .axis)
        radius = try c.decodeIfPresent(Float.self, forKey: .radius)
        step = try c.decodeIfPresent(Int.self, forKey: .step)
        boardOutline = try c.decodeIfPresent([[Float]].self, forKey: .boardOutline)
        thickPasses = try c.decodeIfPresent([Int].self, forKey: .thickPasses)
        thickFrames = try c.decodeIfPresent([Int].self, forKey: .thickFrames)
        thickMinPasses = try c.decodeIfPresent(Int.self, forKey: .thickMinPasses)
        locateMarks = try c.decodeIfPresent([[[Float]]].self, forKey: .locateMarks)
        torchPairs = try c.decodeIfPresent([Int].self, forKey: .torchPairs)
        torchMinPairs = try c.decodeIfPresent(Int.self, forKey: .torchMinPairs)
        torchRingSectors = try c.decodeIfPresent([Int].self, forKey: .torchRingSectors)
        boardPoseOK = try c.decodeIfPresent(Bool.self, forKey: .boardPoseOK)  // 2026-10-25：没有这一行时 Mac 端解码会丢掉这个键（引擎回放的编码解码检查查出）
    }

    public var locateMarkLines: [[SIMD3<Float>]]? {
        guard let m = locateMarks else { return nil }
        let out = m.compactMap { line -> [SIMD3<Float>]? in
            let pts = line.compactMap { $0.count == 3 ? SIMD3($0[0], $0[1], $0[2]) : nil }
            return pts.count >= 2 ? pts : nil
        }
        return out.isEmpty ? nil : out
    }
}

/// 一次找桨要用的输入：彩色小图（每格 R、G、B）与深度。
public struct GuideInputs {
    public var rgb: [UInt8]
    public var gridW: Int
    public var gridH: Int
    public var depth: [Float]
    public var conf: [UInt8]?
    public var depthW: Int
    public var depthH: Int
    /// 重新锚定用的灰度图（2026-10-04 加）：原图按 GuideRequest.lumaFactor 缩小，行主序，一个像素一个字节。不要时为 nil。
    public var luma: [UInt8]?
    public var lumaW = 0
    public var lumaH = 0
    public init(rgb: [UInt8], gridW: Int, gridH: Int, depth: [Float], conf: [UInt8]?, depthW: Int, depthH: Int,
                luma: [UInt8]? = nil, lumaW: Int = 0, lumaH: Int = 0) {
        self.rgb = rgb; self.gridW = gridW; self.gridH = gridH
        self.depth = depth; self.conf = conf; self.depthW = depthW; self.depthH = depthH
        self.luma = luma; self.lumaW = lumaW; self.lumaH = lumaH
    }

    /// 原图的亮度平面按 factor 缩小（每格取 factor×factor 个像素的平均），重新锚定解板位姿用。
    public static func lumaDown(y yp: UnsafePointer<UInt8>, yStride: Int, width W: Int, height H: Int, factor f: Int)
        -> (luma: [UInt8], w: Int, h: Int)? {
        guard f >= 1, W >= f, H >= f else { return nil }
        let w = W / f, h = H / f
        var out = [UInt8](repeating: 0, count: w * h)
        let n = UInt32(f * f)
        for j in 0..<h {
            for i in 0..<w {
                var s: UInt32 = 0
                for b in 0..<f {
                    let row = yp + (j * f + b) * yStride + i * f
                    for a in 0..<f { s += UInt32(row[a]) }
                }
                out[j * w + i] = UInt8((s + n / 2) / n)
            }
        }
        return (out, w, h)
    }
}

/// 这一拍引擎要调用方取哪些数据（2026-10-04 加）：rgb 是彩色小图（找板、找中线、低角度测量用），luma 是重新锚定用的缩小灰度图。
public struct GuideRequest {
    public var rgb = true
    public var luma = false
    /// 灰度图相对原图缩小的倍数（4：3840×2160 → 960×540）
    public var lumaFactor = 4
    public init(rgb: Bool = true, luma: Bool = false, lumaFactor: Int = 4) { self.rgb = rgb; self.luma = luma; self.lumaFactor = lumaFactor }
}

extension GuideColour {
    /// 双平面 YCbCr（全量程，CbCr 交错、宽高各减半）缩成 gridW 宽的彩色小图。每格取 3×3 个采样点求平均再换成 RGB。
    public static func rgbGrid(y yp: UnsafePointer<UInt8>, yStride: Int, cbcr cp: UnsafePointer<UInt8>, cbcrStride: Int,
                               width W: Int, height H: Int, gridWidth gw: Int) -> (rgb: [UInt8], w: Int, h: Int)? {
        guard W >= gw, H > 1 else { return nil }
        let cw = W / 2, ch = H / 2
        let gh = Int((Double(gw) * Double(H) / Double(W)).rounded())
        let sx = Float(W) / Float(gw), sy = Float(H) / Float(gh)
        var out = [UInt8](repeating: 0, count: gw * gh * 3)
        for j in 0..<gh {
            for i in 0..<gw {
                var ys: Float = 0, cbs: Float = 0, crs: Float = 0
                for b in 0..<3 {
                    let v = min(H - 1, Int((Float(j) + (Float(b) + 0.5) / 3) * sy))
                    let cv = min(ch - 1, v / 2)
                    for a in 0..<3 {
                        let u = min(W - 1, Int((Float(i) + (Float(a) + 0.5) / 3) * sx))
                        let cu = min(cw - 1, u / 2)
                        ys += Float(yp[v * yStride + u])
                        cbs += Float(cp[cv * cbcrStride + 2 * cu])
                        crs += Float(cp[cv * cbcrStride + 2 * cu + 1])
                    }
                }
                let c = rgb(y: ys / 9, cb: cbs / 9, cr: crs / 9)
                let o = 3 * (j * gw + i)
                out[o] = c.r; out[o + 1] = c.g; out[o + 2] = c.b
            }
        }
        return (out, gw, gh)
    }
}

/// 逐帧调用 process：覆盖统计每帧更新；找桨每 0.25 秒一次，位置固定后每 1 秒一次，在另一个队列上做。
/// board 不为 nil 时是板模式：不用颜色判据，按板找桨（BoardGuide）；位置定下后不再找板，只在低角度（仰角 20° 以下）的正前方
/// 每 0.25 秒量一次桨的上下沿，修正中间高度（2026-10-03）。
public final class GuideEngine {
    public var onStatus: ((GuideStatus) -> Void)?
    /// 第一次固定桨的位置时调用一次。
    public var onLocated: ((PropLocation) -> Void)?
    /// 测厚度的格子里一段刚够数时调用（在调用 process 的线程上），内容写进 events.jsonl 的 thickness_pass 事件。
    /// 2026-10-08 起一段够 3 个位置、仰角范围不到 4° 就离开时也调用，事件里 counted 为 false、reason 为 el_span_below_min。
    public var onThicknessPass: (([String: Any]) -> Void)?
    public let nominalRadius: Float?
    /// 板模式：会话的 meta.json 里 setup 为 tabletop、pose_source 为 board。
    public let boardMode: Bool

    private let work = DispatchQueue(label: "propscan.guide", qos: .utility)
    private let lock = NSLock()
    private var detector = PropDetector()
    // 只在 work 队列上用
    private var table = TableHeightEstimator()
    private var locator = PropLocator()
    // 以下由 lock 保护
    private var location: PropLocation?
    /// 板模式：参照世界系里的桨的位置与重新锚定的平移（2026-10-04）。覆盖统计按参照世界系记（相机位置减去当时的平移），
    /// 这样 ARKit 漂移前后记下的相机位置在同一个坐标系里；框与“能不能计入”按当前世界系判断。颜色模式下平移一直是 0。
    private var baseLocation: PropLocation?
    private var anchorShift = SIMD3<Float>(repeating: 0)
    private var anchorActive = false          // 参照已定住，要取灰度图解板位姿
    /// 覆盖图只认合格板位姿（2026-10-25 Andy 定；2026-11-20 改为 board_gate_v1，Andy 定手机与流水线标准完全一样）：
    /// 有 boardGateSolver 时，只有本身被判定过、且按 board_gate_v1 合格的帧才计入四环与测厚度的格子（不再沿用最近一次解算）。
    /// 判定在单独的 gate 队列上做，一次只做一帧，两次之间至少 boardGateInterval 秒，只判定按视角能计入的帧（view.qualifies 或 countable）；
    /// 做判定期间与间隔里的帧照常保存，只是不计入。
    /// 规则与流水线 propscan/board_gate.py 逐步相同（BoardGate.swift）：1/4 缩小图检测、原图细化角点、固定向内偏差 0.22 mm、
    /// RMS 不超过 4.0 px（原图像素）、至少 4 个标记、相机在板上方。以下由 lock 保护。
    private var lastGate: (time: Double, outcome: BoardGateOutcome)?
    private var gateBusy = false
    private var lastGateSubmit = -Double.infinity
    /// 计数：evaluated* 为判定过的全部帧；counted、skipped* 只数按视角本可计入（view.qualifies）的判定帧；notEvaluated 为按视角本可计入、
    /// 但没有轮到判定的保存帧
    private var gateEvaluated = 0, gateEvaluatedOK = 0, gateCounted = 0, gateNotEvaluated = 0
    private var gateSkipped: [BoardGateReason: Int] = [:]
    /// 提示栏与框的颜色按最近一次判定显示，旧于这个秒数就当没有（只管显示，计入与否按帧本身）
    public var boardGateDisplayMaxAge = 0.5
    private var tableY: Float?
    private var tracker = CoverageTracker()
    private var busy = false
    private var lastDetect = 0.0
    private var lastPublish = 0.0
    private var lastQualifies = false
    private var searchHint = GuideStatus().hint
    private var attempts = 0
    private var successes = 0
    // 桨比桌面高多少（米）：由不同相机位置的两端视线求出，固定后每次检测都用这一个值。只在 work 队列上用。
    private var raiseEstimator = PropRaiseEstimator()
    private var raiseFixed: Float?
    private var raiseForSummary: Float?       // 由 lock 保护
    // 板模式。boardGuide 只在 work 队列上用；summary 时加锁读 boardSummary。
    private var boardGuide: BoardGuide?
    private var boardSummary: [String: Any]?  // 由 lock 保护
    private var locationNote: String?         // 由 lock 保护：暂定位置的说明，接在覆盖摘要后面
    private var provisional = false           // 由 lock 保护：位置是暂定的，仍每 0.25 秒找一次
    // 以下由 lock 保护，板模式用
    private var stepHint: String?             // 第 1、2 步的提示（BoardGuide 写）
    private var boardStep = 1                 // 位置暂定时是第 1 步（正上方）还是第 2 步（低角度）
    private var marks: [[SIMD3<Float>]]?      // 程序找到的东西（中线、上下沿），世界系折线
    private var marksTime = -Double.infinity
    private var boardTimes: [String: Double] = [:]   // 三个视角各在第几秒通过（绝对时间）
    private var outline: [SIMD3<Float>]?      // 画面上画的板外形（世界系）
    private var outlineTime = -Double.infinity
    private var outlineKnown = false          // 板已知：板的四个角，一直画
    private var firstTimestamp: Double?
    private var lastTimestamp = 0.0
    private var provisionalAt: Double?
    private var settledAt: Double?
    /// 板模式定下后取小图与深度的次数（2026-10-03，核对“定下后只在低角度正前方才取”用），写进 coverage.json 的 board 一节
    private var inputsAfterSettled = 0
    /// 板模式定下后的 BoardGuide 副本（由 lock 保护，每次找桨后更新）：process 用它判断这一帧是不是低角度正前方（BoardGuide.lowView），
    /// 只有是的时候才取小图与深度（2026-10-03，Andy 定：定下后其余帧不取）。
    private var settledGuide: BoardGuide?
    /// 还不知道板时，认出的亮块凸包画多久（秒）。
    private let outlineHold = 1.5
    /// 定下后，“已定位，可以自由绕圈”这句提示显示多久（秒），之后换成覆盖图的提示。
    private let settledHintHold = 5.0
    /// 这次采集开了闪光灯按位姿触发（meta.json 的 torch_strobe.mode 为 pose，2026-10-05 加）：第 3 步的提示加上
    /// “每绕完一圈把手机转 180°”“低圈离桨约 25 cm”（GuideLogic.torchLapHint）。init(meta:) 里按 meta 设。
    public var torchPose = false
    /// 明暗格的记到情况（2026-10-10 加）：手机端闪光灯按位姿触发时由 TorchStrober 经 setTorchCells 送来；加锁读写。
    private var torchCells: GuideLogic.TorchCells?
    public func setTorchCells(pairs: [Int], minPairs: Int, ringSectors: [Int]) {
        lock.lock(); defer { lock.unlock() }
        torchCells = GuideLogic.TorchCells(pairs: pairs, minPairs: minPairs, ringSectors: ringSectors)
    }

    /// 重新锚定用的板位姿求解（2026-10-04 加）：在 GuideInputs.luma（缩小的灰度图）上解 ArUco 板位姿，换到当时的世界系。
    /// iPhone 与 Mac 端设成 BoardAnchorSolver（Core/Sources/Board/BoardAnchorSolver.swift，用 OpenCV）；没设时用小图找到的整块板。
    /// 只在 work 队列上调用。
    public var boardAnchorSolver: ((_ luma: [UInt8], _ width: Int, _ height: Int, _ camera: GuideCamera, _ time: Double) -> BoardAnchorSighting?)? {
        didSet {
            let on = boardAnchorSolver != nil
            work.async { [weak self] in self?.boardGuide?.locator.anchorExpected = on }
        }
    }
    /// 平移变了 5 mm 以上时调用（时刻、新的平移，米），写进 events.jsonl 的 board_reanchor 事件。在 work 队列上调用。
    public var onReanchor: ((Double, SIMD3<Float>) -> Void)?
    private var lastReportedShift = SIMD3<Float>(repeating: 0)

    /// 板位姿判定 board_gate_v1（2026-11-20）：原图尺寸的灰度（行宽等于宽）与这一帧的相机 → 判定结果。
    /// iPhone 与 Mac 端设成 BoardGateV1.evaluate（Core/Sources/Board/BoardGate.swift，用 OpenCV）；只在 gate 队列上调用。
    /// 没设时（颜色模式、回放不给判定）覆盖统计与 2026-10-25 之前相同。
    public var boardGateSolver: ((_ luma: [UInt8], _ width: Int, _ height: Int, _ camera: GuideCamera) -> BoardGateOutcome?)?
    /// 两次判定之间至少隔多少秒。0.03 秒：按视角可计入的帧基本每帧都判定（ARKit 每秒 30 帧）；一次判定还没做完时这一帧不判定（gateBusy），
    /// 所以手机算得慢时自动降到它算得动的帧率。9-23 两份会话的位姿回放：每秒只判定 10 帧时覆盖图比每帧判定少 30° 到 75°。
    public var boardGateInterval = 0.03
    private let gateQueue = DispatchQueue(label: "propscan.boardgate", qos: .userInitiated)

    /// board：板模式用的板（会话 meta.json 的 board）；nil 为原来的颜色判据。
    public init(propModel: String, board: BoardSpec? = nil) {
        nominalRadius = GuideLogic.nominalRadius(fromModel: propModel)
        if let r = nominalRadius { detector.lengthRange = (2 * r * 0.75)...(2 * r * 1.25) }
        boardMode = board != nil
        if let b = board {
            boardGuide = BoardGuide(board: b, nominalRadius: nominalRadius)
            searchHint = BoardGuide.startHint
        }
    }

    /// 采集刚开始、还没有发出状态时界面上显示的状态。
    public func initialStatus() -> GuideStatus {
        var st = GuideStatus()
        if boardMode { st.step = 1; st.hint = BoardGuide.startHint }
        return st
    }

    /// 画面上要画的板外形（世界系，米）。板已知时一直有；还不知道板时只在最近 1.5 秒内认出过板时有。
    public func boardOutline() -> [SIMD3<Float>]? {
        lock.lock(); defer { lock.unlock() }
        return currentOutline(lastTimestamp)
    }

    /// 板模式：画面上要画的程序找到的东西（世界系折线）：第 1 步是分出的中线，低角度是各处的上下沿与中间高度。
    /// 只在最近 1.5 秒内有新结果时有。
    public func locateMarks() -> [[SIMD3<Float>]]? {
        lock.lock(); defer { lock.unlock() }
        return currentMarks(lastTimestamp)
    }

    /// 调用方持有 lock。
    private func currentMarks(_ t: Double) -> [[SIMD3<Float>]]? {
        t - marksTime <= outlineHold ? marks : nil
    }

    /// 调用方持有 lock。
    private func currentOutline(_ t: Double) -> [SIMD3<Float>]? {
        guard let o = outline else { return nil }
        return outlineKnown || t - outlineTime <= outlineHold ? o : nil
    }

    /// 按会话的 meta.json 建：平放桌面且 pose_source 为 board 时是板模式。
    public convenience init(meta: SessionMeta) {
        let board = meta.setup == CaptureSetup.tabletop.rawValue && meta.pose_source == PoseSource.board.rawValue
        self.init(propModel: meta.prop_model, board: board ? meta.board : nil)
        torchPose = meta.torch_strobe?.isPose == true
    }

    /// 相机到桨心的距离（米）；还没找到桨时为 nil。估计运动模糊时用。
    public func distance(from position: SIMD3<Float>) -> Double? {
        lock.lock(); defer { lock.unlock() }
        return location.map { Double(simd_length(position - $0.centre)) }
    }

    /// 由相邻两帧的相机估计运动模糊（像素），算法见 GuideLogic.motionBlur。两端都调这一个。
    public func motionBlur(previous: GuideCamera, current: GuideCamera, dt: Double, exposure: Double) -> Double? {
        lock.lock(); let loc = location; lock.unlock()
        return GuideLogic.motionBlur(previous: previous, current: current, dt: dt, exposure: exposure, location: loc, radius: nominalRadius)
    }

    public func box() -> (location: PropLocation, radius: Float, qualifies: Bool)? {
        lock.lock(); defer { lock.unlock() }
        return location.map { ($0, nominalRadius ?? $0.radius, lastQualifies) }
    }

    /// saved：这一帧是否会被保存，没保存的帧不计入覆盖。inputs 只在这一帧要找桨时才被调用，调用方在里面同步取出数据。
    public func process(camera cam: GuideCamera, timestamp: Double, tracking: Bool, blurPx: Double?, saved: Bool,
                        inputs: () -> GuideInputs?) {
        process(camera: cam, timestamp: timestamp, tracking: tracking, blurPx: blurPx, saved: saved) { _ in inputs() }
    }

    /// 同上；inputsFor 按 GuideRequest 只取这一拍要的数据（2026-10-04 加：板模式定下后每一拍都要灰度图重新锚定，彩色小图只在低角度正前方要）。
    /// fullLuma（2026-11-20）：这一帧原图尺寸的亮度平面（行宽等于宽）；只在这一帧轮到 board_gate_v1 判定时被调用，调用方在里面同步复制出来。
    public func process(camera cam: GuideCamera, timestamp: Double, tracking: Bool, blurPx: Double?, saved: Bool,
                        inputsFor: (GuideRequest) -> GuideInputs?,
                        fullLuma: (() -> (luma: [UInt8], width: Int, height: Int)?)? = nil) {
        var publish: GuideStatus?
        var passEvents: [[String: Any]] = []
        var gateJob: GateJob?
        lock.lock()
        if firstTimestamp == nil { firstTimestamp = timestamp }
        lastTimestamp = timestamp
        if let loc = location, tracking {
            let view = GuideLogic.assess(camera: cam, location: loc, radius: nominalRadius ?? loc.radius,
                                         blurPx: Float(blurPx ?? .infinity), raised: tracker.raised)
            let refPos = cam.position - anchorShift, refLoc = baseLocation ?? loc
            // 板模式有 board_gate_v1 判定时（2026-11-20）：这一帧轮到判定就把它交给 gate 队列，判定回来后才决定计入与否（finishGate）；
            // 没轮到的帧不计入。颜色模式或没有判定时照旧。
            let v1Gating = boardMode && boardGateSolver != nil
            var gateShow = true
            if v1Gating {
                // 只把按视角能计入的帧交去判定（视角本身不合格的帧不管板位姿如何都不计入，判定它们只是浪费每秒约 10 次的算力）
                if saved, view.qualifies || view.countable, !gateBusy, timestamp - lastGateSubmit >= boardGateInterval, fullLuma != nil {
                    gateBusy = true
                    lastGateSubmit = timestamp
                    gateJob = GateJob(time: timestamp, camera: cam, refPos: refPos, view: view)
                } else if saved, view.qualifies {
                    gateNotEvaluated += 1
                }
                if let g = lastGate, timestamp - g.time <= boardGateDisplayMaxAge { gateShow = g.outcome.ok } else { gateShow = false }
            }
            if gateJob == nil {
                let counts = !v1Gating
                if view.qualifies, saved, counts { tracker.add(position: refPos, location: refLoc) }
                let passed = tracker.observe(position: refPos, location: refLoc, counted: view.countable && saved && counts)
                passEvents = thicknessEvents(passed: passed, view: view, timestamp: timestamp)
            }
            lastQualifies = view.qualifies && gateShow
            if timestamp - lastPublish >= 0.2 {
                lastPublish = timestamp
                var st = GuideStatus()
                st.located = true
                st.hint = GuideLogic.hint(grid: tracker.grid, view: view, thickness: tracker.thickness, torch: torchPose, torchCells: torchCells)
                st.brief = GuideLogic.brief(grid: tracker.grid, view: view, thickness: tracker.thickness)
                if boardMode {
                    // 板模式：位置暂定时是第 1 步（正上方）或第 2 步（低角度，正前方与一端），提示由 BoardGuide 写；
                    // 刚定下时先说一句可以自由绕圈，之后才是覆盖图的提示；四环都够了是第 4 步（补测厚度的格子）
                    st.step = provisional ? boardStep : (tracker.grid.fractionCovered >= 1 ? 4 : 3)
                    if provisional, let h = stepHint {
                        st.hint = h
                        st.brief = boardStep == 1 ? "位置暂定：正上方" : "位置暂定：低角度"
                    } else if !provisional, let s = settledAt, timestamp - s < settledHintHold {
                        st.hint = (settledGuide ?? boardGuide)?.locator.endTimedOut == true ? BoardGuide.endTimedOutHint : BoardGuide.settledHint
                        if torchPose { st.hint += "。" + GuideLogic.torchLapHint }
                    }
                    st.boardOutline = currentOutline(timestamp)?.map { [$0.x, $0.y, $0.z] }
                    st.locateMarks = currentMarks(timestamp)?.map { $0.map { [$0.x, $0.y, $0.z] } }
                }
                st.summary = tracker.grid.summaryText + "；" + tracker.thickness.summaryText + (locationNote.map { "。" + $0 } ?? "")
                if v1Gating {
                    st.boardPoseOK = gateShow
                    // 位置已定下、视角本身可以计入、但最近一次判定不合格：提示改说原因（位置暂定时仍显示第 1、2 步的提示）；
                    // 视角本身不合格（太远、太快、太低等）时这些帧不判定，提示照旧说视角的问题
                    let recent = lastGate.flatMap { timestamp - $0.time <= boardGateDisplayMaxAge ? $0.outcome : nil }
                    if !gateShow, !provisional, view.qualifies || view.countable {
                        st.hint = GuideLogic.boardGateHint(recent, el: view.el, boardBelowFrame: boardBelowFrame(cam))
                        st.brief = "不计入：板位姿不合格"
                    }
                }
                st.qualifies = view.qualifies && gateShow
                st.az = view.az; st.el = view.el
                st.counts = tracker.grid.counts
                st.minFrames = tracker.grid.minFrames
                st.thickPasses = tracker.thickness.passes
                st.thickFrames = tracker.thickness.frames
                st.thickMinPasses = tracker.thickness.minPasses
                st.raised = tracker.raised
                if let tc = torchCells { st.torchPairs = tc.pairs; st.torchMinPairs = tc.minPairs; st.torchRingSectors = tc.ringSectors }
                st.centre = [loc.centre.x, loc.centre.y, loc.centre.z]
                st.axis = [loc.axis.x, loc.axis.y, loc.axis.z]
                st.radius = nominalRadius ?? loc.radius
                publish = st
            }
        } else if timestamp - lastPublish >= (boardMode ? 0.25 : 0.5) {
            lastPublish = timestamp
            var st = GuideStatus()
            st.hint = tracking ? searchHint : "等待 ARKit 追踪正常"
            st.counts = tracker.grid.counts
            if location != nil {
                st.thickPasses = tracker.thickness.passes
                st.thickFrames = tracker.thickness.frames
                st.thickMinPasses = tracker.thickness.minPasses
            }
            if boardMode {
                // 追踪中断时位置可能已经有了，步骤照实写
                st.step = location == nil ? 1 : (provisional ? boardStep : (tracker.grid.fractionCovered >= 1 ? 4 : 3))
                st.boardOutline = currentOutline(timestamp)?.map { [$0.x, $0.y, $0.z] }
                st.locateMarks = currentMarks(timestamp)?.map { $0.map { [$0.x, $0.y, $0.z] } }
            }
            publish = st
        }
        // 板模式定下后，相机在低角度（仰角 22° 以下）时也每 0.25 秒一拍，否则 1 秒一拍（节奏与原来相同）。
        // 2026-10-03 改：定下后只有相机在正前方、相对桨心仰角低于 refineMaxEl（20°）的那一拍才取小图与深度，用来修正中间高度
        // （BoardGuide.step 定下后只做这一件事，判断与 step 里的相同：lowView，按 PropLocation.viewAngles）；其余的拍照样占掉，但不取。
        // 原来每一拍都取，取来的小图与桌面高度直方图没人用。占拍是为了让修正用到的帧与原来完全相同。
        var refineView = true
        if let sg = settledGuide {
            let lv = sg.lowView(camera: cam.position)
            refineView = lv?.view == .front && (lv?.el ?? 90) < sg.locator.refineMaxEl
        }
        // 2026-10-04：板模式参照定住以后（正上方通过），每 0.25 秒一拍都取灰度图解板位姿、重新锚定；有求解器时
        // 定下后的彩色小图仍只在低角度正前方取（与 10-03 相同），没有求解器时每拍都取，用小图找整块板重新锚定。
        let anchoring = boardMode && anchorActive
        let solver = boardAnchorSolver != nil
        // 2026-10-25：有求解器时位置一出现（暂定也算）就每 0.25 秒解一次板位姿（当时给覆盖图判定用；2026-11-20 起覆盖图改为逐帧
        // board_gate_v1，这一拍的解算只给重新锚定，节奏保持不变，重新锚定的结果与改前相同）
        let gating = boardMode && solver && location != nil
        let low = boardMode && location.map { $0.viewAngles(from: cam.position).el < 22 } ?? false
        let slot = tracking && !busy && timestamp - lastDetect >= (location == nil || provisional || low || anchoring || gating ? 0.25 : 1.0)
        let settledBoard = settledGuide != nil
        let wantRGB = !settledBoard || refineView || (anchoring && !solver)
        let wantLuma = (anchoring || gating) && solver
        let due = slot && (wantRGB || wantLuma)
        if slot { lastDetect = timestamp }
        if due { busy = true }
        if due, boardMode, location != nil, !provisional, wantRGB { inputsAfterSettled += 1 }
        lock.unlock()
        for e in passEvents { onThicknessPass?(e) }
        if let s = publish { onStatus?(s) }
        if let job = gateJob {
            // 原图亮度在这里同步复制（不把 ARFrame 留到别的队列上），判定在 gate 队列上做
            if let solver = boardGateSolver, let f = fullLuma?() {
                gateQueue.async { [weak self] in
                    let o = solver(f.luma, f.width, f.height, job.camera)
                    self?.finishGate(job, outcome: o)
                }
            } else {
                finishGate(job, outcome: nil)
            }
        }
        guard due else { return }
        guard let inp = inputsFor(GuideRequest(rgb: wantRGB, luma: wantLuma, lumaFactor: 4)) else {
            lock.lock(); busy = false; lock.unlock()
            return
        }
        work.async { [weak self] in self?.detect(inp, camera: cam, timestamp: timestamp) }
    }

    /// 停止向 process 喂帧后调用；等最后的异步定位、板位姿判定和 onLocated 完成，再保存最终覆盖与关闭日志。
    public func drain(completion: @escaping () -> Void) {
        let gq = gateQueue
        work.async { gq.async { completion() } }
    }

    /// 交给 gate 队列判定的一帧（2026-11-20）：提交时的时刻、相机、参照世界系里的相机位置与视角判断。
    private struct GateJob {
        var time: Double
        var camera: GuideCamera
        var refPos: SIMD3<Float>
        var view: ViewAssessment
    }

    /// 测厚度格子这一帧的事件（2026-10-08：一段要竖向抬过 minElSpan 才算数；够 3 个位置、仰角范围不够就离开的一段也写一条，counted 为 false）。
    /// 调用方持有 lock。
    private func thicknessEvents(passed: Int?, view: ViewAssessment, timestamp: Double) -> [[String: Any]] {
        let t = tracker.thickness
        func event(_ c: Int, counted: Bool, frames: Int, span: Float) -> [String: Any] {
            let b = ThicknessGrid.bands[ThicknessGrid.band(ofCell: c)]
            var e: [String: Any] = ["t": timestamp, "cell": c, "side": ThicknessGrid.side(ofCell: c),
                                    "elevation_deg": [Double(b.elMin), Double(b.elMax)], "passes": t.passes[c], "frames": t.frames[c],
                                    "cells_done": t.cellsDone, "az_deg": Double(view.az), "el_deg": Double(view.el),
                                    "counted": counted, "pass_frames": frames, "el_span_deg": Double(span),
                                    "min_el_span_deg": Double(t.minElSpan), "rejected_passes": t.rejected[c]]
            if !counted { e["reason"] = "el_span_below_min" }
            return e
        }
        var out: [[String: Any]] = []
        for r in t.lastRejected { out.append(event(r.cell, counted: false, frames: r.frames, span: r.elSpan)) }
        if let c = passed { out.append(event(c, counted: true, frames: t.currentFrames(c), span: t.currentElSpan(c))) }
        return out
    }

    /// 一帧的 board_gate_v1 判定回来（2026-11-20）：合格且按视角可计入才计入四环与测厚度的格子。outcome 为 nil 表示没能判定（取不到原图），不计入。
    /// 桨的位置用判定回来时的（判定期间位置变了，覆盖统计照常按新位置重算）。
    private func finishGate(_ job: GateJob, outcome: BoardGateOutcome?) {
        lock.lock()
        gateBusy = false
        var events: [[String: Any]] = []
        if let o = outcome {
            lastGate = (job.time, o)
            gateEvaluated += 1
            if o.ok { gateEvaluatedOK += 1 }
            if job.view.qualifies {
                if let r = o.reason { gateSkipped[r, default: 0] += 1 } else { gateCounted += 1 }
            }
        } else if job.view.qualifies {
            gateNotEvaluated += 1
        }
        if let loc = baseLocation ?? location {
            let ok = outcome?.ok == true
            if job.view.qualifies, ok { tracker.add(position: job.refPos, location: loc) }
            let passed = tracker.observe(position: job.refPos, location: loc, counted: job.view.countable && ok)
            events = thicknessEvents(passed: passed, view: job.view, timestamp: job.time)
        }
        lock.unlock()
        for e in events { onThicknessPass?(e) }
    }

    /// 已知的板按这一帧的相机投影，是否有角在画面下沿以外（提示“镜头略朝下”用）。板还没定下、或有角在相机后方时为 false。调用方持有 lock。
    private func boardBelowFrame(_ cam: GuideCamera) -> Bool {
        guard let corners = settledGuide?.knownCorners() else { return false }
        var below = false
        for c in corners {
            guard let p = cam.project(c) else { return false }
            if p.v > Float(cam.height) { below = true }
        }
        return below
    }

    /// 板模式的一次找桨。LiDAR 定的桌面高度只写进汇总，不再是找板的前提（2026-10-03）：找板用的投影平面先按画面中间的
    /// LiDAR 点或相机下方 0.45 m 估计，板找到后换成按板的尺寸反推的板面高度。位置定下后只在低角度修正中间高度。
    private func detectOnBoard(_ inp: GuideInputs, camera: GuideCamera, timestamp: Double) {
        // 桌面高度的直方图只写进汇总，定下后不再累计（2026-10-03）
        let wasSettled = boardGuide?.locator.settled ?? false
        if !wasSettled { table.add(depth: inp.depth, conf: inp.conf, width: inp.depthW, height: inp.depthH, camera: camera) }
        var newLocation: PropLocation?
        var hint: String?
        var tried = false, found = false
        var stepOutline: [SIMD3<Float>]?
        var stepMarks: [[SIMD3<Float>]]?
        var stepNo = 1
        if var g = boardGuide {
            tried = !g.locator.settled
            // 定下后 step 不用投影平面的初值，不再算
            let guess = wasSettled ? 0 : BoardGuide.planeGuess(depth: inp.depth, width: inp.depthW, height: inp.depthH, camera: camera)
            // 重新锚定：在缩小的灰度图上解板位姿（2026-10-04）
            var anchor: BoardAnchorSighting?
            if let l = inp.luma, inp.lumaW > 0, inp.lumaH > 0, let solve = boardAnchorSolver, g.locator.referenceFrozen || g.locator.location != nil {
                anchor = solve(l, inp.lumaW, inp.lumaH, camera, timestamp)
                // 重新锚定（addAnchor）有自己的门槛；覆盖图 2026-11-20 起不再按这次解算判定，改为逐帧 board_gate_v1（finishGate）
            }
            let s = g.step(rgb: inp.rgb, width: inp.gridW, height: inp.gridH, camera: camera, planeGuess: guess,
                           depth: inp.depth, depthWidth: inp.depthW, depthHeight: inp.depthH, time: timestamp, anchor: anchor)
            found = s.line != nil
            hint = s.hint
            stepOutline = s.outline
            stepMarks = s.marks
            stepNo = s.step
            if s.locationChanged { newLocation = g.locator.location }
            boardGuide = g
            if simd_length(g.locator.shift - lastReportedShift) >= 0.005 {
                lastReportedShift = g.locator.shift
                onReanchor?(timestamp, g.locator.shift)
            }
        }
        let g = boardGuide
        lock.lock()
        tableY = table.height
        if let g {
            boardSummary = g.summary()
            if let loc = g.locator.location, let t = tableY { raiseForSummary = loc.centre.y - t }
            tracker.raised = (g.locator.usedHeight ?? 0) >= 0.020
            provisional = g.locator.provisional
            locationNote = g.locator.note
            boardStep = min(stepNo, 2)
            if let o = stepOutline {
                outline = o; outlineTime = timestamp; outlineKnown = g.locator.boardKnown
            }
            if let m = stepMarks { marks = m; marksTime = timestamp }
            boardTimes["top_passed_at_s"] = g.locator.topPassedAt
            boardTimes["front_passed_at_s"] = g.locator.frontPassedAt
            boardTimes["end_passed_at_s"] = g.locator.endPassedAt
            settledGuide = g.locator.settled ? g : nil
            anchorActive = g.locator.referenceFrozen
            anchorShift = g.locator.shift
            baseLocation = g.locator.baseLocation
        }
        if tried { attempts += 1 }
        if found { successes += 1 }
        let first = location == nil && newLocation != nil
        if let loc = newLocation {
            location = loc
            tracker.relocate(baseLocation ?? loc)       // 覆盖统计按参照世界系；只是平移变了时 base 不变，不重算
            if provisional, provisionalAt == nil { provisionalAt = timestamp }
            if !provisional, settledAt == nil { settledAt = timestamp }
        }
        if location == nil, let h = hint { searchHint = h }
        if provisional, let h = hint { stepHint = h }
        busy = false
        lock.unlock()
        if first, let loc = newLocation { onLocated?(loc) }
    }

    private func detect(_ inp: GuideInputs, camera: GuideCamera, timestamp: Double) {
        if boardGuide != nil { detectOnBoard(inp, camera: camera, timestamp: timestamp); return }
        table.add(depth: inp.depth, conf: inp.conf, width: inp.depthW, height: inp.depthH, camera: camera)
        var newLocation: PropLocation?
        var hint: String?
        var tried = false, found = false
        if let y = table.height {
            tried = true
            switch detector.detect(rgb: inp.rgb, width: inp.gridW, height: inp.gridH, camera: camera, tableY: y,
                                   depth: inp.depth, depthWidth: inp.depthW, depthHeight: inp.depthH, fixedRaise: raiseFixed) {
            case .success(let d):
                found = true
                if raiseFixed == nil {
                    raiseFixed = raiseEstimator.add(d, camera: camera, tableY: y, lengthRange: detector.lengthRange)
                    hint = "已在 \(raiseEstimator.sampleCount) 个画面里找到桨，继续从上方对着它"
                    if raiseFixed != nil {
                        for detection in raiseEstimator.detections { locator.add(detection) }
                        newLocation = locator.location()
                    }
                } else {
                    locator.add(d)
                    newLocation = locator.location()
                    if newLocation == nil { hint = "已在 \(locator.kept.count) 个画面里找到桨，继续从上方对着它" }
                }
            case .failure(let why):
                switch why {
                case .lookingAway: hint = "正在找桨：请从上方对着桌面上的桨"
                case .tableTooSmall: hint = "正在找桨：画面里桌面太少"
                case .tableNotColoured: hint = "桌面颜色太淡，按颜色分不出桨。请换有颜色的桌面，或在桨下面垫一张彩色的纸"
                case .noNeutralObject, .noPropLikeShape: hint = "正在找桨：请从上方让整支桨进入画面，桨周围不要放别的东西"
                }
            }
        }
        lock.lock()
        tableY = table.height
        raiseForSummary = raiseFixed
        if let r = raiseFixed { tracker.raised = r > 0 }
        if tried { attempts += 1 }
        if found { successes += 1 }
        let first = location == nil && newLocation != nil
        if let loc = newLocation {
            location = loc
            tracker.relocate(loc)
        } else if location == nil, let h = hint {
            searchHint = h
        }
        busy = false
        lock.unlock()
        if first, let loc = newLocation { onLocated?(loc) }
    }

    /// coverage.json 里各原因的键名：skipped_few_markers、skipped_pnp_failed、skipped_rms、skipped_camera_below。
    public static func gateKey(_ r: BoardGateReason) -> String {
        switch r {
        case .fewMarkers: return "few_markers"
        case .pnpFailed: return "pnp_failed"
        case .rmsExceeded: return "rms"
        case .cameraBelowBoard: return "camera_below"
        }
    }

    /// 结束时写进会话文件夹的 coverage.json：桨的位置、各格帧数。
    public func summary() -> [String: Any] {
        lock.lock(); defer { lock.unlock() }
        var out: [String: Any] = ["version": 1, "located": location != nil, "detect_attempts": attempts,
                                  "detect_successes": successes, "positions_counted": tracker.positions.count,
                                  "min_frames_per_cell": tracker.grid.minFrames]
        if let y = tableY { out["table_y_m"] = Double(y) }
        if let r = raiseForSummary { out["prop_raise_m"] = Double(r) }
        if let r = nominalRadius { out["nominal_radius_m"] = Double(r) }
        if boardMode { out["mode"] = "board" }
        if var b = boardSummary {
            // 从第一帧算起第几秒给出暂定位置、第几秒定下、三个视角各在第几秒通过，事后诊断用
            if let t0 = firstTimestamp {
                if let t = provisionalAt { b["provisional_at_s"] = t - t0 }
                if let t = settledAt { b["settled_at_s"] = t - t0 }
                for (k, t) in boardTimes { b[k] = t - t0 }
            }
            b["inputs_after_settled"] = inputsAfterSettled
            // 覆盖图只认合格板位姿（2026-10-25；2026-11-20 起按 board_gate_v1 逐帧判定）。counted 与 skipped_* 只数按视角本可计入的判定帧，
            // 原因分四种分开记；not_evaluated 是按视角本可计入、但没轮到判定的保存帧；evaluated、evaluated_ok 是判定过的全部帧
            var cg: [String: Any] = ["enabled": boardGateSolver != nil, "rule": GuideLogic.boardGateName,
                                     "min_markers": GuideLogic.boardGateMinMarkers, "max_rms_px": GuideLogic.boardGateMaxRmsPx,
                                     "interval_s": boardGateInterval, "evaluated": gateEvaluated, "evaluated_ok": gateEvaluatedOK,
                                     "counted": gateCounted, "not_evaluated": gateNotEvaluated]
            for r in BoardGateReason.allCases { cg["skipped_" + Self.gateKey(r)] = gateSkipped[r] ?? 0 }
            b["coverage_gate"] = cg
            out["board"] = b
        }
        if let cur = location {
            // 板模式重新锚定（2026-10-04）：location 写参照世界系里的（正上方通过时的世界系，与原来定下后固定的位置同一个意思），
            // location_current 写结束时当前世界系里的；中间各时刻的平移在 board.anchor.history
            let loc = baseLocation ?? cur
            if boardMode, baseLocation != nil {
                out["location_current"] = ["centre_world_m": [Double(cur.centre.x), Double(cur.centre.y), Double(cur.centre.z)],
                                           "shift_m": [Double(anchorShift.x), Double(anchorShift.y), Double(anchorShift.z)]]
            }
            out["location"] = ["centre_world_m": [Double(loc.centre.x), Double(loc.centre.y), Double(loc.centre.z)],
                               "axis_world": [Double(loc.axis.x), Double(loc.axis.y), Double(loc.axis.z)],
                               "radius_est_m": Double(loc.radius), "detections": loc.detections]
        }
        out["bands"] = CoverageGrid.bands.enumerated().map { b, band -> [String: Any] in
            ["name": band.name, "elevation_deg": [Double(band.elMin), Double(min(band.elMax, 90))],
             "sector_deg": 360 / band.sectors, "covered_deg": tracker.grid.coveredDegrees(band: b),
             "counts": tracker.grid.counts[b]]
        }
        out["thickness"] = tracker.thickness.summary()
        return out
    }
}
