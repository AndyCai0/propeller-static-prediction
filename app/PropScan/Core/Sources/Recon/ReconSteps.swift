import Foundation

// 重解步骤 5（2026-09-25，第二阶段第一批）：建距离图、按面积与展向筛视角、粗外形、叶尖与桨坐标系、支撑物圆柱挪位。
// 与 Python 的对应（移植清单第 16 到 20 项）：
//   buildViews        ← incremental_reconstruct.build_views_gpu / build_view
//   filterByArea      ← tabletop.filter_views_by_area
//   filterBySpan      ← tabletop.filter_views_by_span
//   coarseHull        ← tabletop.coarse_hull
//   alignFromHull     ← tabletop.align_from_hull（含 tip_apex_points）
//   applySupportMask  ← tabletop.apply_support_mask
//   refineTips        ← tabletop.refine_tips
//   shiftPropFrame    ← tabletop.shift_prop_frame
//   recentreSupport   ← tabletop.recentre_support
// 所有长度 mm，像素坐标按彩色帧。

/// 一个选中视角的输入（来自逐帧掩码的缓存条目，incremental_reconstruct.entry_from_view）。
public struct ReconViewInput {
    public var key: Int                                    // 帧号
    public var rect: (x0: Int, y0: Int, w: Int, h: Int)   // 掩码范围外接矩形加 4 像素
    public var maskBits: [UInt8]                           // 切支撑物圆柱之前的掩码（np.packbits，rect 大小）
    public var unkBits: [UInt8]                            // "不知道"的区域
    public var K: [Double]                                 // fx, fy, cx, cy（左上角对齐时内参不变）
    public var Tcw: Mat4                                   // T_cam_from_world，平移 mm
    public var hadSupport: Bool                            // 缓存条目里的掩码是切圆柱之前的（had_sup）
    public var entryAreaPx: Int?                           // colour_views 给的掩码面积（没有支撑物区域时用）
    public var revision: Int                               // 缓存条目重算一次加 1：GPU 上的位图只在 key、rect、revision 都相同时复用
    public init(key: Int, rect: (x0: Int, y0: Int, w: Int, h: Int), maskBits: [UInt8], unkBits: [UInt8], K: [Double], Tcw: Mat4,
                hadSupport: Bool, entryAreaPx: Int?, revision: Int = 0) {
        self.key = key; self.rect = rect; self.maskBits = maskBits; self.unkBits = unkBits; self.K = K; self.Tcw = Tcw
        self.hadSupport = hadSupport; self.entryAreaPx = entryAreaPx; self.revision = revision
    }
    /// 左上角对齐（--crop anchored）时的逻辑数组尺寸
    public var anchoredSize: (w: Int, h: Int) { (rect.x0 + rect.w, rect.y0 + rect.h) }
}

/// 重解里的一个视角（对应 Python 视角字典里的 k、T、K、size、sdf、info、support_bits、support_restore）。
public final class ReconView {
    public let key: Int
    public let K: [Double]
    public let T: Mat4
    public let size: (w: Int, h: Int)
    public let gpu: ReconGPUView
    public internal(set) var areaPx: Int
    public internal(set) var spanCover: Double?
    var supportBits: SupportRegion?      // 还没置 NaN 的支撑物区域（apply_support_mask 用掉）
    var hasRestore: Bool                 // 还能按新圆柱位置重建（recentre_support 用掉）
    init(key: Int, K: [Double], T: Mat4, size: (w: Int, h: Int), gpu: ReconGPUView, areaPx: Int, supportBits: SupportRegion?, hasRestore: Bool) {
        self.key = key; self.K = K; self.T = T; self.size = size; self.gpu = gpu; self.areaPx = areaPx
        self.supportBits = supportBits; self.hasRestore = hasRestore
    }
}

public struct ReconTipResult {
    public var tipA: (Double, Double)
    public var tipB: (Double, Double)
    public var nA: Int, nB: Int
    public var heightMM: Double                  // 求叶尖用的高度（"peak" 时是抛物线顶点，连续值）
    public var fallbackA: String?, fallbackB: String?
    public var spreadMM: Double?
    public var chord: ChordResult?
    public var rule: ReconTipRule = .peak
    public var heightGridMM: Double = 0          // 选中的一格
    public var candidates: [(heightMM: Double, nA: Int, nB: Int)] = []   // 各格两端的可用视角
}

/// 叶尖定准选高度的规则（与 tabletop.refine_tips 的 rule 相同）。
public enum ReconTipRule: String {
    case peak          // 缺省，改法 V8（Andy 2026-09-26 定并入）：0.5 mm 一格找峰、抛物线求连续顶点
    case grid1mm       // 9-24 到 9-26 的原规则：1 mm 一格，取较少一端可用视角最多的一格，留作对照
}

public struct ReconAlign {
    public var Tpw: Mat4
    public var R: Double
    public var spanDir: (Double, Double)
    public var hubXY: (Double, Double)
    public var tipHeight: (Double, Double)
    public var hullHeightP95: Double
    public var apexA: (Double, Double), apexB: (Double, Double)
    public var apexN: (Int, Int)
    public var hTip: Double
}

public enum ReconSteps {
    // ------------------------------------------------------------------ 建距离图（清单第 16 项）
    /// 各视角上传位图并建距离图，支撑物圆柱按当前半径与位置切掉（当作不是物体）。与 build_view / build_views_gpu 相同。
    public static func buildViews(_ inputs: [ReconViewInput], gpu: ReconGPU, Ttw: Mat4, support: SupportCylinder?,
                                  existing: [Int: ReconGPUView] = [:]) throws -> [ReconView] {
        let Twt = Ttw.inverse()
        var items = [ReconBuildItem]()
        var regs = [SupportRegion?]()
        var gviews = [ReconGPUView]()
        for inp in inputs {
            let g: ReconGPUView
            if let old = existing[inp.key], old.revision == inp.revision,
               old.X0 == inp.rect.x0, old.Y0 == inp.rect.y0, old.W == inp.rect.w, old.H == inp.rect.h {
                g = old
            } else {
                g = try inp.maskBits.withUnsafeBytes { mb in
                    try inp.unkBits.withUnsafeBytes { ub in
                        try gpu.makeView(id: inp.key, rect: (inp.rect.x0, inp.rect.y0, inp.rect.w, inp.rect.h), maskBits: mb, unkBits: ub,
                                         revision: inp.revision)
                    }
                }
            }
            let size = inp.anchoredSize
            let reg = support.flatMap { SupportRegion.compute(Tcw: inp.Tcw, K: inp.K, size: size, Twt: Twt, support: $0) }
            items.append(ReconBuildItem(view: g, size: size, K: inp.K, T: inp.Tcw.m, cut: reg, nan: nil))
            regs.append(reg)
            gviews.append(g)
        }
        let areas = try gpu.build(items)
        var out = [ReconView]()
        for (n, inp) in inputs.enumerated() {
            let reg = regs[n]
            let area = (reg != nil || inp.hadSupport) ? areas[n] : (inp.entryAreaPx ?? 0)
            out.append(ReconView(key: inp.key, K: inp.K, T: inp.Tcw, size: inp.anchoredSize, gpu: gviews[n], areaPx: area,
                                 supportBits: reg, hasRestore: reg != nil))
        }
        return out
    }

    // ------------------------------------------------------------------ 筛视角（清单第 17 项）
    static func cameraInTable(_ T: Mat4, _ Ttw: Mat4) -> (Double, Double, Double) {
        // cw = -R^T t；ct = T_tw[:3,:3] cw + T_tw[:3,3]
        let t0 = T[0, 3], t1 = T[1, 3], t2 = T[2, 3]
        var cw = [0.0, 0.0, 0.0]
        for i in 0..<3 { cw[i] = (-T[0, i]) * t0 + (-T[1, i]) * t1 + (-T[2, i]) * t2 }
        return Ttw.apply(cw[0], cw[1], cw[2])
    }

    @inline(__always) static func norm3(_ a: (Double, Double, Double)) -> Double { (a.0 * a.0 + a.1 * a.1 + a.2 * a.2).squareRoot() }
    @inline(__always) static func norm2(_ x: Double, _ y: Double) -> Double { (x * x + y * y).squareRoot() }

    /// 去掉掩码面积明显不对的视角：物方面积（像素面积 ×（距离 / 焦距）²）除以 max(sin 仰角, 0.3)，与中位数比，
    /// 在 [low, high] 倍之外的去掉。视角不到 8 个时不筛。
    public static func filterByArea(_ views: [ReconView], Ttw: Mat4, low: Double = 0.5, high: Double = 1.8) -> [ReconView] {
        if views.count < 8 { return views }
        var val = [Double]()
        for v in views {
            let ct = cameraInTable(v.T, Ttw)
            let d = norm3(ct)
            let el = atan2(ct.2, PY.hypot(ct.0, ct.1))
            let q = d / v.K[0]
            val.append(Double(v.areaPx) * (q * q) / max(sin(el), 0.3))
        }
        let med = NP.median(val)
        return zip(views, val).filter { $0.1 >= low * med && $0.1 <= high * med }.map { $0.0 }
    }

    /// 展向线（桌面坐标系 y = 0、z = zMid、|x| 在 xRange × R 之间，两叶各 16 点）投到画面里，
    /// 落在掩码之内（带符号距离 > -tol 像素）的比例两叶取小，不到 minCover 的视角去掉。视角不到 8 个时不筛。
    /// 2026-10-03（与 tabletop.filter_views_by_span 相同）：另把展向线按桨绕弦向歪 −8° 到 8° 每 1° 斜着放，
    /// 各视角比例的平均比水平的线高 0.05 以上时按最好的角度判；否则按水平的线（结果与原来相同）。
    public static let spanTiltSearchDeg: [Double] = (-8...8).filter { $0 != 0 }.map { Double($0) }
    public static let spanTiltMinGain = 0.05

    static func spanCovers(_ views: [ReconView], Twt: Mat4, xs: [Double], zLine: [Double], tolMM: Double) -> [Double?] {
        let lineW = xs.indices.map { Twt.apply(xs[$0], 0.0, zLine[$0]) }
        var out = [Double?]()
        for v in views {
            let (w, h) = v.size
            var inbIdx = [Int]()
            var ui = [Int](), vi = [Int](), zz = [Double]()
            for (i, p) in lineW.enumerated() {
                let c = v.T.apply(p.0, p.1, p.2)
                let z = c.2
                let u = v.K[0] * c.0 / z + v.K[2]
                let vv = v.K[1] * c.1 / z + v.K[3]
                let iu = Int(u.rounded(.toNearestOrEven)), iv = Int(vv.rounded(.toNearestOrEven))
                if z > 10 && iu >= 0 && iu < w && iv >= 0 && iv < h {
                    inbIdx.append(i); ui.append(iu); vi.append(iv); zz.append(z)
                }
            }
            if inbIdx.count < 8 { out.append(nil); continue }
            let tolPx = tolMM * v.K[0] / NP.median(zz)
            let thr = Float(-tolPx)              // numpy 1.26 把 Python 浮点数按 float32 与 float32 数组比较
            var covs = [Double?]()
            for wantNeg in [true, false] {
                var cnt = 0, pos = 0
                for (j, i) in inbIdx.enumerated() where (xs[i] < 0) == wantNeg {
                    let s = v.gpu.value(x: ui[j], y: vi[j])
                    if !s.isFinite { continue }
                    cnt += 1
                    if s > thr { pos += 1 }
                }
                covs.append(cnt >= 4 ? Double(pos) / Double(cnt) : nil)
            }
            out.append(covs.compactMap { $0 }.min())
        }
        return out
    }

    public static func filterBySpan(_ views: [ReconView], Ttw: Mat4, R: Double, zMid: Double, minCover: Double = 0.6,
                                    xRange: (Double, Double) = (0.3, 0.85), tolMM: Double = 6.0, tiltSearch: Bool = true) -> [ReconView] {
        if views.count < 8 { return views }
        let Twt = Ttw.inverse()
        let xs = NP.linspace(-xRange.1 * R, -xRange.0 * R, 16) + NP.linspace(xRange.0 * R, xRange.1 * R, 16)
        var covers = spanCovers(views, Twt: Twt, xs: xs, zLine: xs.map { _ in zMid }, tolMM: tolMM)
        if tiltSearch {
            func mean(_ cs: [Double?]) -> Double {
                let v = cs.compactMap { $0 }
                return v.isEmpty ? -1.0 : v.reduce(0, +) / Double(v.count)
            }
            let base = mean(covers)
            var best = (mc: base, g: 0.0, cs: covers)
            for g in spanTiltSearchDeg {
                let t = tan(g * (Double.pi / 180.0))
                let cs = spanCovers(views, Twt: Twt, xs: xs, zLine: xs.map { zMid + $0 * t }, tolMM: tolMM)
                let mc = mean(cs)
                if mc > best.mc { best = (mc, g, cs) }
            }
            if best.g != 0, best.mc >= base + spanTiltMinGain { covers = best.cs }
        }
        var keep = [ReconView]()
        for (v, cov) in zip(views, covers) {
            v.spanCover = cov
            if cov == nil || cov! >= minCover { keep.append(v) }
        }
        return keep
    }

    // ------------------------------------------------------------------ 粗外形（清单第 18 项）
    /// 桌面坐标系里的粗外形点：沿 x 的长方形 × 高度 1..hMax 的网格，一个点在超过 outlierFrac 的视角里落在物体外就去掉。
    /// 点按 (iz, ix, iy) 的顺序（与 numpy 的 P[good] 相同）。
    public static func coarseHull(_ views: [ReconView], gpu: ReconGPU, Ttw: Mat4, halfLength: Double, halfWidth: Double,
                                  hMax: Double = 30.0, voxel: Double = 1.5, outlierFrac: Double = 0.08, tolPx: Double = 1.0) throws -> [(Double, Double, Double)] {
        let Twt = Ttw.inverse()
        let xs = NP.arange(-halfLength, halfLength + 1e-9, voxel)
        let ys = NP.arange(-halfWidth, halfWidth + 1e-9, voxel)
        let zs = NP.arange(1.0, hMax + 1e-9, voxel)
        let kth = max(1, PY.round(outlierFrac * Double(views.count)))
        let (raw, seen) = try gpu.carveGrid(views.map { $0.gpu }, k: kth, em: 3, Tpre: Twt.m, xs: xs, ys: ys, zs: zs)
        let minSeen = Int32(max(kth + 3, Int(0.4 * Double(views.count))))
        let tol = Float(tolPx)
        var pts = [(Double, Double, Double)]()
        let nx = xs.count, ny = ys.count
        for iz in 0..<zs.count {
            for ix in 0..<nx {
                for iy in 0..<ny {
                    let idx = (iz * nx + ix) * ny + iy
                    let part = raw[idx] + tol
                    if part >= 0 && seen[idx] >= minSeen { pts.append((xs[ix], ys[iy], zs[iz])) }
                }
            }
        }
        return pts
    }

    // ------------------------------------------------------------------ 叶尖与桨坐标系（清单第 19 项）
    static let tipApexBandMM = 2.0
    static let tipApexQuantile = 99.8

    /// 桨系：X = 桌面法向，Z = 展向 (d, 0)，Y = Z × X；原点在 hub（桌面高度）。返回 T_prop_from_table。
    static func propFromTable(dir d: (Double, Double), hub: (Double, Double)) -> Mat4 {
        let Zp = (d.0, d.1, 0.0)
        let Xp = (0.0, 0.0, 1.0)
        // numpy.cross(Zp, Xp)
        let Yp = (Zp.1 * Xp.2 - Zp.2 * Xp.1, Zp.2 * Xp.0 - Zp.0 * Xp.2, Zp.0 * Xp.1 - Zp.1 * Xp.0)
        let rows = [Xp, Yp, Zp]
        var T = Mat4.identity
        for r in 0..<3 {
            T[r, 0] = rows[r].0; T[r, 1] = rows[r].1; T[r, 2] = rows[r].2
            // -Rm @ (hub_x, hub_y, 0)
            T[r, 3] = (-rows[r].0) * hub.0 + (-rows[r].1) * hub.1 + (-rows[r].2) * 0.0
        }
        return T
    }

    /// 由粗外形定桨坐标系、粗半径与两端叶尖最外点（tabletop.align_from_hull）。
    public static func alignFromHull(_ pts: [(Double, Double, Double)], Ttw: Mat4, hubHalfWidthMM: Double = 12.0) -> ReconAlign {
        let n = pts.count
        // c0 = xy.mean(axis=0)（沿第 0 轴逐行累加）
        var sx = 0.0, sy = 0.0
        for p in pts { sx += p.0; sy += p.1 }
        let c0 = (sx / Double(n), sy / Double(n))
        // np.cov((xy - c0).T)
        let dx = pts.map { $0.0 - c0.0 }, dy = pts.map { $0.1 - c0.1 }
        let mx = NP.mean(dx), my = NP.mean(dy)
        var sxx = 0.0, sxy = 0.0, syy = 0.0
        for i in 0..<n {
            let a = dx[i] - mx, b = dy[i] - my
            sxx += a * a; sxy += a * b; syy += b * b
        }
        let f = 1.0 / Double(n - 1)
        let (a, b, c) = (sxx * f, sxy * f, syy * f)
        // 2×2 对称阵最大特征值的特征向量
        let half = (a - c) / 2
        let lam = (a + c) / 2 + (half * half + b * b).squareRoot()
        // (A - λI)v = 0 的两种写法 (λ-c, b) 与 (b, λ-a)，取模长大的一种（数值稳定）
        var d: (Double, Double)
        if abs(lam - c) >= abs(lam - a) {
            let l = norm2(lam - c, b); d = ((lam - c) / l, b / l)
        } else {
            let l = norm2(b, lam - a); d = (b / l, (lam - a) / l)
        }
        if l2zero(d) { d = (1, 0) }
        if d.0 < 0 { d = (-d.0, -d.1) }
        let rho = (0..<n).map { dx[$0] * d.0 + dy[$0] * d.1 }
        let lo = NP.percentile(rho, 0.2), hi = NP.percentile(rho, 99.8)
        let mid = 0.5 * (lo + hi)
        let R = 0.5 * (hi - lo)
        let perp = (-d.1, d.0)
        var offs = [Double]()
        for i in 0..<n where abs(rho[i] - mid) < hubHalfWidthMM { offs.append(dx[i] * perp.0 + dy[i] * perp.1) }
        let off = offs.isEmpty ? 0.0 : NP.median(offs)
        let hub = (c0.0 + mid * d.0 + off * perp.0, c0.1 + mid * d.1 + off * perp.1)
        let Tpt = propFromTable(dir: d, hub: hub)
        let tipA = (hub.0 + R * d.0, hub.1 + R * d.1)
        let tipB = (hub.0 - R * d.0, hub.1 - R * d.1)
        let zA = (0..<n).filter { rho[$0] > hi - 4.0 }.map { pts[$0].2 }
        let zB = (0..<n).filter { rho[$0] < lo + 4.0 }.map { pts[$0].2 }
        let hA = zA.isEmpty ? 3.0 : NP.median(zA)
        let hB = zB.isEmpty ? 3.0 : NP.median(zB)
        var apex = [(Double, Double)?]()
        var apexN = [Int]()
        for sign in [1.0, -1.0] {
            let side = (0..<n).filter { (rho[$0] - mid) * sign > 0 }
            if side.isEmpty { apex.append(nil); apexN.append(0); continue }
            let s = side.map { rho[$0] * sign }
            let thr = NP.percentile(s, tipApexQuantile) - tipApexBandMM
            // xy[side][top].mean(axis=0)：原始桌面坐标（不减 c0），逐行累加后除以点数
            var ax = 0.0, ay = 0.0, cnt = 0
            for (j, i) in side.enumerated() where s[j] >= thr { ax += pts[i].0; ay += pts[i].1; cnt += 1 }
            apex.append((ax / Double(cnt), ay / Double(cnt)))
            apexN.append(cnt)
        }
        let apexA = apex[0] ?? tipA
        let apexB = apex[1] ?? tipB
        let hullZ = pts.map { $0.2 }
        return ReconAlign(Tpw: Tpt * Ttw, R: R, spanDir: d, hubXY: hub, tipHeight: (hA, hB),
                          hullHeightP95: NP.percentile(hullZ, 95), apexA: apexA, apexB: apexB, apexN: (apexN[0], apexN[1]),
                          hTip: 0.5 * (hA + hB))
    }

    @inline(__always) static func l2zero(_ d: (Double, Double)) -> Bool { !(d.0.isFinite && d.1.isFinite) || (d.0 == 0 && d.1 == 0) }

    // ------------------------------------------------------------------ 支撑物区域置 NaN、圆柱挪位（清单第 20 项）
    /// 各视角里支撑物占的区域改记为"不知道"（apply_support_mask）。返回改了的视角数。
    @discardableResult
    public static func applySupportMask(_ views: [ReconView], gpu: ReconGPU) throws -> Int {
        var items = [(ReconGPUView, SupportRegion)]()
        for v in views {
            guard let r = v.supportBits else { continue }
            v.supportBits = nil
            items.append((v.gpu, r))
        }
        try gpu.nanRegions(items)
        return items.count
    }

    /// 支撑物圆柱挪到两叶尖中点下面，按新位置重建各视角的距离图（切圆柱之前的掩码，范围外与新圆柱所在区域记为"不知道"）。
    /// hubXY：两叶尖中点在桌面坐标系里的 xy。新位置投不到画面上的视角保持原样。返回改了的视角数。
    @discardableResult
    public static func recentreSupport(_ views: [ReconView], gpu: ReconGPU, Ttw: Mat4, hubXY: (Double, Double),
                                       support: SupportCylinder) throws -> Int {
        var Tshift = Mat4.identity
        Tshift[0, 3] = hubXY.0
        Tshift[1, 3] = hubXY.1
        let TwtNew = Ttw.inverse() * Tshift
        var items = [ReconBuildItem]()
        for v in views {
            guard v.hasRestore else { continue }
            v.hasRestore = false
            guard let reg = SupportRegion.compute(Tcw: v.T, K: v.K, size: v.size, Twt: TwtNew, support: support) else { continue }
            items.append(ReconBuildItem(view: v.gpu, size: v.size, K: v.K, T: v.T.m, cut: nil, nan: reg))
        }
        try gpu.build(items)
        return items.count
    }

    // ------------------------------------------------------------------ 叶尖定准（清单第 19 项）
    /// 沿两端叶尖最外点的连线，从每点外 8 mm 向内找边界，逐帧定边界线求公共点；两端共用一个高度。
    /// 高度（rule = .peak，缺省，改法 V8，Andy 2026-09-26 定并入）：在 h ± 2 mm 内每 0.5 mm 试一次，数每格"较少一端的可用视角"，
    /// 取最多的一格（相同时取离 h 近的，再相同取较低的）；不在两头时与左右两格拟合抛物线，
    /// 顶点 = 格 + 0.5·(左 − 右)/(左 − 2·中 + 右)·间隔（分母为 0 时不挪，限在 ±1 格），在这个连续高度上再求一次两端叶尖。
    /// rule = .grid1mm 是原规则：每 1 mm 试一次，取较少一端可用视角最多的一格（再按两端之和、离 h 近），直接用这一格的结果。
    /// 每端至少 minViews 个可用视角、不少于另一端的 1/maxRatio，否则退回输入点。
    /// 数值写法与 tabletop.refine_tips 逐项相同（运算顺序一致），回放核对要求高度与叶尖逐位相同。
    public static func refineTips(_ views: [ReconView], gpu: ReconGPU, Ttw: Mat4, tipA: (Double, Double), tipB: (Double, Double),
                                  heightMM: Double, minViews: Int = 20, maxRatio: Double = 2.0, searchMM: Double = 2.0,
                                  stepMM: Double? = nil, rule: ReconTipRule = .peak) throws -> ReconTipResult {
        let Twt = Ttw.inverse()
        let step = stepMM ?? (rule == .peak ? 0.5 : 1.0)
        let steps = step > 0 ? PY.round(searchMM / step) : 0
        func chords(_ h: Double) throws -> ChordResult? {
            try SectionSolver.chordEndsByMedian(views, gpu: gpu, Tbp: Twt, z: h, P: tipB, Q: tipA, reachMM: 8.0, minSlope: 0.5,
                                                minViews: 1, fromOutside: true, partial: true)
        }
        var cands = [(Double, ChordResult?)]()
        for k in -steps...steps {
            let h = heightMM + Double(k) * step
            cands.append((h, try chords(h)))
        }
        let hGrid: Double, hBest: Double, res: ChordResult?
        switch rule {
        case .grid1mm:
            func key(_ c: (Double, ChordResult?)) -> (Int, Int, Double) {
                let nP = c.1?.nP ?? 0, nQ = c.1?.nQ ?? 0
                return (min(nP, nQ), nP + nQ, -abs(c.0 - heightMM))
            }
            var best = cands[0]
            for c in cands.dropFirst() where key(c) > key(best) { best = c }        // Python max：相同时取先出现的
            hGrid = best.0; hBest = best.0; res = best.1
        case .peak:
            let ns = cands.map { min($0.1?.nP ?? 0, $0.1?.nQ ?? 0) }
            func key(_ j: Int) -> (Int, Double) { (ns[j], -abs(cands[j].0 - heightMM)) }
            var i = 0
            for j in 1..<cands.count where key(j) > key(i) { i = j }               // Python max：相同时取先出现的（较低的）
            hGrid = cands[i].0
            var h = hGrid
            if i > 0 && i < cands.count - 1 {
                let y0 = ns[i - 1], y1 = ns[i], y2 = ns[i + 1]
                let den = y0 - 2 * y1 + y2
                let off = den < 0 ? 0.5 * Double(y0 - y2) / Double(den) : 0.0
                h = hGrid + min(max(off, -1.0), 1.0) * step
            }
            hBest = h
            res = try chords(hBest)
        }
        let n = (A: res?.nQ ?? 0, B: res?.nP ?? 0)
        let got: (A: (Double, Double)?, B: (Double, Double)?) = (res?.Qxy, res?.Pxy)
        func reason(_ end: String) -> String? {
            let mine = end == "A" ? n.A : n.B, other = end == "A" ? n.B : n.A
            let g = end == "A" ? got.A : got.B
            if g == nil { return "没有求出（可用视角 \(mine) 个）" }
            if mine < minViews { return "可用视角只有 \(mine) 个，少于 \(minViews) 个" }
            if Double(mine) * maxRatio < Double(other) { return "可用视角 \(mine) 个，不到另一端 \(other) 个的 1/" + String(format: "%g", maxRatio) }
            return nil
        }
        let fa = reason("A"), fb = reason("B")
        let tA = fa != nil ? tipA : got.A!
        let tB = fb != nil ? tipB : got.B!
        return ReconTipResult(tipA: tA, tipB: tB, nA: n.A, nB: n.B, heightMM: hBest, fallbackA: fa, fallbackB: fb,
                              spreadMM: res?.spreadMM, chord: res, rule: rule, heightGridMM: hGrid,
                              candidates: cands.map { (heightMM: $0.0, nA: $0.1?.nQ ?? 0, nB: $0.1?.nP ?? 0) })
    }

    /// 叶尖定准之后，桨系原点移到两叶尖中点、展向改成两叶尖连线。返回 (T_prop_from_world, R)。
    public static func shiftPropFrame(Ttw: Mat4, tipA: (Double, Double), tipB: (Double, Double)) -> (Mat4, Double) {
        var d = (tipA.0 - tipB.0, tipA.1 - tipB.1)
        let R = 0.5 * norm2(d.0, d.1)
        let l = norm2(d.0, d.1)
        d = (d.0 / l, d.1 / l)
        let hub = (0.5 * (tipA.0 + tipB.0), 0.5 * (tipA.1 + tipB.1))
        return (propFromTable(dir: d, hub: hub) * Ttw, R)
    }
}
