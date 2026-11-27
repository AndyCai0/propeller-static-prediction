import Foundation

// 重解步骤 6：各站位截面（2026-09-25，第二阶段第一批；移植清单第 21 到 23 项）。
// 与 Python 的对应：
//   carveSlice         ← silhouette.carve_slice（GPU 路径：第 k 小加 tol，看到的视角不够的点记 -1）
//   findContours       ← skimage.measure.find_contours(field, 0.0)（0.24 的行进方格与拼接，点的顺序也相同）
//   pickContour        ← silhouette._pick_contour（只实现 largest，桌面模式用的就是它）
//   chordEndsByMedian  ← silhouette.chord_ends_by_median（逐帧边界线与稳健交点）
//   robustLinePoint    ← silhouette._robust_line_point
//   extractSections    ← silhouette.extract_sections（桌面模式那一组参数：init="upper"、pick="largest"、carve_retry、多遍迭代与阻尼）

/// 表格里一个字段的值（Python 字典里的 float / int / bool / None）。
public enum RVal: Equatable {
    case d(Double), i(Int), b(Bool), s(String), null
    public var double: Double? {
        switch self { case .d(let x): return x; case .i(let x): return Double(x); default: return nil }
    }
    public var int: Int? { if case .i(let x) = self { return x }; return nil }
    public var bool: Bool? { if case .b(let x) = self { return x }; return nil }
    public var isNull: Bool { if case .null = self { return true }; return false }
}

public typealias SectionRow = [String: RVal]

/// 一站一叶最后采用的弦线两端点（2026-10-11 加，三维预览用；只记录，不参与任何计算）。
/// 坐标在桨坐标系（mm）：X 推力轴（桌面法向朝上）、Y 横向（= Z × X）、Z 展向（A 叶为 +Z），原点在两叶尖中点。
/// fromEdges：端点来自逐帧边界线的稳健交点（chordEndsByMedian，sections.csv 的弦长与桨叶角就是它）；
/// false 表示边界线求不出，弦长与桨叶角取外包区域两端（init = "upper"），端点也取那两点。
public struct SectionEnd {
    public var rR: Double
    public var blade: String          // "A" 或 "B"
    public var rMM: Double            // 截面所在半径（mm，叶尖处内缩 tipInsetMM）
    public var zMM: Double            // 截面平面的 Z（A 叶 +rMM，B 叶 −rMM）
    public var P: (Double, Double)    // (X, Y)
    public var Q: (Double, Double)
    public var fromEdges: Bool
    public var open: Bool             // 外包区域碰到取样范围边（与 open_*_sil 相同）
    public var converged: Bool?       // 与 chord_converged_*_sil 相同
    /// 这一站这一叶最后一次雕刻的外包轮廓（截面坐标 (X, ±Y)，B 叶横向取反，与 Python silhouette.extract_sections(keep_contours=True)
    /// 的 contour_{A,B} 同一口径）。外包区域只能比实物大，画不出凹面；采集时朝下的一面看不全，那一侧偏厚。
    public var contourUV: [(Double, Double)]
}

/// extractSections 顺带记下的各站端点（调用方给了才记）。
public final class SectionEndsLog {
    public var items = [SectionEnd]()
    public init() {}
}

extension Optional where Wrapped == Double {
    var rv: RVal { self.map { .d($0) } ?? .null }
}

/// chord_ends_by_median 的结果（Python 字典的同名字段）。
public struct ChordResult {
    public var nP = 0, nQ = 0
    public var c0: Double = 0
    public var cMM: Double?
    public var betaDeg: Double?
    public var spreadMM: Double?
    public var Pxy: (Double, Double)?
    public var Qxy: (Double, Double)?
    public var twoDP: Bool?, twoDQ: Bool?
    public var spreadP: Double?, spreadQ: Double?
}

/// 每一次截面雕刻 / 边界线求点的记录（供回放核对与计时，不影响计算）。
public final class SectionTrace {
    public var carves = [(z: Double, outliers: Int, field: [Float], nx: Int, ny: Int)]()
    public var contours = [[(Double, Double)]?]()
    public var chords = [(stage: String, P: (Double, Double), Q: (Double, Double), z: Double, out: ChordResult?)]()
    public var keepFields = false
    public var carveSeconds = 0.0, chordSeconds = 0.0, contourSeconds = 0.0
    public var nCarve = 0, nChord = 0
    public init(keepFields: Bool = false) { self.keepFields = keepFields }
}

public enum SectionSolver {
    public static let stations: [Double] = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80,
                                            0.85, 0.90, 0.95, 1.00]

    @inline(__always) static func norm2(_ x: Double, _ y: Double) -> Double { (x * x + y * y).squareRoot() }

    // ------------------------------------------------------------------ 截面雕刻（清单第 21 项）
    /// field[ix*ny + iy] = 第 k 小的带符号距离（像素）+ tol，> 0 表示保留；看到的视角不超过 max(k, minSeenFrac·视角数) 的点记 -1。
    public static func carveSlice(_ views: [ReconView], gpu: ReconGPU, Tbp: Mat4, z: Double, xRng: (Double, Double), yRng: (Double, Double),
                                  step: Double = 0.1, outliers: Int = 1, tolPx: Double = 0.5, edgeMarginPx: Int = 3,
                                  minSeenFrac: Double = 0.0) throws -> (field: [Float], xs: [Double], ys: [Double], nSeen: [Int32]) {
        let xs = NP.arange(xRng.0, xRng.1 + 1e-9, step)
        let ys = NP.arange(yRng.0, yRng.1 + 1e-9, step)
        let kth = min(outliers, max(views.count - 1, 0))
        let (raw, seen) = try gpu.carveGrid(views.map { $0.gpu }, k: kth, em: edgeMarginPx, Tpre: Tbp.m, xs: xs, ys: ys, zs: [z])
        let lim = Int32(max(kth, Int(minSeenFrac * Double(views.count))))
        let tol = Float(tolPx)
        var field = [Float](repeating: -1, count: raw.count)
        for i in 0..<raw.count {
            var p = raw[i] + tol
            if seen[i] <= lim { p = -1 }
            if !p.isFinite { p = -1 }
            field[i] = p
        }
        return (field, xs, ys, seen)
    }

    // ------------------------------------------------------------------ 外包轮廓（清单第 22 项）
    struct Pt: Hashable {
        let r: Double, c: Double
    }

    final class Contour {
        var front = [Pt]()      // 反序存放的前半段
        var back = [Pt]()
        init(_ a: Pt, _ b: Pt) { back = [a, b] }
        var first: Pt { front.last ?? back.first! }
        var last: Pt { back.last ?? front.first! }
        func append(_ p: Pt) { back.append(p) }
        func prepend(_ p: Pt) { front.append(p) }
        var points: [Pt] { Array(front.reversed()) + back }
    }

    /// skimage.measure.find_contours(field, 0.0)：field 是 nr × nc（行优先），返回各条等值线的 (行, 列) 坐标。
    public static func findContours(_ f: [Float], nr: Int, nc: Int, level: Double = 0.0) -> [[(Double, Double)]] {
        @inline(__always) func frac(_ from: Double, _ to: Double) -> Double {
            if to == from { return 0 }
            return (level - from) / (to - from)
        }
        var segments = [(Pt, Pt)]()
        if nr < 2 || nc < 2 { return [] }
        for r0 in 0..<(nr - 1) {
            for c0 in 0..<(nc - 1) {
                let r1 = r0 + 1, c1 = c0 + 1
                let ul = Double(f[r0 * nc + c0]), ur = Double(f[r0 * nc + c1])
                let ll = Double(f[r1 * nc + c0]), lr = Double(f[r1 * nc + c1])
                if ul.isNaN || ur.isNaN || ll.isNaN || lr.isNaN { continue }
                var sq = 0
                if ul > level { sq += 1 }
                if ur > level { sq += 2 }
                if ll > level { sq += 4 }
                if lr > level { sq += 8 }
                if sq == 0 || sq == 15 { continue }
                let R0 = Double(r0), C0 = Double(c0), R1 = Double(r1), C1 = Double(c1)
                let top = Pt(r: R0, c: C0 + frac(ul, ur))
                let bottom = Pt(r: R1, c: C0 + frac(ll, lr))
                let left = Pt(r: R0 + frac(ul, ll), c: C0)
                let right = Pt(r: R0 + frac(ur, lr), c: C1)
                switch sq {
                case 1: segments.append((top, left))
                case 2: segments.append((right, top))
                case 3: segments.append((right, left))
                case 4: segments.append((left, bottom))
                case 5: segments.append((top, bottom))
                case 6: segments.append((right, top)); segments.append((left, bottom))      // fully_connected='low'
                case 7: segments.append((right, bottom))
                case 8: segments.append((bottom, right))
                case 9: segments.append((top, left)); segments.append((bottom, right))
                case 10: segments.append((bottom, top))
                case 11: segments.append((bottom, left))
                case 12: segments.append((left, right))
                case 13: segments.append((top, right))
                case 14: segments.append((left, top))
                default: break
                }
            }
        }
        // _assemble_contours
        var current = 0
        var contours = [Int: Contour]()
        var starts = [Pt: (Contour, Int)]()
        var ends = [Pt: (Contour, Int)]()
        for (from, to) in segments {
            if from == to { continue }
            let tailE = starts.removeValue(forKey: to)
            let headE = ends.removeValue(forKey: from)
            if let (tail, tailNum) = tailE, let (head, headNum) = headE {
                if tail === head {
                    head.append(to)
                } else if tailNum > headNum {
                    for p in tail.points { head.append(p) }
                    contours.removeValue(forKey: tailNum)
                    starts[head.first] = (head, headNum)
                    ends[head.last] = (head, headNum)
                } else {
                    for p in head.points.reversed() { tail.prepend(p) }
                    starts.removeValue(forKey: head.first)
                    contours.removeValue(forKey: headNum)
                    starts[tail.first] = (tail, tailNum)
                    ends[tail.last] = (tail, tailNum)
                }
            } else if tailE == nil && headE == nil {
                let nc = Contour(from, to)
                contours[current] = nc
                starts[from] = (nc, current)
                ends[to] = (nc, current)
                current += 1
            } else if headE == nil, let (tail, tailNum) = tailE {
                tail.prepend(from)
                starts[from] = (tail, tailNum)
            } else if let (head, headNum) = headE {
                head.append(to)
                ends[to] = (head, headNum)
            }
        }
        return contours.keys.sorted().map { k in contours[k]!.points.map { ($0.r, $0.c) } }
    }

    /// cv2.contourArea（float32 点，未定向）
    static func contourArea(_ pts: [(Float, Float)]) -> Double {
        if pts.isEmpty { return 0 }
        var a00 = 0.0
        var prev = pts[pts.count - 1]
        for p in pts {
            a00 += Double(prev.0) * Double(p.1) - Double(prev.1) * Double(p.0)
            prev = p
        }
        return abs(a00 * 0.5)
    }

    /// _pick_contour(field, xs, ys, seed, largest=True)：零等值线里点数不少于 8、面积最大的一条，换成 (x, y) mm。
    public static func pickContourLargest(_ field: [Float], xs: [Double], ys: [Double]) -> [(Double, Double)]? {
        let cs = findContours(field, nr: xs.count, nc: ys.count)
        if cs.isEmpty { return nil }
        let stepX = xs[1] - xs[0], stepY = ys[1] - ys[0]
        var best: [(Double, Double)]? = nil
        var bestKey = Double.infinity
        for c in cs {
            if c.count < 8 { continue }
            let pts = c.map { (xs[0] + $0.0 * stepX, ys[0] + $0.1 * stepY) }
            let area = contourArea(pts.map { (Float($0.0), Float($0.1)) })
            let key = -area
            if key < bestKey { best = pts; bestKey = key }
        }
        return best
    }

    // ------------------------------------------------------------------ 逐帧边界线与稳健交点（清单第 23 项）
    static func eig2(_ a: Double, _ b: Double, _ c: Double) -> (w0: Double, w1: Double, v1: (Double, Double)) {
        let m = (a + c) / 2
        let half = (a - c) / 2
        let r = (half * half + b * b).squareRoot()
        let w0 = m - r, w1 = m + r
        var v: (Double, Double)
        if abs(w1 - c) >= abs(w1 - a) {
            let l = norm2(w1 - c, b); v = ((w1 - c) / l, b / l)
        } else {
            let l = norm2(b, w1 - a); v = (b / l, (w1 - a) / l)
        }
        if !(v.0.isFinite && v.1.isFinite) || (v.0 == 0 && v.1 == 0) { v = (a >= c ? (1, 0) : (0, 1)) }
        return (w0, w1, v)
    }

    /// 2×2 线性方程组（列主元消元，与 LAPACK dgesv 同一做法）
    static func solve2(_ A: (Double, Double, Double, Double), _ b: (Double, Double)) -> (Double, Double) {
        var (a00, a01, a10, a11) = A
        var (b0, b1) = b
        if abs(a10) > abs(a00) { swap(&a00, &a10); swap(&a01, &a11); swap(&b0, &b1) }
        let l = a10 * (1.0 / a00)
        let u11 = a11 - l * a01
        let y1 = b1 - l * b0
        let x1 = y1 / u11
        let x0 = (b0 - a01 * x1) / a00
        return (x0, x1)
    }

    /// 离一组直线（过 pts[i]、单位法向 nrm[i]）都近的点：Huber 权重的迭代最小二乘。返回 (点, 是否二维可定)。
    public static func robustLinePoint(pts: [(Double, Double)], nrm: [(Double, Double)], x0: (Double, Double), huberMM: Double = 0.1,
                                       iters: Int = 12, huberMad: Double? = nil, huberFloorMM: Double = 0.3) -> ((Double, Double), Bool) {
        var s00 = 0.0, s01 = 0.0, s11 = 0.0
        for n in nrm { s00 += n.0 * n.0; s01 += n.0 * n.1; s11 += n.1 * n.1 }
        let (w0, w1, v1) = eig2(s00, s01, s11)
        let twoD = w0 >= 0.03 * w1
        var x = x0
        let q = zip(nrm, pts).map { $0.0 * $1.0 + $0.1 * $1.1 }
        for _ in 0..<iters {
            let r = zip(nrm, pts).map { $0.0 * (x.0 - $1.0) + $0.1 * (x.1 - $1.1) }
            let c = huberMad == nil ? huberMM : max(huberFloorMM, huberMad! * NP.median(r.map { abs($0) }))
            var a00 = 0.0, a01 = 0.0, a11 = 0.0, b0 = 0.0, b1 = 0.0
            for i in 0..<nrm.count {
                let ar = abs(r[i])
                let w = ar <= c ? 1.0 : c / max(ar, 1e-9)
                let nw = (nrm[i].0 * w, nrm[i].1 * w)
                a00 += nw.0 * nrm[i].0; a01 += nw.0 * nrm[i].1; a11 += nw.1 * nrm[i].1
                b0 += nw.0 * q[i]; b1 += nw.1 * q[i]
            }
            var xn: (Double, Double)
            if twoD {
                xn = solve2((a00 + 1e-9, a01, a01, a11 + 1e-9), (b0, b1))
            } else {
                let d = v1
                let Ax = (a00 * x.0 + a01 * x.1, a01 * x.0 + a11 * x.1)
                let num = d.0 * (b0 - Ax.0) + d.1 * (b1 - Ax.1)
                let Ad = (a00 * d.0 + a01 * d.1, a01 * d.0 + a11 * d.1)
                let den = max(d.0 * Ad.0 + d.1 * Ad.1, 1e-12)
                let t = num / den
                xn = (x.0 + t * d.0, x.1 + t * d.1)
            }
            if norm2(xn.0 - x.0, xn.1 - x.1) < 1e-5 { x = xn; break }
            x = xn
        }
        return (x, twoD)
    }

    /// 逐帧找外形边缘在前后缘处的边界线，再求离各帧边界线都近的点。P、Q：外包区域给的两个端点（桨系 X、Y）。
    /// fromOutside=false：从两端点中点向外找第一次离开物体的位置；true：从端点外侧 reach 处向内找第一次进入物体的位置。
    public static func chordEndsByMedian(_ views: [ReconView], gpu: ReconGPU, Tbp: Mat4, z: Double, P: (Double, Double), Q: (Double, Double),
                                         reachMM: Double = 3.0, ds: Double = 0.05, hMM: Double = 0.15, minSlope: Double = 0.6,
                                         minViews: Int = 5, fromOutside: Bool = false, huberMM: Double = 0.1, huberMad: Double? = nil,
                                         partial: Bool = false, trace: SectionTrace? = nil, stage: String = "") throws -> ChordResult? {
        let t0 = DispatchTime.now().uptimeNanoseconds
        defer {
            trace?.chordSeconds += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            trace?.nChord += 1
        }
        let qp = (Q.0 - P.0, Q.1 - P.1)
        let c0 = norm2(qp.0, qp.1)
        if c0 < 1.0 { trace?.chords.append((stage, P, Q, z, nil)); return nil }
        let e = (qp.0 / c0, qp.1 / c0)
        let nperp = (-e.1, e.0)
        let M = (0.5 * (P.0 + Q.0), 0.5 * (P.1 + Q.1))
        let half = 0.5 * c0 + reachMM
        let svals = NP.arange(-half, half + 1e-9, ds)
        let ns = svals.count
        var pts = [Double]()
        pts.reserveCapacity(9 * ns)
        for t in [-hMM, 0.0, hMM] {
            let tn = (t * nperp.0, t * nperp.1)
            for s in svals {
                let x = (M.0 + s * e.0) + tn.0
                let y = (M.1 + s * e.1) + tn.1
                let p = Tbp.apply(x, y, z)
                pts.append(p.0); pts.append(p.1); pts.append(p.2)
            }
        }
        let (val, mm) = try gpu.sample(views.map { $0.gpu }, points: pts)
        let N = 3 * ns
        let mid = ns / 2
        let win = max(2, PY.round(0.3 / ds))
        let nSearch = PY.round(2 * reachMM / ds)
        var lines: [String: ([(Double, Double)], [(Double, Double)])] = ["P": ([], []), "Q": ([], [])]
        for vi in 0..<views.count {
            let base = vi * N
            @inline(__always) func g(_ row: Int, _ j: Int) -> Float { val[base + row * ns + j] * mm[base + row * ns + j] }
            if !fromOutside {
                let gm = g(1, mid)
                if !gm.isFinite || gm <= 0 { continue }
            }
            for (name, step) in [("Q", 1), ("P", -1)] {
                var hit: Int? = nil
                if fromOutside {
                    var i = name == "Q" ? ns - 2 : 1
                    for _ in 0..<max(0, nSearch) {
                        if !(0 < i && i < ns - 1) { break }
                        let a = g(1, i), b = g(1, i + step)
                        if !(a.isFinite && b.isFinite) { break }
                        if b > 0 { break }
                        if a > 0 && 0 >= b { hit = i; break }
                        i -= step
                    }
                } else {
                    var i = mid
                    while 0 < i && i < ns - 1 {
                        let a = g(1, i), b = g(1, i + step)
                        if !(a.isFinite && b.isFinite) { break }
                        if a > 0 && 0 >= b { hit = i; break }
                        i += step
                    }
                }
                guard let h = hit else { continue }
                let a = g(1, h), b = g(1, h + step)
                let fr = Double(a / (a - b))
                let sCross = svals[h] + (Double(step) * ds) * fr
                let lo = max(h - win, 0), hi = min(h + win, ns - 1)
                let j = min(max(PY.round((sCross - svals[0]) / ds), 0), ns - 1)
                let glo = g(1, lo), ghi = g(1, hi), g0 = g(0, j), g2 = g(2, j)
                if !(glo.isFinite && ghi.isFinite && g0.isFinite && g2.isFinite) { continue }
                let gs = Double(ghi - glo) / (svals[hi] - svals[lo])
                let gt = Double(g2 - g0) / (2 * hMM)
                if abs(gs) < minSlope { continue }
                let hy = PY.hypot(gs, gt)
                lines[name]!.0.append((sCross, 0.0))
                lines[name]!.1.append((gs / hy, gt / hy))
            }
        }
        var out = ChordResult()
        out.nP = lines["P"]!.0.count
        out.nQ = lines["Q"]!.0.count
        out.c0 = c0
        let enoughP = out.nP >= minViews, enoughQ = out.nQ >= minViews
        if !(enoughP && enoughQ) && !(partial && (enoughP || enoughQ)) {
            trace?.chords.append((stage, P, Q, z, out))
            return out
        }
        var ends = [String: (Double, Double)]()
        var spread = [String: Double]()
        for name in ["P", "Q"] {
            if !(name == "P" ? enoughP : enoughQ) { continue }
            let (pl, nl) = lines[name]!
            let x0 = (NP.median(pl.map { $0.0 }), 0.0)
            let (x, twoD) = robustLinePoint(pts: pl, nrm: nl, x0: x0, huberMM: huberMM, iters: huberMad == nil ? 12 : 40, huberMad: huberMad)
            let res = zip(nl, pl).map { $0.0 * (x.0 - $1.0) + $0.1 * (x.1 - $1.1) }
            spread[name] = 1.4826 * NP.median(res.map { abs($0) })
            let pe = ((M.0 + x.0 * e.0) + x.1 * nperp.0, (M.1 + x.0 * e.1) + x.1 * nperp.1)
            ends[name] = pe
            if name == "P" { out.twoDP = twoD } else { out.twoDQ = twoD }
            if partial {
                if name == "P" { out.Pxy = pe; out.spreadP = spread[name] } else { out.Qxy = pe; out.spreadQ = spread[name] }
            }
        }
        if ends.count < 2 { trace?.chords.append((stage, P, Q, z, out)); return out }
        let Pe = ends["P"]!, Qe = ends["Q"]!
        let d = (Qe.0 - Pe.0, Qe.1 - Pe.1)
        out.cMM = norm2(d.0, d.1)
        out.betaDeg = PY.degrees(atan2(abs(d.0), abs(d.1)))
        out.spreadMM = PY.hypot(spread["P"]!, spread["Q"]!)
        out.Pxy = Pe
        out.Qxy = Qe
        out.spreadP = partial ? spread["P"] : out.spreadP
        out.spreadQ = partial ? spread["Q"] : out.spreadQ
        trace?.chords.append((stage, P, Q, z, out))
        return out
    }

    // ------------------------------------------------------------------ 各站位（extract_sections 的桌面模式参数）
    public struct Params {
        public var step = 0.1
        public var outliers = 1
        public var tolPx = 0.5
        public var xRngDefault = (-12.0, 12.0)
        public var refinePasses = 12
        public var convergeMM = 0.05
        public var reachMM = 6.0
        public var huberMM = 0.1
        public var huberMad: Double? = 1.5
        public var damping: Double? = 0.5
        public var carveRetry = true
        public var minSeenFrac = 0.3
        public var tipInsetMM = 0.25
        public init() {}
    }

    /// 各站位两叶的弦长、桨叶角（字段名与 Python 相同，键加 _sil）。Tpw：T_prop_from_world；R：归一化半径。
    public static func extractSections(_ views: [ReconView], gpu: ReconGPU, Tpw: Mat4, R: Double, params p: Params,
                                       trace: SectionTrace? = nil, ends: SectionEndsLog? = nil) throws -> [SectionRow] {
        let Tbp = Tpw.inverse()
        var rows = [SectionRow]()
        for s in stations {
            let r0 = min(s * R, R - p.tipInsetMM)
            var rec: SectionRow = ["r_R": .d(s), "r_mm": .d(r0)]
            var cs = [Double](), bs = [Double](), cps = [Double](), bps = [Double]()
            for (blade, sign) in [("A", 1.0), ("B", -1.0)] {
                let xRng = p.xRngDefault
                let yRng = (-0.16 * R - 3.0, 0.16 * R + 3.0)
                let mults = p.carveRetry ? [1, 2, 4] : [1]
                var skip = false
                var med: ChordResult? = nil
                var uv = [(Double, Double)]()
                var touches = false
                var c = 0.0, beta = 0.0
                var P0 = (0.0, 0.0), Q0 = (0.0, 0.0)
                var mult = 1
                for (im, m) in mults.enumerated() {
                    mult = m
                    let last = im == mults.count - 1
                    let tc = DispatchTime.now().uptimeNanoseconds
                    let (field, xs, ys, nSeen) = try carveSlice(views, gpu: gpu, Tbp: Tbp, z: sign * r0, xRng: xRng, yRng: yRng, step: p.step,
                                                                 outliers: p.outliers * m, tolPx: p.tolPx, minSeenFrac: p.minSeenFrac)
                    trace?.carveSeconds += Double(DispatchTime.now().uptimeNanoseconds - tc) / 1e9
                    trace?.nCarve += 1
                    if let t = trace { t.carves.append((sign * r0, p.outliers * m, t.keepFields ? field : [], xs.count, ys.count)) }
                    let tk = DispatchTime.now().uptimeNanoseconds
                    let contour = pickContourLargest(field, xs: xs, ys: ys)
                    trace?.contourSeconds += Double(DispatchTime.now().uptimeNanoseconds - tk) / 1e9
                    trace?.contours.append(contour)
                    rec["n_views_\(blade)_sil"] = .i(nSeen.isEmpty ? 0 : Int(NP.median(counts: nSeen)))
                    guard let ct = contour else {
                        if last { rec["c_R_\(blade)_sil"] = .null; rec["beta_deg_\(blade)_sil"] = .null; skip = true; break }
                        continue
                    }
                    touches = ct.contains { $0.0 >= xs[xs.count - 1] - p.step } || ct.contains { $0.1 <= ys[0] + p.step }
                        || ct.contains { $0.1 >= ys[ys.count - 1] - p.step }
                    rec["open_\(blade)_sil"] = .b(touches)
                    uv = ct.map { ($0.0, sign * $0.1) }
                    if uv.count < 6 {           // geometry.chord_from_section 返回 None 的唯一情形
                        if last { rec["c_R_\(blade)_sil"] = .null; rec["beta_deg_\(blade)_sil"] = .null; skip = true; break }
                        continue
                    }
                    // init = "upper"：外包区域沿切向两端、各自最高的那一点
                    let vmin = uv.map { $0.1 }.min()!, vmax = uv.map { $0.1 }.max()!
                    let band = max(0.4, 0.03 * (vmax - vmin))
                    let lo = uv.filter { $0.1 <= vmin + band }
                    let hi = uv.filter { $0.1 >= vmax - band }
                    var Pp = lo[0], Qq = hi[0]
                    for q in lo where q.0 > Pp.0 { Pp = q }          // numpy argmax：相同时取先出现的
                    for q in hi where q.0 > Qq.0 { Qq = q }
                    c = norm2(Qq.0 - Pp.0, Qq.1 - Pp.1)
                    beta = PY.degrees(atan2(abs(Pp.0 - Qq.0), abs(Pp.1 - Qq.1)))
                    rec["c_R_\(blade)_hull"] = .d(c / R)
                    P0 = (Pp.0, sign * Pp.1)
                    Q0 = (Qq.0, sign * Qq.1)
                    med = try chordEndsByMedian(views, gpu: gpu, Tbp: Tbp, z: sign * r0, P: P0, Q: Q0, reachMM: p.reachMM,
                                                huberMM: p.huberMM, huberMad: p.huberMad, trace: trace, stage: "sections")
                    let ok = med != nil && med!.cMM != nil && Double(min(med!.nP, med!.nQ)) >= 0.5 * Double(max(med!.nP, med!.nQ))
                    if ok || last { break }
                }
                if skip { continue }
                if p.carveRetry { rec["carve_outliers_\(blade)_sil"] = .i(p.outliers * mult) }
                var nPass = 1
                var converged: Bool? = nil
                var prev: ChordResult? = nil
                var move: Double? = nil
                if let m = med, m.cMM != nil {
                    move = max(norm2(m.Pxy!.0 - P0.0, m.Pxy!.1 - P0.1), norm2(m.Qxy!.0 - Q0.0, m.Qxy!.1 - Q0.1))
                }
                while nPass < p.refinePasses, let m = med, m.cMM != nil {
                    let reach = p.reachMM
                    guard var m2 = try chordEndsByMedian(views, gpu: gpu, Tbp: Tbp, z: sign * r0, P: m.Pxy!, Q: m.Qxy!, reachMM: reach,
                                                         huberMM: p.huberMM, huberMad: p.huberMad, trace: trace, stage: "sections"),
                          m2.cMM != nil else { break }
                    nPass += 1
                    move = max(norm2(m2.Pxy!.0 - m.Pxy!.0, m2.Pxy!.1 - m.Pxy!.1), norm2(m2.Qxy!.0 - m.Qxy!.0, m2.Qxy!.1 - m.Qxy!.1))
                    if let dmp = p.damping, nPass >= 3 {
                        let Pd = (m.Pxy!.0 + dmp * (m2.Pxy!.0 - m.Pxy!.0), m.Pxy!.1 + dmp * (m2.Pxy!.1 - m.Pxy!.1))
                        let Qd = (m.Qxy!.0 + dmp * (m2.Qxy!.0 - m.Qxy!.0), m.Qxy!.1 + dmp * (m2.Qxy!.1 - m.Qxy!.1))
                        let dd = (Qd.0 - Pd.0, Qd.1 - Pd.1)
                        m2.Pxy = Pd; m2.Qxy = Qd
                        m2.cMM = norm2(dd.0, dd.1)
                        m2.betaDeg = PY.degrees(atan2(abs(dd.0), abs(dd.1)))
                    }
                    rec["chord_last_update_mm_\(blade)_sil"] = .d(move!)
                    rec["chord_last_update_deg_\(blade)_sil"] = .d(abs(m2.betaDeg! - m.betaDeg!))
                    prev = m
                    med = m2
                    if move! < p.convergeMM { converged = true; break }
                }
                if p.refinePasses > 1, let pv = prev, converged != true, nPass >= p.refinePasses {
                    let m = med!
                    let Pm = (0.5 * (pv.Pxy!.0 + m.Pxy!.0), 0.5 * (pv.Pxy!.1 + m.Pxy!.1))
                    let Qm = (0.5 * (pv.Qxy!.0 + m.Qxy!.0), 0.5 * (pv.Qxy!.1 + m.Qxy!.1))
                    let dm = (Qm.0 - Pm.0, Qm.1 - Pm.1)
                    var mm2 = m
                    mm2.Pxy = Pm; mm2.Qxy = Qm
                    mm2.cMM = norm2(dm.0, dm.1)
                    mm2.betaDeg = PY.degrees(atan2(abs(dm.0), abs(dm.1)))
                    med = mm2
                    converged = false
                }
                if p.refinePasses > 1 {
                    rec["chord_passes_\(blade)_sil"] = .i(nPass)
                    rec["chord_converged_\(blade)_sil"] = converged.map { .b($0) } ?? .null
                }
                rec["beta_deg_\(blade)_hull"] = .d(beta)
                if let m = med, let cm = m.cMM {
                    c = cm
                    beta = m.betaDeg!
                    rec["chord_spread_mm_\(blade)_sil"] = m.spreadMM.rv
                    rec["chord_views_\(blade)_sil"] = .i(min(m.nP, m.nQ))
                    rec["chord_views_P_\(blade)_sil"] = .i(m.nP)
                    rec["chord_views_Q_\(blade)_sil"] = .i(m.nQ)
                    rec["chord_two_d_P_\(blade)_sil"] = m.twoDP.map { .b($0) } ?? .null
                    rec["chord_two_d_Q_\(blade)_sil"] = m.twoDQ.map { .b($0) } ?? .null
                } else {
                    rec["chord_views_\(blade)_sil"] = .i(med == nil ? 0 : min(med!.nP, med!.nQ))
                }
                rec["c_R_\(blade)_sil"] = .d(c / R)
                rec["beta_deg_\(blade)_sil"] = .d(beta)
                if let log = ends {
                    // 与上面写进 c_R、beta 的是同一对点：边界线求出时取 med 的两端，否则取外包区域两端
                    let edges = med?.cMM != nil
                    log.items.append(SectionEnd(rR: s, blade: blade, rMM: r0, zMM: sign * r0, P: edges ? med!.Pxy! : P0,
                                                Q: edges ? med!.Qxy! : Q0, fromEdges: edges, open: touches, converged: converged,
                                                contourUV: uv))
                }
                let wy = uv.map { $0.1 }.max()! - uv.map { $0.1 }.min()!
                let hx = uv.map { $0.0 }.max()! - uv.map { $0.0 }.min()!
                rec["c_R_\(blade)_proj"] = .d(PY.hypot(wy, hx) / R)
                rec["beta_deg_\(blade)_proj"] = .d(PY.degrees(atan2(hx, wy)))
                if !touches {
                    cs.append(c / R); bs.append(beta)
                    cps.append(rec["c_R_\(blade)_proj"]!.double!); bps.append(rec["beta_deg_\(blade)_proj"]!.double!)
                }
            }
            rec["c_R_sil"] = cs.isEmpty ? .null : .d(NP.mean(cs))
            rec["beta_deg_sil"] = bs.isEmpty ? .null : .d(NP.mean(bs))
            rec["c_R_proj"] = cps.isEmpty ? .null : .d(NP.mean(cps))
            rec["beta_deg_proj"] = bps.isEmpty ? .null : .d(NP.mean(bps))
            rec["n_blades_sil"] = .i(cs.count)
            rows.append(rec)
        }
        return rows
    }
}
