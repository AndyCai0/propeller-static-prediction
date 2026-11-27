import Foundation

// 板、屏幕与 iPad 外形的几何，按位姿投到画面里的区域图（2026-09-25，第二阶段第三批 B）。
// 对应 pipeline/propscan/board_mask.py 的 BoardScene（_render、_proj、_design、field、correction、label_image）与 marker_bits。
// 数值照 numpy 的写法与运算顺序；numpy 在这里有几处走 OpenBLAS / LAPACK（小矩阵乘、3×3 求逆、最小二乘），
// 那几处的求和顺序无法照搬，末位可能不同（见 run_boardmask_replay.sh 的核对结果）。

/// 区域代码（与 board_mask.py 相同）。
public enum BoardRegion {
    public static let outside: UInt8 = 0, bezel: UInt8 = 1, screenBG: UInt8 = 2, white: UInt8 = 3, black: UInt8 = 4
    public static let screenCorner: UInt8 = 5, outerCorner: UInt8 = 6, side: UInt8 = 7
}

/// 本帧的改正场（board_mask.BoardScene.correction 的结果）。
public struct BoardCorrection {
    public var coef: [Double]            // 7 个系数
    public var rmsBeforePx: Double
    public var rmsAfterPx: Double
    public var nCorners: Int
    public var kRadial: Double { coef[6] }
}

public final class BoardMaskScene {
    // 苹果尺寸图：iPad Pro 13-inch (M5)
    public static let ipad13ScreenMM = (265.19, 199.14)
    public static let ipad13OuterMM = (281.58, 215.53)
    public static let ipad13ThicknessMM = 5.1
    static let screenCornerMM = 14.0
    static let outerCornerMM = 22.0

    public let board: ArucoGridBoard
    public let markerMM: Double
    public let boardHalf: (Double, Double)
    public let screenHalf: (Double, Double)
    public let outerHalf: (Double, Double)
    public let thickness: Double
    public let backgroundGray: Double
    public let mpp: Double
    let corners: [Int: [(Double, Double)]]
    let bits: [Int: [UInt8]]              // 编号 → 6×6（0/1）
    let bitsSide: Int
    /// 区域图（板面毫米 → 像素，mpp 毫米一像素），labelsW × labelsH，行优先
    public let labels: [UInt8]
    public let labelsW: Int, labelsH: Int
    let A: [Double]                       // 板面 (x, y, 1) → 区域图像素，3×3 行优先

    /// board：流水线的板 json（board_from_meta.json 或 fixture 里的板规格）。backgroundGray 为 nil 时取 json 里 display.background_rgb 的平均，
    /// 没有时 128（与 BoardScene.__init__ 相同）。
    public init(boardJSON json: [String: Any], mmPerPx: Double = 0.1, backgroundGray: Double? = nil) throws {
        guard let b = ArucoGridBoard(json: json) else { throw BoardMaskError("板 json 不是 aruco_grid") }
        board = b
        let disp = json["display"] as? [String: Any] ?? [:]
        let meta = json["meta_board"] as? [String: Any] ?? [:]
        func num(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }
        let margin = num(disp["margin_mm"]) ?? num(json["margin_mm"]) ?? num(meta["margin_mm"]) ?? 6.0
        markerMM = b.markerMM
        let gap = b.gapMM
        let w = Double(b.cols) * markerMM + Double(b.cols - 1) * gap
        let h = Double(b.rows) * markerMM + Double(b.rows - 1) * gap
        boardHalf = (w / 2 + margin, h / 2 + margin)
        if let s = disp["screen_mm"] as? [NSNumber], s.count == 2 { screenHalf = (0.5 * s[0].doubleValue, 0.5 * s[1].doubleValue) }
        else { screenHalf = (0.5 * Self.ipad13ScreenMM.0, 0.5 * Self.ipad13ScreenMM.1) }
        if let s = disp["outer_mm"] as? [NSNumber], s.count == 2 { outerHalf = (0.5 * s[0].doubleValue, 0.5 * s[1].doubleValue) }
        else { outerHalf = (0.5 * Self.ipad13OuterMM.0, 0.5 * Self.ipad13OuterMM.1) }
        thickness = Self.ipad13ThicknessMM
        if let g = backgroundGray {
            self.backgroundGray = g
        } else if let rgb = (disp["background_rgb"] ?? meta["background_rgb"]) as? [NSNumber], !rgb.isEmpty {
            // float(np.mean(rgb))：整数列表的平均（float64）
            self.backgroundGray = NumpyLike.sum(rgb.map { $0.doubleValue }) / Double(rgb.count)
        } else {
            self.backgroundGray = 128.0
        }
        mpp = mmPerPx
        corners = b.nominalCorners()
        // marker_bits：json 里有 bits 就用，没有按 ArUco 字典生成（generateImageMarker(dic, i, 6) > 127）
        var bt: [Int: [UInt8]] = [:]
        var side = 6
        if let ms = json["markers"] as? [[String: Any]] {
            for m in ms {
                guard let id = (m["id"] as? NSNumber)?.intValue, let rows = m["bits"] as? [[NSNumber]] else { continue }
                side = rows.count
                bt[id] = rows.flatMap { $0.map { UInt8($0.intValue) } }
            }
        }
        if bt.isEmpty {
            guard let dic = b.dictionaryID else { throw BoardMaskError("不认识的字典 \(b.dictName)") }
            side = 6
            for i in 0..<(b.cols * b.rows) {
                var img = [UInt8](repeating: 0, count: 36)
                guard ps_bm_aruco_marker(dic, Int32(i), 6, &img) == 0 else { throw BoardMaskError("生成标记 \(i) 失败") }
                bt[i] = img.map { $0 > 127 ? 1 : 0 }
            }
        }
        bits = bt
        bitsSide = side
        let (ox, oy) = outerHalf
        labelsW = Int((2 * ox / mmPerPx).rounded(.toNearestOrEven))
        labelsH = Int((2 * oy / mmPerPx).rounded(.toNearestOrEven))
        A = [1 / mmPerPx, 0, ox / mmPerPx - 0.5, 0, -1 / mmPerPx, oy / mmPerPx - 0.5, 0, 0, 1.0]
        labels = BoardMaskScene.render(W: labelsW, H: labelsH, outerHalf: outerHalf, screenHalf: screenHalf, boardHalf: boardHalf,
                                       mpp: mmPerPx, markerMM: markerMM, corners: corners, bits: bt, side: side)
    }

    /// 板格一边的格数（board_mask.occlusion_mask 的 k_bits）
    public var cellsPerMarker: Int { bitsSide }

    static func render(W: Int, H: Int, outerHalf: (Double, Double), screenHalf: (Double, Double), boardHalf: (Double, Double), mpp: Double,
                       markerMM: Double, corners: [Int: [(Double, Double)]], bits: [Int: [UInt8]], side: Int) -> [UInt8] {
        var lab = [UInt8](repeating: BoardRegion.bezel, count: W * H)
        let (ox, oy) = outerHalf
        func rnd(_ v: Double) -> Int { Int(v.rounded(.toNearestOrEven)) }
        // box：numpy 切片 lab[max(r0,0):max(r1,0), max(c0,0):max(c1,0)]（上界超出时截到图边）
        func box(_ x0: Double, _ y0: Double, _ x1: Double, _ y1: Double) -> (Range<Int>, Range<Int>) {
            let c0 = rnd((x0 + ox) / mpp), c1 = rnd((x1 + ox) / mpp)
            let r0 = rnd((oy - y1) / mpp), r1 = rnd((oy - y0) / mpp)
            let ra = min(max(r0, 0), H), rb = min(max(r1, 0), H)
            let ca = min(max(c0, 0), W), cb = min(max(c1, 0), W)
            return (ra..<max(ra, rb), ca..<max(ca, cb))
        }
        func set(_ b: (Range<Int>, Range<Int>), _ v: UInt8, onlyIf: UInt8? = nil) {
            for r in b.0 { for c in b.1 { if let o = onlyIf, lab[r * W + c] != o { continue }; lab[r * W + c] = v } }
        }
        let (sx, sy) = screenHalf
        let (bx, by) = boardHalf
        set(box(-sx, -sy, sx, sy), BoardRegion.screenBG)
        for ax in [-1.0, 1.0] {
            for ay in [-1.0, 1.0] {
                var xs = [ax * sx, ax * (sx - screenCornerMM)].sorted(), ys = [ay * sy, ay * (sy - screenCornerMM)].sorted()
                set(box(xs[0], ys[0], xs[1], ys[1]), BoardRegion.screenCorner)
                xs = [ax * ox, ax * (ox - outerCornerMM)].sorted(); ys = [ay * oy, ay * (oy - outerCornerMM)].sorted()
                set(box(xs[0], ys[0], xs[1], ys[1]), BoardRegion.outerCorner, onlyIf: BoardRegion.bezel)
            }
        }
        set(box(-bx, -by, bx, by), BoardRegion.white)
        let cell = markerMM / 6.0
        for i in corners.keys.sorted() {
            guard let bt = bits[i], let c = corners[i] else { continue }
            let x0 = c[0].0, y1 = c[0].1
            for r in 0..<6 {
                for q in 0..<6 where bt[r * side + q] == 0 {
                    set(box(x0 + Double(q) * cell, y1 - Double(r + 1) * cell, x0 + Double(q + 1) * cell, y1 - Double(r) * cell), BoardRegion.black)
                }
            }
        }
        return lab
    }

    // ------------------------------------------------------------ 投影与改正场
    /// _proj：P（板面毫米，n×3）→ 像素与深度。T 为 T_cam_from_board（4×4 行优先，mm）。
    static func proj(_ P: [(Double, Double, Double)], _ T: [Double], _ K: [Double]) -> ([(Double, Double)], [Double]) {
        var uv = [(Double, Double)](), z = [Double]()
        uv.reserveCapacity(P.count); z.reserveCapacity(P.count)
        for p in P {
            // Pc = P @ T[:3,:3].T + T[:3,3]
            let c0 = ((p.0 * T[0] + p.1 * T[1]) + p.2 * T[2]) + T[3]
            let c1 = ((p.0 * T[4] + p.1 * T[5]) + p.2 * T[6]) + T[7]
            let c2 = ((p.0 * T[8] + p.1 * T[9]) + p.2 * T[10]) + T[11]
            uv.append((K[0] * c0 / c2 + K[2], K[1] * c1 / c2 + K[3]))
            z.append(c2)
        }
        return (uv, z)
    }

    /// field：改正场在 uv 处的值（_design(uv) @ coef）。
    @inline(__always) static func field(_ u: Double, _ v: Double, _ K: [Double], _ a: [Double]) -> (Double, Double) {
        let x = (u - K[2]) / K[0]
        let y = (v - K[3]) / K[1]
        let r2 = x * x + y * y
        // 行 [1, x, y, 0, 0, 0, fx·x·r²]·coef 与 [0, 0, 0, 1, x, y, fy·y·r²]·coef，按下标顺序累加（零项不改变和）
        let du = (((a[0] + x * a[1]) + y * a[2]) + (K[0] * x * r2) * a[6])
        let dv = (((a[3] + x * a[4]) + y * a[5]) + (K[1] * y * r2) * a[6])
        return (du, dv)
    }

    /// correction：本帧检出角点减投影角点，最小二乘拟合（剔除离群点三轮）。标记少于 3 个或留下的角点少于 12 个返回 nil。
    public func correction(_ det: BoardDetection, T: [Double], K: [Double], insetMM: Double) -> BoardCorrection? {
        if det.ids.count < 3 { return nil }
        var P = [(Double, Double, Double)]()
        for i in det.ids {
            guard let c = corners[i] else { return nil }
            for j in 0..<4 { P.append((c[j].0 + boardInward[j].0 * insetMM, c[j].1 + boardInward[j].1 * insetMM, 0.0)) }
        }
        let (uv, _) = Self.proj(P, T, K)
        let n = uv.count
        var d = [(Double, Double)](repeating: (0, 0), count: n)
        for i in 0..<n { d[i] = (det.corners[2 * i] - uv[i].0, det.corners[2 * i + 1] - uv[i].1) }
        // 设计矩阵 X（2n × 7，行优先）
        var X = [Double](repeating: 0, count: 2 * n * 7)
        for i in 0..<n {
            let x = (uv[i].0 - K[2]) / K[0], y = (uv[i].1 - K[3]) / K[1]
            let r2 = x * x + y * y
            let e = 2 * i * 7, o = (2 * i + 1) * 7
            X[e] = 1; X[e + 1] = x; X[e + 2] = y; X[e + 6] = K[0] * x * r2
            X[o + 3] = 1; X[o + 4] = x; X[o + 5] = y; X[o + 6] = K[1] * y * r2
        }
        func residuals(_ coef: [Double]) -> [Double] {
            (0..<n).map { i -> Double in
                var p0 = 0.0, p1 = 0.0
                for j in 0..<7 { p0 += X[2 * i * 7 + j] * coef[j]; p1 += X[(2 * i + 1) * 7 + j] * coef[j] }
                let a = d[i].0 - p0, b = d[i].1 - p1
                return (a * a + b * b).squareRoot()
            }
        }
        var keep = [Bool](repeating: true, count: n)
        var coef = [Double](repeating: 0, count: 7)
        for _ in 0..<3 {
            let kept = (0..<n).filter { keep[$0] }
            if kept.count < 12 { return nil }
            var Xs = [Double](), ys = [Double]()
            Xs.reserveCapacity(kept.count * 14)
            for i in kept {
                Xs.append(contentsOf: X[(2 * i * 7)..<(2 * i * 7 + 14)])
                ys.append(d[i].0); ys.append(d[i].1)
            }
            guard ps_bm_lstsq(Xs, Int32(2 * kept.count), 7, ys, &coef) >= 0 else { return nil }
            let r = residuals(coef)
            let lim = max(1.0, 3.0 * 1.4826 * NumpyLike.median(kept.map { r[$0] }))
            keep = r.map { $0 <= lim }
        }
        let res = residuals(coef)
        let before = NumpyLike.sum(d.map { $0.0 * $0.0 + $0.1 * $0.1 }) / Double(n)
        let kr = (0..<n).filter { keep[$0] }.map { res[$0] * res[$0] }
        let after = NumpyLike.sum(kr) / Double(kr.count)
        return BoardCorrection(coef: coef, rmsBeforePx: before.squareRoot(), rmsAfterPx: after.squareRoot(), nCorners: kr.count)
    }

    /// label_image：区域图投到画面里（uint8 区域代码，h × w，行优先）。size 为原图 (w, h)；rect 为缩放后坐标里要算的范围。
    /// 每 grid 个像素取一个点：减去改正场得到针孔投影位置，用板平面单应的逆映回板面；其间 cv2.resize 线性插值，cv2.remap 最近邻取值。
    /// 机身侧面（外形以外、机身立方体投影以内）记为 SIDE。
    public func labelImage(T: [Double], K: [Double], size: (Int, Int), scale: Double, corr: BoardCorrection?,
                           rect: (Int, Int, Int, Int), grid: Int = 8) throws -> [UInt8] {
        let (x0, y0, x1, y1) = rect
        let w = x1 - x0, h = y1 - y0
        guard w > 0, h > 0 else { throw BoardMaskError("rect 为空") }
        let nu = (w + grid + grid - 1) / grid, nv = (h + grid + grid - 1) / grid      // np.arange(0, w + grid, grid) 的长度
        // Hb = K @ [r1 r2 t]；M = A @ inv(Hb)
        let Kc = [K[0], 0, K[2], 0, K[1], K[3], 0, 0, 1.0]
        let Rt = [T[0], T[1], T[3], T[4], T[5], T[7], T[8], T[9], T[11]]
        let Hb = NumpyLike.matmul3(Kc, Rt)
        guard let Hi = Mat3Math.inverse(Hb) else { throw BoardMaskError("板平面单应不可逆") }
        let M = NumpyLike.matmul3(A, Hi)
        var mxg = [Float](repeating: 0, count: nu * nv), myg = [Float](repeating: 0, count: nu * nv)
        for j in 0..<nv {
            let V = Double(y0) + Double(j * grid)
            for i in 0..<nu {
                let U = Double(x0) + Double(i * grid)
                var u = (U + 0.5) / scale - 0.5, v = (V + 0.5) / scale - 0.5
                if let c = corr {
                    let f = Self.field(u, v, K, c.coef)
                    u -= f.0; v -= f.1
                }
                let p0 = (u * M[0] + v * M[1]) + M[2]
                let p1 = (u * M[3] + v * M[4]) + M[5]
                let p2 = (u * M[6] + v * M[7]) + M[8]
                mxg[j * nu + i] = p2 <= 0 ? -1e6 : Float(p0 / p2)
                myg[j * nu + i] = Float(p1 / p2)
            }
        }
        let bw = (nu - 1) * grid + 1, bh = (nv - 1) * grid + 1
        var mx = [Float](repeating: 0, count: bw * bh), my = [Float](repeating: 0, count: bw * bh)
        guard ps_bm_resize_linear_f32(mxg, Int32(nu), Int32(nv), &mx, Int32(bw), Int32(bh)) == 0,
              ps_bm_resize_linear_f32(myg, Int32(nu), Int32(nv), &my, Int32(bw), Int32(bh)) == 0 else { throw BoardMaskError("resize 失败") }
        // [:h, :w]
        var cx = [Float](repeating: 0, count: w * h), cy = [Float](repeating: 0, count: w * h)
        for r in 0..<h {
            for c in 0..<w { cx[r * w + c] = mx[r * bw + c]; cy[r * w + c] = my[r * bw + c] }
        }
        var lab = [UInt8](repeating: 0, count: w * h)
        guard ps_bm_remap_nearest_u8(labels, Int32(labelsW), Int32(labelsH), cx, cy, Int32(w), Int32(h), BoardRegion.outside, &lab) == 0 else {
            throw BoardMaskError("remap 失败")
        }
        // 机身侧面
        let (ox, oy) = outerHalf
        var slab = [(Double, Double, Double)]()
        for z in [0.0, -thickness] { for (sx, sy) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { slab.append((sx * ox, sy * oy, z)) } }
        let (buv, bz) = Self.proj(slab, T, K)
        if bz.allSatisfy({ $0 > 10 }) {
            var pts = [Int32]()
            for p in buv {
                var u = p.0, v = p.1
                if let c = corr { let f = Self.field(u, v, K, c.coef); u += f.0; v += f.1 }
                pts.append(Int32((((u + 0.5) * scale - 0.5) - Double(x0)).rounded(.toNearestOrEven)))
                pts.append(Int32((((v + 0.5) * scale - 0.5) - Double(y0)).rounded(.toNearestOrEven)))
            }
            var m = [UInt8](repeating: 0, count: w * h)
            guard ps_bm_fill_hull(&m, Int32(w), Int32(h), pts, Int32(buv.count), 1) == 0 else { throw BoardMaskError("凸包填充失败") }
            for i in 0..<(w * h) where m[i] > 0 && lab[i] == BoardRegion.outside { lab[i] = BoardRegion.side }
        }
        return lab
    }
}

/// numpy 运算的几处照搬（求和顺序、中位数）。
enum NumpyLike {
    /// numpy 对 float64 一维数组的 add.reduce：初值 0 加 pairwise_sum（8 个累加器、块长 128）。
    static func sum(_ a: [Double]) -> Double {
        a.withUnsafeBufferPointer { 0.0 + pairwise($0.baseAddress!, a.count) }
    }

    static func pairwise(_ a: UnsafePointer<Double>, _ n: Int) -> Double {
        if n < 8 {
            var res = 0.0
            for i in 0..<n { res += a[i] }
            return res
        } else if n <= 128 {
            var r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]
            var i = 8
            while i < n - (n % 8) {
                for j in 0..<8 { r[j] += a[i + j] }
                i += 8
            }
            var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
            while i < n { res += a[i]; i += 1 }
            return res
        } else {
            var n2 = n / 2
            n2 -= n2 % 8
            return pairwise(a, n2) + pairwise(a + n2, n - n2)
        }
    }

    /// numpy 对 float32 一维数组的 add.reduce（float32 累加）。
    static func sumF(_ a: UnsafeBufferPointer<Float>) -> Float {
        if a.isEmpty { return 0 }
        return Float(0) + pairwiseF(a.baseAddress!, a.count)
    }

    static func pairwiseF(_ a: UnsafePointer<Float>, _ n: Int) -> Float {
        if n < 8 {
            var res: Float = 0
            for i in 0..<n { res += a[i] }
            return res
        } else if n <= 128 {
            var r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]]
            var i = 8
            while i < n - (n % 8) {
                for j in 0..<8 { r[j] += a[i + j] }
                i += 8
            }
            var res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]))
            while i < n { res += a[i]; i += 1 }
            return res
        } else {
            var n2 = n / 2
            n2 -= n2 % 8
            return pairwiseF(a, n2) + pairwiseF(a + n2, n - n2)
        }
    }

    /// np.median（float64）：中间一个，或中间两个之和除以 2。
    static func median(_ a: [Double]) -> Double {
        let s = a.sorted()
        let n = s.count
        if n % 2 == 1 { return s[n / 2] }
        return (s[n / 2 - 1] + s[n / 2]) / 2
    }

    /// np.median（float32，结果 float32）：中间两个在 float32 里相加再除以 2。会打乱 a 的顺序。
    static func medianF(_ a: inout [Float]) -> Float {
        let n = a.count
        precondition(n > 0)
        if n % 2 == 1 { return select(&a, n / 2) }
        let hi = select(&a, n / 2)
        // 第 n/2-1 小的：左半部分（下标 < n/2）的最大值
        var lo = -Float.infinity
        for i in 0..<(n / 2) where a[i] > lo { lo = a[i] }
        return (lo + hi) / 2
    }

    /// 快速选择：返回第 k 小的元素，并使 a[0..<k] ≤ a[k] ≤ a[k+1...]（没有 NaN）。
    static func select(_ a: inout [Float], _ k: Int) -> Float {
        var lo = 0, hi = a.count - 1
        a.withUnsafeMutableBufferPointer { p in
            while lo < hi {
                // 三数取中
                let mid = lo + (hi - lo) / 2
                if p[mid] < p[lo] { p.swapAt(mid, lo) }
                if p[hi] < p[lo] { p.swapAt(hi, lo) }
                if p[hi] < p[mid] { p.swapAt(hi, mid) }
                let pivot = p[mid]
                var i = lo, j = hi
                while i <= j {
                    while p[i] < pivot { i += 1 }
                    while p[j] > pivot { j -= 1 }
                    if i <= j { p.swapAt(i, j); i += 1; j -= 1 }
                }
                if k <= j { hi = j } else if k >= i { lo = i } else { break }
            }
        }
        return a[k]
    }

    /// 3×3 行优先矩阵乘（逐项按下标顺序累加）。
    static func matmul3(_ a: [Double], _ b: [Double]) -> [Double] {
        var c = [Double](repeating: 0, count: 9)
        for i in 0..<3 { for j in 0..<3 { c[i * 3 + j] = (a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j]) + a[i * 3 + 2] * b[6 + j] } }
        return c
    }
}
