import Foundation

// 全局几何（移植清单第 15 项）用的小工具（2026-09-25，第二阶段第三批 C）。
//
// numpy 在这台 Mac 上的 BLAS 是 OpenBLAS 0.3.23。实测（SP/stage2c/C/probe_blas.py，每项几千组随机数）：
// - 3 维点积（ddot）、3×3 乘向量（dgemv）、N×3 乘 3×3（dgemm）的每个元素都等于从第 0 项起的乘加合并链
//   fma(a2, b2, fma(a1, b1, a0*b0))，与普通顺序相加只有 30% 到 70% 相同；
// - 一维向量的 np.linalg.norm 是 sqrt(上面的点积)；按行的 norm(axis=1) 是普通的 (x²+y²)+z²；
// - mean(axis=0)、sum(列表, axis=0) 是逐行顺序相加。
// 所以这里的点积、矩阵乘一律按乘加合并链写（Swift 的 addingProduct 就是 fma），逐元素运算照 numpy 分开舍入。
// 4×4 求逆（np.linalg.inv）用 Recon/ReconMath.swift 的 Mat4.inverse，末位可能不同。

public typealias V3 = SIMD3<Double>

public enum GMath {
    /// numpy 的 a @ b（3 维，ddot）
    @inline(__always) public static func dot(_ a: V3, _ b: V3) -> Double {
        (a.x * b.x).addingProduct(a.y, b.y).addingProduct(a.z, b.z)
    }

    /// np.linalg.norm(一维 3 维向量)
    @inline(__always) public static func norm(_ a: V3) -> Double { dot(a, a).squareRoot() }

    /// np.linalg.norm(二维 2 维向量)
    @inline(__always) public static func norm2(_ x: Double, _ y: Double) -> Double { (x * x).addingProduct(y, y).squareRoot() }

    /// np.linalg.norm(A, axis=1) 的一行
    @inline(__always) public static func normRow(_ a: V3) -> Double { ((a.x * a.x + a.y * a.y) + a.z * a.z).squareRoot() }

    /// P @ T[:3, :3].T + T[:3, 3]（numpy 的 gemm 加平移）
    @inline(__always) public static func apply(_ T: Mat4, _ p: V3) -> V3 {
        let m = T.m
        return V3((p.x * m[0]).addingProduct(p.y, m[1]).addingProduct(p.z, m[2]) + m[3],
                  (p.x * m[4]).addingProduct(p.y, m[5]).addingProduct(p.z, m[6]) + m[7],
                  (p.x * m[8]).addingProduct(p.y, m[9]).addingProduct(p.z, m[10]) + m[11])
    }

    /// T[:3, :3] @ v（dgemv），不加平移
    @inline(__always) public static func rot(_ T: Mat4, _ v: V3) -> V3 {
        let m = T.m
        return V3((m[0] * v.x).addingProduct(m[1], v.y).addingProduct(m[2], v.z),
                  (m[4] * v.x).addingProduct(m[5], v.y).addingProduct(m[6], v.z),
                  (m[8] * v.x).addingProduct(m[9], v.y).addingProduct(m[10], v.z))
    }

    /// 帧位姿（相机到世界，平移米）→ 平移换成 mm 的同一矩阵
    @inline(__always) public static func mm(_ W: Mat4) -> Mat4 {
        var A = W
        A[0, 3] *= 1000.0; A[1, 3] *= 1000.0; A[2, 3] *= 1000.0
        return A
    }

    /// cam_from_world(fr)：inv(W，平移 mm)
    public static func camFromWorld(_ W: Mat4) -> Mat4 { mm(W).inverse() }

    /// 相机中心（世界 mm）：-R.T @ t（由 T_cw 求）
    @inline(__always) public static func camCentre(_ Tcw: Mat4) -> V3 {
        let m = Tcw.m
        let t = V3(m[3], m[7], m[11])
        return V3(((-m[0]) * t.x).addingProduct(-m[4], t.y).addingProduct(-m[8], t.z),
                  ((-m[1]) * t.x).addingProduct(-m[5], t.y).addingProduct(-m[9], t.z),
                  ((-m[2]) * t.x).addingProduct(-m[6], t.y).addingProduct(-m[10], t.z))
    }

    /// _project：世界点 → (u, v, z)
    @inline(__always) public static func project(_ P: V3, _ Tcw: Mat4, _ K: (Double, Double, Double, Double)) -> (Double, Double, Double) {
        let c = apply(Tcw, P)
        return (K.0 * c.x / c.z + K.2, K.1 * c.y / c.z + K.3, c.z)
    }

    /// _ray_to_plane / _rays_to_plane：像素 (u, v) 的视线与平面（法向 n、过 p0）的交点。W 为相机到世界（平移米）。
    @inline(__always) public static func rayToPlane(_ u: Double, _ v: Double, W: Mat4, K: (Double, Double, Double, Double), n: V3, p0: V3) -> V3 {
        let Wm = mm(W)
        let vec = V3((u - K.2) / K.0, (v - K.3) / K.1, 1.0)
        let d = rot(Wm, vec)
        let o = V3(Wm[0, 3], Wm[1, 3], Wm[2, 3])
        let t = dot(p0 - o, n) / dot(d, n)
        return o + t * d
    }

    /// 同上，平移已换成 mm 的位姿（批量调用时少算一次）
    @inline(__always) public static func rayToPlaneMM(_ u: Double, _ v: Double, Wm: Mat4, K: (Double, Double, Double, Double), n: V3, p0: V3) -> V3 {
        let vec = V3((u - K.2) / K.0, (v - K.3) / K.1, 1.0)
        let d = rot(Wm, vec)
        let o = V3(Wm[0, 3], Wm[1, 3], Wm[2, 3])
        let t = dot(p0 - o, n) / dot(d, n)
        return o + t * d
    }

    /// np.median(A, axis=0)
    public static func medianRows(_ a: [V3]) -> V3 {
        V3(median(a.map { $0.x }), median(a.map { $0.y }), median(a.map { $0.z }))
    }

    /// np.median（不含 NaN）：与 NP.median 结果相同（偶数个时两个中间值的和除以 2），用部分排序代替整体排序
    public static func median(_ a0: [Double]) -> Double {
        var a = a0
        let n = a.count
        precondition(n > 0)
        let hi = select(&a, n / 2)
        if n % 2 == 1 { return hi }
        var lo = -Double.infinity                  // select 之后下标 n/2 之前的都不大于 hi，其中最大的就是第 n/2-1 小
        for i in 0..<(n / 2) where a[i] > lo { lo = a[i] }
        return (lo + hi) / 2.0
    }

    /// 第 k 小（从 0 数），就地部分排序（Hoare 划分）
    static func select(_ a: inout [Double], _ k: Int) -> Double {
        var lo = 0, hi = a.count - 1
        while lo < hi {
            let pivot = a[(lo + hi) / 2]
            var i = lo, j = hi
            while i <= j {
                while a[i] < pivot { i += 1 }
                while a[j] > pivot { j -= 1 }
                if i <= j { a.swapAt(i, j); i += 1; j -= 1 }
            }
            if k <= j { hi = j } else if k >= i { lo = i } else { break }
        }
        return a[k]
    }

    /// A.mean(axis=0)：逐行顺序相加再除以行数
    public static func meanRows(_ a: [V3]) -> V3 {
        var s = V3(0, 0, 0)
        for p in a { s = s + p }
        return s / Double(a.count)
    }

    /// np.linalg.svd(A, full_matrices=False)[2][0]（A 为 m×3），LAPACK dgesdd
    public static func svdFirstRight(_ a: [V3]) -> V3? {
        var flat = [Double]()
        flat.reserveCapacity(3 * a.count)
        for p in a { flat.append(p.x); flat.append(p.y); flat.append(p.z) }
        var v = [0.0, 0.0, 0.0]
        guard ps_svd_first_right(flat, Int32(a.count), &v) == 1 else { return nil }
        return V3(v[0], v[1], v[2])
    }

    /// d - (d @ n) * n，再除以 max(norm, eps)
    @inline(__always) public static func horizontalUnit(_ d0: V3, n: V3, eps: Double = 0) -> V3 {
        let d = d0 - dot(d0, n) * n
        let l = norm(d)
        return d / (eps > 0 ? max(l, eps) : l)
    }

    /// view_angles 的仰角（度）：相机中心相对 T_tw 原点
    @inline(__always) public static func viewAngle(W: Mat4, Ttw: Mat4) -> (az: Double, el: Double) {
        let cw = V3(W[0, 3] * 1000.0, W[1, 3] * 1000.0, W[2, 3] * 1000.0)
        let ct = apply(Ttw, cw)
        return (PY.degrees(atan2(ct.y, ct.x)), PY.degrees(atan2(ct.z, PY.hypot(ct.x, ct.y))))
    }

    /// capsule_polygon：桌面坐标系里沿 x 轴的长圆形（右半 n_arc 点，再接左半）
    public static func capsulePolygon(_ halfLength: Double, _ halfWidth: Double, nArc: Int = 24) -> [(Double, Double)] {
        let a = NP.linspace(-Double.pi / 2, Double.pi / 2, nArc)
        var right = [(Double, Double)]()
        for t in a { right.append((halfLength - halfWidth + halfWidth * cos(t), halfWidth * sin(t))) }
        return right + right.map { (-$0.0, -$0.1) }
    }

    /// _inside_convex：点是否在凸多边形以内（边上算以内）
    @inline(__always) public static func insideConvex(_ u: Double, _ v: Double, _ poly: [(Double, Double)]) -> Bool {
        var allPos = true, allNeg = true
        let n = poly.count
        for i in 0..<n {
            let p = poly[i], q = poly[(i + 1) % n]
            let ex = q.0 - p.0, ey = q.1 - p.1
            let rx = u - p.0, ry = v - p.1
            let cr = ex * ry - ey * rx
            if !(cr >= 0) { allPos = false }
            if !(cr <= 0) { allNeg = false }
        }
        return allPos || allNeg
    }

    /// np.round(x)（四舍六入五成双）后转整数
    @inline(__always) public static func roundInt(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    /// Python 的 int(x)（向零截断）
    @inline(__always) public static func truncInt(_ x: Double) -> Int { Int(x.rounded(.towardZero)) }

    /// math.radians
    @inline(__always) public static func radians(_ d: Double) -> Double { (Double.pi / 180.0) * d }
}

/// 按位压缩的逐帧掩码（与 _vision_masks、_board_masks 的返回值相同：裁剪左上角 x0、y0，h 行 w 列，np.packbits 高位在前）。
public struct PackedMask {
    public var x0: Int
    public var y0: Int
    public var w: Int
    public var h: Int
    public var bits: [UInt8]
    public init(x0: Int, y0: Int, w: Int, h: Int, bits: [UInt8]) {
        self.x0 = x0; self.y0 = y0; self.w = w; self.h = h; self.bits = bits
    }

    /// 整幅坐标 (u, v) 处是否为 1；裁剪范围外为 0（与 _unpack_vision 展开后的整幅图相同）
    @inline(__always) public func at(_ u: Int, _ v: Int) -> Bool {
        let x = u - x0, y = v - y0
        if x < 0 || y < 0 || x >= w || y >= h { return false }
        let i = y * w + x
        return bits[i >> 3] & (0x80 >> UInt8(i & 7)) != 0
    }

    /// 由 0/1 字节图（行主序、h×w）压缩
    public static func pack(x0: Int, y0: Int, w: Int, h: Int, bytes: UnsafePointer<UInt8>, stride: Int) -> PackedMask {
        var bits = [UInt8](repeating: 0, count: (w * h + 7) / 8)
        var i = 0
        for y in 0..<h {
            let row = bytes + y * stride
            for x in 0..<w {
                if row[x] != 0 { bits[i >> 3] |= 0x80 >> UInt8(i & 7) }
                i += 1
            }
        }
        return PackedMask(x0: x0, y0: y0, w: w, h: h, bits: bits)
    }
}
