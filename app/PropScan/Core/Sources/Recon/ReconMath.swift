import Foundation

// 重解用的小工具：4×4 变换、与 numpy / Python 同口径的数列与统计（2026-09-25，第二阶段第一批）。
//
// 为什么要"同口径"：取样网格、截面布点这些 float64 数交给 GPU 之后按双单精度投影，再按 1/32 像素取整。
// 网格坐标差一个末位，取样结果在极少数点上就会不同。所以 arange、linspace、百分位、中位数、Python 的 round 与 hypot
// 都照 numpy 1.26 / Python 3.9 的算法与运算顺序写（arange 已用 20 万个值核对：numpy 是 start + i*delta 两次舍入，不是乘加合并）。
// 矩阵乘、求逆、点积在 numpy 里走 OpenBLAS / LAPACK，求和顺序与是否乘加合并无法照搬，这里按普通顺序算，差在末位。

/// 4×4 齐次变换，行优先存 16 个 Double。
public struct Mat4: Equatable {
    public var m: [Double]
    public init(_ m: [Double]) { precondition(m.count == 16); self.m = m }
    public static let identity = Mat4([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    @inline(__always) public subscript(_ r: Int, _ c: Int) -> Double {
        get { m[r * 4 + c] }
        set { m[r * 4 + c] = newValue }
    }

    public static func * (a: Mat4, b: Mat4) -> Mat4 {
        var o = [Double](repeating: 0, count: 16)
        for r in 0..<4 {
            for c in 0..<4 {
                var s = 0.0
                for k in 0..<4 { s += a.m[r * 4 + k] * b.m[k * 4 + c] }
                o[r * 4 + c] = s
            }
        }
        return Mat4(o)
    }

    /// 点 p 经变换：R p + t（与 numpy 的 P @ T[:3,:3].T + T[:3,3] 同一公式，求和按 0、1、2 的顺序）。
    @inline(__always) public func apply(_ x: Double, _ y: Double, _ z: Double) -> (Double, Double, Double) {
        let a = m[0] * x + m[1] * y + m[2] * z + m[3]
        let b = m[4] * x + m[5] * y + m[6] * z + m[7]
        let c = m[8] * x + m[9] * y + m[10] * z + m[11]
        return (a, b, c)
    }

    /// 一般 4×4 求逆：列主元 LU 分解后解 A X = I（与 LAPACK dgesv 同一算法；numpy.linalg.inv 走 OpenBLAS，末位可能不同）。
    public func inverse() -> Mat4 {
        var a = m
        var piv = [Int](0..<4)
        for j in 0..<4 {
            var p = j
            var best = abs(a[j * 4 + j])
            for i in (j + 1)..<4 where abs(a[i * 4 + j]) > best { best = abs(a[i * 4 + j]); p = i }
            if p != j {
                for c in 0..<4 { a.swapAt(j * 4 + c, p * 4 + c) }
                piv.swapAt(j, p)
            }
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
        return Mat4(x)
    }
}

public enum NP {
    /// numpy.arange(start, stop, step)（float）：长度 ceil((stop-start)/step)；第 0、1 项是 start、start+step，
    /// 之后 start + i*delta，delta = (start+step) - start，乘和加分两次舍入。
    public static func arange(_ start: Double, _ stop: Double, _ step: Double) -> [Double] {
        let lenD = ((stop - start) / step).rounded(.up)
        let n = lenD > 0 ? Int(lenD) : 0
        if n <= 0 { return [] }
        var out = [Double](repeating: 0, count: n)
        out[0] = start
        if n == 1 { return out }
        out[1] = start + step
        let delta = out[1] - start
        if n > 2 {
            for i in 2..<n {
                let t = Double(i) * delta
                out[i] = start + t
            }
        }
        return out
    }

    /// numpy.linspace(start, stop, num, endpoint)：y = i*step + start，endpoint 时最后一项等于 stop。
    public static func linspace(_ start: Double, _ stop: Double, _ num: Int, endpoint: Bool = true) -> [Double] {
        let div = endpoint ? num - 1 : num
        let delta = stop - start
        var out = [Double](repeating: 0, count: num)
        if div > 0 {
            let step = delta / Double(div)
            if step == 0 {
                for i in 0..<num { out[i] = (Double(i) / Double(div)) * delta + start }
            } else {
                for i in 0..<num { let t = Double(i) * step; out[i] = t + start }
            }
        } else {
            for i in 0..<num { out[i] = Double(i) * delta + start }
        }
        if endpoint && num > 1 { out[num - 1] = stop }
        return out
    }

    /// numpy 的 _lerp：t >= 0.5 时从 b 往回算。
    @inline(__always) static func lerp(_ a: Double, _ b: Double, _ t: Double) -> Double {
        let d = b - a
        if t >= 0.5 { return b - d * (1 - t) }
        return a + d * t
    }

    /// numpy.percentile(a, q)（默认 linear 方法，a 不含 NaN）。
    public static func percentile(_ a: [Double], _ q: Double) -> Double {
        precondition(!a.isEmpty)
        let s = a.sorted()
        let n = s.count
        let quant = q / 100.0
        let vi = Double(n - 1) * quant
        if vi >= Double(n - 1) { return s[n - 1] }
        if vi < 0 { return s[0] }
        let prev = vi.rounded(.down)
        let i = Int(prev)
        let g = vi - prev
        return lerp(s[i], s[i + 1], g)
    }

    /// numpy.median：偶数个时两个中间值的和除以 2。
    public static func median(_ a: [Double]) -> Double {
        precondition(!a.isEmpty)
        let s = a.sorted()
        let n = s.count
        if n % 2 == 1 { return s[n / 2] }
        return (s[n / 2 - 1] + s[n / 2]) / 2.0
    }

    public static func median(_ a: [Float]) -> Double { median(a.map { Double($0) }) }

    /// numpy.median 用于非负小整数（看到的视角数）：按计数找两个中间值，结果与排序后取中间相同，不用排序十几万个数。
    public static func median(counts a: [Int32]) -> Double {
        precondition(!a.isEmpty)
        var mx: Int32 = 0
        for x in a { precondition(x >= 0); if x > mx { mx = x } }
        var hist = [Int](repeating: 0, count: Int(mx) + 1)
        for x in a { hist[Int(x)] += 1 }
        func kth(_ k: Int) -> Int {            // 第 k 小（从 0 数）
            var c = 0
            for (v, h) in hist.enumerated() { c += h; if c > k { return v } }
            return Int(mx)
        }
        let n = a.count
        if n % 2 == 1 { return Double(kth(n / 2)) }
        return (Double(kth(n / 2 - 1)) + Double(kth(n / 2))) / 2.0
    }

    /// numpy 一维连续数组的求和：第一个元素加上其余元素的成对求和（pairwise_sum，8 路展开，块长 128）。
    public static func sum(_ a: [Double]) -> Double {
        if a.isEmpty { return 0 }
        return a.withUnsafeBufferPointer { p in p[0] + pairwise(p.baseAddress! + 1, a.count - 1) }
    }

    static func pairwise(_ a: UnsafePointer<Double>, _ n: Int) -> Double {
        if n < 8 {
            var res = 0.0
            for i in 0..<n { res += a[i] }
            return res
        } else if n <= 128 {
            var r = (a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7])
            var i = 8
            while i < n - (n % 8) {
                r.0 += a[i]; r.1 += a[i + 1]; r.2 += a[i + 2]; r.3 += a[i + 3]
                r.4 += a[i + 4]; r.5 += a[i + 5]; r.6 += a[i + 6]; r.7 += a[i + 7]
                i += 8
            }
            var res = ((r.0 + r.1) + (r.2 + r.3)) + ((r.4 + r.5) + (r.6 + r.7))
            while i < n { res += a[i]; i += 1 }
            return res
        } else {
            var n2 = n / 2
            n2 -= n2 % 8
            return pairwise(a, n2) + pairwise(a + n2, n - n2)
        }
    }

    /// numpy.mean（一维连续）
    public static func mean(_ a: [Double]) -> Double { sum(a) / Double(a.count) }
}

public enum PY {
    /// Python 的 round(x)（四舍六入五成双）取整
    @inline(__always) public static func round(_ x: Double) -> Int { Int(x.rounded(.toNearestOrEven)) }

    /// Python 3.9 的 math.hypot(x, y)（mathmodule.c vector_norm：按最大值缩放，带补偿的平方和）。
    public static func hypot(_ a: Double, _ b: Double) -> Double {
        let x0 = abs(a), x1 = abs(b)
        if x0.isInfinite || x1.isInfinite { return .infinity }
        if x0.isNaN || x1.isNaN { return .nan }
        let mx = max(x0, x1)
        if mx == 0 { return mx }
        var csum = 1.0, frac = 0.0
        for v in [x0, x1] {
            var x = v / mx
            x = x * x
            let old = csum
            csum += x
            frac += (old - csum) + x
        }
        return mx * (csum - 1.0 + frac).squareRoot()
    }

    /// math.degrees
    @inline(__always) public static func degrees(_ r: Double) -> Double { r * (180.0 / Double.pi) }

    /// statistics.median
    public static func statMedian(_ a: [Double]) -> Double { NP.median(a) }
}
