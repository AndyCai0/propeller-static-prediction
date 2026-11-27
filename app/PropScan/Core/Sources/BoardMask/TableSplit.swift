import Foundation

// 桌面上的物体（board_mask._table_split：先 tabletop._saturation_split，再 tabletop._chroma_split），2026-09-25 第三批 B。
// 板判据掩码在屏幕外形以外、没有 Vision 掩码时用它判断桌面上的东西；找桨与求桨高时（table_roi 全零）只用它的成败决定
// 桌面那一块要不要记为"不知道"。
// 数值照 numpy float32 的写法。色度判据里 numpy 用 LAPACK 的 float32 SVD（sgesdd）求桌面色度的主轴，这里用 2×2 协方差的
// 特征向量（double 累加）代替：方向相同、末位不同，只影响离阈值极近的像素。

struct TableSplitResult {
    var mask: [UInt8]?                 // 物体掩码（0/1，与输入同尺寸），nil 表示判据建不起来
    var method: String?                // "saturation" / "chroma"
    var skipped: String?
    var sTable: Double?, sObj: Double?, threshold: Double?
    var tableRG: [Double]?
    var saturationFailed: String?
    var saturationFailedSet = false    // Python 里 saturation_failed 键是否存在（值可能是 None）
}

enum TableSplit {
    /// _table_split(sub, region)：sub 为 BGR uint8（w×h×3，紧密排列），region 为 0/1。needMask 为假时只判断成败、不算掩码内容
    /// （调用方的 table_roi 全零时掩码内容用不到；成败与 needMask 为真时相同）。
    static func split(sub: UnsafePointer<UInt8>, w: Int, h: Int, region: UnsafePointer<UInt8>, needMask: Bool) -> TableSplitResult {
        var s = saturation(sub: sub, w: w, h: h, roi: region, needMask: needMask)
        if s.mask != nil {
            s.method = "saturation"
            return s
        }
        var c = chroma(sub: sub, w: w, h: h, roi: region, needMask: needMask)
        c.saturationFailed = s.skipped
        c.saturationFailedSet = true
        return c
    }

    /// tabletop._saturation_split(sub, roi)（block_px 为 None）
    static func saturation(sub: UnsafePointer<UInt8>, w: Int, h: Int, roi: UnsafePointer<UInt8>, needMask: Bool) -> TableSplitResult {
        let n = w * h
        var hsv = [UInt8](repeating: 0, count: n * 3)
        guard ps_bm_bgr2hsv(sub, Int32(w), Int32(h), w * 3, &hsv) == 0 else { return TableSplitResult(skipped: "opencv_failed") }
        var s1 = [Float](repeating: 0, count: n)
        for i in 0..<n { s1[i] = Float(hsv[3 * i + 1]) }
        var sat = [Float](repeating: 0, count: n)
        guard ps_bm_gaussian_f32(s1, Int32(w), Int32(h), 0.8, &sat) == 0 else { return TableSplitResult(skipped: "opencv_failed") }
        var sIn = [Float]()
        sIn.reserveCapacity(n)
        for i in 0..<n where roi[i] != 0 { sIn.append(sat[i]) }
        if sIn.count < 2000 { return TableSplitResult(skipped: "roi_too_small") }
        var tmp = sIn
        let sTable = Double(NumpyLike.medianF(&tmp))
        let half = Float(0.5 * sTable)                 // float32 数组与 Python float 比较：numpy 1.x 把标量转成 float32
        var low = sIn.filter { $0 < half }
        if low.count < 500 || sTable < 40 { return TableSplitResult(skipped: "no_low_saturation_object", sTable: sTable) }
        let sObj = Double(NumpyLike.medianF(&low))
        let thr = 0.5 * (sTable + sObj)
        var r = TableSplitResult(mask: [], sTable: sTable, sObj: sObj, threshold: thr)
        if needMask {
            let t32 = Float(thr)
            var m = [UInt8](repeating: 0, count: n)
            for i in 0..<n where sat[i] < t32 && roi[i] != 0 { m[i] = 1 }
            _ = ps_bm_open_ellipse(&m, Int32(w), Int32(h), 5)
            r.mask = m
        }
        return r
    }

    /// tabletop._chroma_split(sub, roi)
    static func chroma(sub: UnsafePointer<UInt8>, w: Int, h: Int, roi: UnsafePointer<UInt8>, needMask: Bool) -> TableSplitResult {
        let n = w * h
        var bl = [UInt8](repeating: 0, count: n * 3)
        guard ps_bm_gaussian_u8(sub, Int32(w), Int32(h), w * 3, 3, 1.0, &bl) == 0 else { return TableSplitResult(skipped: "opencv_failed") }
        // img = blur.astype(float32) + 1；tot = img.sum(axis=2)（float32，按 b、g、r 顺序）；X = (r/tot, g/tot)
        var X0 = [Float](repeating: 0, count: n), X1 = [Float](repeating: 0, count: n)
        for i in 0..<n {
            let b = Float(bl[3 * i]) + 1, g = Float(bl[3 * i + 1]) + 1, r = Float(bl[3 * i + 2]) + 1
            let tot = Float(0) + ((b + g) + r)
            X0[i] = r / tot
            X1[i] = g / tot
        }
        var in0 = [Float](), in1 = [Float]()
        in0.reserveCapacity(n); in1.reserveCapacity(n)
        for i in 0..<n where roi[i] != 0 { in0.append(X0[i]); in1.append(X1[i]) }
        let m = in0.count
        if m < 2000 { return TableSplitResult(skipped: "roi_too_small") }
        var t0 = in0, t1 = in1
        let med0 = NumpyLike.medianF(&t0), med1 = NumpyLike.medianF(&t1)
        // D = Xin - med；mad = 1.4826·median(|D|) + 1e-4（float32）
        var a0 = [Float](repeating: 0, count: m), a1 = [Float](repeating: 0, count: m)
        for i in 0..<m { a0[i] = abs(in0[i] - med0); a1[i] = abs(in1[i] - med1) }
        let mad0 = Float(1.4826) * NumpyLike.medianF(&a0) + Float(1e-4)
        let mad1 = Float(1.4826) * NumpyLike.medianF(&a1) + Float(1e-4)
        // core：|D / mad| < 2.5 的像素；求主轴（core 减去均值后的 2×2 协方差的特征向量）
        var c0 = [Float](), c1 = [Float]()
        for i in 0..<m {
            let d0 = in0[i] - med0, d1 = in1[i] - med1
            let q0 = d0 / mad0, q1 = d1 / mad1
            if (q0 * q0 + q1 * q1).squareRoot() < 2.5 { c0.append(d0); c1.append(d1) }
        }
        if c0.count < 1000 { return TableSplitResult(skipped: "table_model_failed") }
        var mu0 = 0.0, mu1 = 0.0
        for i in 0..<c0.count { mu0 += Double(c0[i]); mu1 += Double(c1[i]) }
        mu0 /= Double(c0.count); mu1 /= Double(c0.count)
        var sxx = 0.0, sxy = 0.0, syy = 0.0
        for i in 0..<c0.count {
            let x = Double(c0[i]) - mu0, y = Double(c1[i]) - mu1
            sxx += x * x; sxy += x * y; syy += y * y
        }
        // 对称 2×2 的特征向量：第一行对应较大的特征值（与 SVD 的 vt 行顺序相同；符号不影响结果）
        let tr = sxx + syy, det = sxx * syy - sxy * sxy
        let disc = max(0, tr * tr / 4 - det).squareRoot()
        let l1 = tr / 2 + disc
        var v1: (Double, Double)
        if abs(sxy) > 1e-300 { v1 = (l1 - syy, sxy) } else { v1 = sxx >= syy ? (1, 0) : (0, 1) }
        let nv = (v1.0 * v1.0 + v1.1 * v1.1).squareRoot()
        v1 = (v1.0 / nv, v1.1 / nv)
        let vt: [Float] = [Float(v1.0), Float(v1.1), Float(-v1.1), Float(v1.0)]
        // proj_in = D @ vt.T；scale = max(1.4826·median(|proj − median(proj)|), 0.0015)
        var p0 = [Float](repeating: 0, count: m), p1 = [Float](repeating: 0, count: m)
        for i in 0..<m {
            let d0 = in0[i] - med0, d1 = in1[i] - med1
            p0[i] = d0 * vt[0] + d1 * vt[1]
            p1[i] = d0 * vt[2] + d1 * vt[3]
        }
        var q = p0
        let pm0 = NumpyLike.medianF(&q)
        q = p1
        let pm1 = NumpyLike.medianF(&q)
        var e0 = p0.map { abs($0 - pm0) }, e1 = p1.map { abs($0 - pm1) }
        let sc0 = max(Float(1.4826) * NumpyLike.medianF(&e0), Float(0.0015))
        let sc1 = max(Float(1.4826) * NumpyLike.medianF(&e1), Float(0.0015))
        // dist（全图）与范围内的直方图（80 格，0 到 20）
        var dist = [Float](repeating: 0, count: n)
        var hist = [Double](repeating: 0, count: 80)
        for i in 0..<n {
            let d0 = X0[i] - med0, d1 = X1[i] - med1
            let u0 = (d0 * vt[0] + d1 * vt[1]) / sc0, u1 = (d0 * vt[2] + d1 * vt[3]) / sc1
            let dv = (u0 * u0 + u1 * u1).squareRoot()
            dist[i] = dv
            if roi[i] != 0 {
                let c = min(max(Double(dv), 0), 20)
                hist[min(Int(c * 4.0), 79)] += 1
            }
        }
        // Otsu
        var wsum = [Double](repeating: 0, count: 80), mu = [Double](repeating: 0, count: 80)
        var acc = 0.0, accm = 0.0
        for i in 0..<80 {
            acc += hist[i]; wsum[i] = acc
            accm += hist[i] * ((Double(i) + 0.5) * 0.25); mu[i] = accm
        }
        var best = -1, bestV = -Double.infinity
        for i in 0..<79 {
            let num = mu[79] * wsum[i] - mu[i] * wsum[79]
            let v = (num * num) / (wsum[i] * (wsum[79] - wsum[i]))
            if v.isNaN { continue }
            if v > bestV { bestV = v; best = i }
        }
        if best < 0 { return TableSplitResult(skipped: "table_model_failed") }
        let thr = min(max(Double(best + 1) * 0.25, 3.5), 8.0)
        let t32 = Float(thr)
        var mm = [UInt8](repeating: 0, count: n)
        var cnt = 0
        for i in 0..<n where dist[i] > t32 && roi[i] != 0 { mm[i] = 1; cnt += 1 }
        if cnt < 500 { return TableSplitResult(skipped: "no_object_by_chroma", threshold: thr) }
        var r = TableSplitResult(mask: [], method: "chroma", sTable: 0, sObj: 0, threshold: thr, tableRG: [Double(med0), Double(med1)])
        if needMask {
            _ = ps_bm_open_ellipse(&mm, Int32(w), Int32(h), 5)
            r.mask = mm
        }
        return r
    }
}
