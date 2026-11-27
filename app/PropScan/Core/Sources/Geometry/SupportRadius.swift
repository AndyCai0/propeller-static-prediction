import Foundation

// 支撑物半径（移植清单第 15 项之 measure_support_radius 与 support_side_frames；2026-09-25，第二阶段第三批 C）。
// 对应 pipeline/propscan/tabletop.py 第 988–1065 行。掩码是 Vision 的掩码（软掩码 > 127，按位压缩），由调用方给出。

public enum SupportRadius {
    public static let probeBelowMM: [Double] = [25.0, 40.0, 55.0]     // SUPPORT_PROBE_BELOW_MM
    // 细柱支撑物（2026-10-03，与 tabletop.py 的 SUPPORT_THIN_* 相同）：另量一组跨过不超过 3 mm 缺口的宽度，
    // 中位数小于 20 mm 时按细柱用这组宽度；否则照原来的做法（粗的支撑物原来量得出时结果不变；量不出时用这组宽度）
    public static let thinMinMM = 6.0, thinBelowMM = 20.0, gapMM = 5.0, snapMM = 5.0
    // 量得的直径超过支撑物要求（60 mm）时改按每帧离轴最近、宽度合理的一段（2026-10-04，与 tabletop.py 的 SUPPORT_MAX_DIAMETER_MM 等相同）
    public static let maxDiameterMM = 60.0, searchMM = 45.0, offsetTolMM = 8.0

    /// 相机中心在 T_tw 桌面系里的方位角与仰角（弧度）：ct = T_tw[:3, :3] @ cw + T_tw[:3, 3]，cw = -R.T @ t
    @inline(__always) static func azEl(Tcw: Mat4, Ttw: Mat4) -> (Double, Double) {
        let cw = GMath.camCentre(Tcw)
        let ct = GMath.apply(Ttw, cw)
        return (atan2(ct.y, ct.x), atan2(ct.z, PY.hypot(ct.x, ct.y)))
    }

    /// support_side_frames：相机方位与展向接近垂直（|sin 方位| ≥ 0.8）、仰角不到 maxElDeg 的帧
    public static func sideFrames(idx: [Int], poses: [Mat4?], Ttw: Mat4, maxElDeg: Double = 50.0) -> [Int] {
        idx.filter { k in
            let (az, el) = azEl(Tcw: GMath.camFromWorld(poses[k]!), Ttw: Ttw)
            return abs(sin(az)) >= 0.8 && el <= GMath.radians(maxElDeg)
        }
    }

    /// measure_support_radius：zTop、zBottom 为支撑物顶面、底面（桨的坐标平面里，mm）。量不出来时 nil。
    /// vision 的顺序与原函数里 dict 的顺序相同。
    public static func measure(vision: [(k: Int, m: PackedMask)], Ttw: Mat4, zTop: Double, zBottom: Double, poses: [Mat4?],
                               K: (Int) -> (Double, Double, Double, Double), rgbSize: (Int) -> (Int, Int)) -> (radius: Double?, widths: [Double]) {
        let Twt = Ttw.inverse()
        var widths = [Double](), bridged = [Double]()
        for below in probeBelowMM {
            let zp = zTop - below
            if zp < zBottom + 5.0 { continue }
            let (w, b) = widthsAt(vision: vision, Ttw: Ttw, Twt: Twt, zProbe: zp, poses: poses, K: K, rgbSize: rgbSize)
            widths += w
            bridged += b
        }
        let thin = bridged.filter { thinMinMM <= $0 && $0 <= 200.0 }
        var r: Double?
        if thin.count >= 5, NP.median(thin) < thinBelowMM {
            r = 0.5 * NP.percentile(thin, 80)
        } else {
            let ok = widths.filter { 20.0 <= $0 && $0 <= 200.0 }
            r = ok.count < 5 ? (thin.count >= 5 ? 0.5 * NP.percentile(thin, 80) : nil) : 0.5 * NP.percentile(ok, 80)
        }
        guard let r0 = r, 2.0 * r0 > maxDiameterMM else { return (r, widths) }
        // 超出要求：离轴最近、宽度合理的一段（_support_segments_at）
        var segs = [(w: Double, off: Double)]()
        for below in probeBelowMM {
            let zp = zTop - below
            if zp < zBottom + 5.0 { continue }
            segs += segmentsAt(vision: vision, Ttw: Ttw, Twt: Twt, zProbe: zp, poses: poses, K: K, rgbSize: rgbSize)
        }
        guard segs.count >= 5 else { return (r0, widths) }
        let oMed = NP.median(segs.map { $0.off })
        let keep = segs.filter { abs($0.off - oMed) <= offsetTolMM }.map { $0.w }
        return (0.5 * NP.percentile(keep, 80), widths)
    }

    /// _support_segments_at：侧视的帧里，量的那一行上跨过 gapMM 以内缺口连成的各段中，宽 thinMinMM 到 maxDiameterMM、中心离轴最近
    /// （searchMM 以内）的一段（宽度、离轴的带符号距离，mm），每帧至多一个
    static func segmentsAt(vision: [(k: Int, m: PackedMask)], Ttw: Mat4, Twt: Mat4, zProbe: Double, poses: [Mat4?],
                           K: (Int) -> (Double, Double, Double, Double), rgbSize: (Int) -> (Int, Int)) -> [(w: Double, off: Double)] {
        let a0 = GMath.apply(Twt, V3(0, 0, zProbe)), a1 = GMath.apply(Twt, V3(0, 0, zProbe - 10.0))
        var out = [(w: Double, off: Double)]()
        for e in vision {
            let Tcw = GMath.camFromWorld(poses[e.k]!)
            let (az, el) = azEl(Tcw: Tcw, Ttw: Ttw)
            if abs(sin(az)) < 0.8 || el > GMath.radians(50) { continue }
            let (w, h) = rgbSize(e.k)
            let Kk = K(e.k)
            let p0 = GMath.project(a0, Tcw, Kk), p1 = GMath.project(a1, Tcw, Kk)
            if p0.2 <= 10 || p1.2 <= 10 { continue }
            let u0 = p0.0, v0 = p0.1
            if !(0 <= u0 && u0 < Double(w) && 0 <= v0 && v0 < Double(h)) { continue }
            var dx = p1.0 - p0.0, dy = p1.1 - p0.1
            let l = max(GMath.norm2(dx, dy), 1e-6)
            dx /= l; dy /= l
            let px = -dy, py = dx
            let mmPx = Kk.0 / p0.2
            let reach = Int((searchMM + maxDiameterMM) * mmPx)
            var on = [Int]()
            for i in 0...(2 * reach) {
                let t = Double(i - reach)
                let x = GMath.roundInt(u0 + t * px), y = GMath.roundInt(v0 + t * py)
                if 0 <= x && x < w && 0 <= y && y < h && e.m.at(x, y) { on.append(i) }
            }
            guard !on.isEmpty else { continue }
            let gap = max(1, GMath.roundInt(gapMM * mmPx))
            var best: (w: Double, off: Double)?
            func close(_ a: Int, _ b: Int) {
                guard a != 0, b != 2 * reach else { return }          // 碰到搜索范围的边：不知道多宽
                let wid = Double(b - a + 1) / mmPx
                let off = 0.5 * Double(a - reach + b - reach) / mmPx
                guard thinMinMM <= wid, wid <= maxDiameterMM, abs(off) <= searchMM else { return }
                if best.map({ abs(off) < abs($0.off) }) ?? true { best = (wid, off) }
            }
            var s0 = on[0], prev = on[0]
            for i in on.dropFirst() {
                if i - prev > gap + 1 { close(s0, prev); s0 = i }
                prev = i
            }
            close(s0, prev)
            if let b = best { out.append(b) }
        }
        return out
    }

    /// _bridged_width_px：过 (u0, v0)、沿 (px, py) 的线上，跨过不超过 gap 个空像素连成的一段的长度；轴上那点不在掩码里时取 snap 以内最近的一段
    static func bridgedWidthPx(_ m: PackedMask, w: Int, h: Int, u0: Int, v0: Int, px: Double, py: Double, reach: Int, gap: Int, snap: Int) -> Int? {
        var on = [Int]()
        if reach >= 0 {
            for i in 0...(2 * reach) {
                let t = Double(i - reach)
                let x = GMath.roundInt(Double(u0) + t * px), y = GMath.roundInt(Double(v0) + t * py)
                if 0 <= x && x < w && 0 <= y && y < h && m.at(x, y) { on.append(i) }
            }
        }
        guard !on.isEmpty else { return nil }
        var best: (d: Int, len: Int)?
        var s0 = on[0], prev = on[0]
        func close(_ a: Int, _ b: Int) {
            let d = (a <= reach && b >= reach) ? 0 : min(abs(a - reach), abs(b - reach))
            if best.map({ d < $0.d }) ?? true { best = (d, b - a + 1) }
        }
        for i in on.dropFirst() {
            if i - prev > gap + 1 { close(s0, prev); s0 = i }
            prev = i
        }
        close(s0, prev)
        guard let b = best, b.d <= snap else { return nil }
        return b.len
    }

    /// _support_widths_at（with_bridged=True）：原来的宽度与跨过缺口量的宽度
    static func widthsAt(vision: [(k: Int, m: PackedMask)], Ttw: Mat4, Twt: Mat4, zProbe: Double, poses: [Mat4?],
                         K: (Int) -> (Double, Double, Double, Double), rgbSize: (Int) -> (Int, Int)) -> ([Double], [Double]) {
        let a0 = GMath.apply(Twt, V3(0, 0, zProbe)), a1 = GMath.apply(Twt, V3(0, 0, zProbe - 10.0))
        var out = [Double](), bridged = [Double]()
        for e in vision {
            let Tcw = GMath.camFromWorld(poses[e.k]!)
            let (az, el) = azEl(Tcw: Tcw, Ttw: Ttw)
            if abs(sin(az)) < 0.8 || el > GMath.radians(50) { continue }
            let (w, h) = rgbSize(e.k)
            let Kk = K(e.k)
            let p0 = GMath.project(a0, Tcw, Kk), p1 = GMath.project(a1, Tcw, Kk)
            if p0.2 <= 10 || p1.2 <= 10 { continue }
            let u0 = GMath.roundInt(p0.0), v0 = GMath.roundInt(p0.1)
            if !(0 <= u0 && u0 < w && 0 <= v0 && v0 < h) { continue }
            var dx = p1.0 - p0.0, dy = p1.1 - p0.1
            let l = max(GMath.norm2(dx, dy), 1e-6)
            dx /= l; dy /= l
            let px = -dy, py = dx
            let reach = GMath.truncInt(120.0 * Kk.0 / p0.2)
            let mmPx = Kk.0 / p0.2
            if let bw = bridgedWidthPx(e.m, w: w, h: h, u0: u0, v0: v0, px: px, py: py, reach: reach,
                                       gap: max(1, GMath.roundInt(gapMM * mmPx)), snap: GMath.roundInt(snapMM * mmPx)) {
                bridged.append(Double(bw) * p0.2 / Kk.0)
            }
            if !e.m.at(u0, v0) { continue }
            var span = 0
            for sgn in [1, -1] {
                var t = 0
                while t < reach {
                    let st = Double(sgn * t)
                    let x = GMath.roundInt(Double(u0) + st * px), y = GMath.roundInt(Double(v0) + st * py)
                    if !(0 <= x && x < w && 0 <= y && y < h) || !e.m.at(x, y) { break }
                    t += 1
                }
                span += t
            }
            out.append(Double(span) * p0.2 / Kk.0)
        }
        return (out, bridged)
    }
}
