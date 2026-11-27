import Foundation

// 桨高：由逐帧掩码搜索（移植清单第 15 项之 height_by_masks；2026-09-25，第二阶段第三批 C）。
// 对应 pipeline/propscan/tabletop.py 第 727–853 行（含 9-25 的"板模式只数 iPad 外形以内的点"）。
// 掩码由调用方给出（板模式是只用图案判据的板判据掩码，清单第 14 项；这里只做搜索）。
// 求掩码用的裁剪带（ring_w、hub_w）由 cropRing 给出，与原函数第 748–754 行相同。

public struct HeightByMasksResult {
    public enum Skip: String { case noMasks = "no_vision_masks", tooFewMasks = "too_few_masks", tooFewTopViews = "too_few_top_views",
                                    noFit = "no_fit", lineNeverInside = "line_never_inside_masks", fineEmpty = "fine_empty" }
    public var hMM: Double?
    public var centre: V3?
    public var dir: V3?
    public var skipped: Skip?
    public var coarse: [(h: Double, cover: Double)] = []
    public var fine: [(h: Double, cover: Double)] = []
    public var bestCover: Double?
    public var nMasks = 0
    public var nTopViews = 0
    public var screenOutlineOnly = false
    public var seconds = 0.0
}

public enum HeightByMasks {
    /// 原函数第 747–754 行：搜索用的桌面系、求掩码的裁剪带（世界点，上下两圈长圆形）与毂的位置。
    public static func cropRing(loc0: PropFit, n: V3, RNominal: Double?, h0: Double) -> (Ttw: Mat4, ringW: [V3], hubW: V3) {
        let R = RNominal ?? loc0.REstMM
        let c = loc0.centreWorld, d = loc0.spanDirWorld
        let Ttw = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (c.x, c.y, c.z), xHint: (d.x, d.y, d.z))
        let Twt = Ttw.inverse()
        let poly = GMath.capsulePolygon(R + 45.0, 0.18 * R + 55.0)
        var ring = [V3]()
        for z in [h0 - loc0.heightAboveTableMM - 70.0, h0 - loc0.heightAboveTableMM + 70.0] {
            for p in poly { ring.append(GMath.apply(Twt, V3(p.0, p.1, z))) }
        }
        let hub = GMath.apply(Twt, V3(0, 0, h0 - loc0.heightAboveTableMM))
        return (Ttw, ring, hub)
    }

    /// 搜索。masks 的顺序与原函数里 dict 的顺序相同（求掩码时的帧顺序）；outlineHalf 为 iPad 外形半尺寸（mm，板模式传，Vision 模式 nil）。
    /// poses[k]：这次输出时帧 k 的位姿（相机到世界，米）；K(k)：彩色内参；rgbSize(k)：彩色图尺寸。
    public static func search(masks: [(k: Int, m: PackedMask)], loc0: PropFit, n: V3, p0: V3, RNominal: Double?, h0: Double,
                              spanMargin: Double = 0.4, boardMode: Bool, outlineHalf: (Double, Double)?, threads: Int = 1,
                              poses: [Mat4?], K: (Int) -> (Double, Double, Double, Double), rgbSize: (Int) -> (Int, Int)) -> HeightByMasksResult {
        let t0 = DispatchTime.now().uptimeNanoseconds
        var res = HeightByMasksResult()
        func done(_ r: HeightByMasksResult) -> HeightByMasksResult {
            var r = r
            r.seconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
            return r
        }
        let R = RNominal ?? loc0.REstMM
        let c0 = loc0.centreWorld, d0 = loc0.spanDirWorld
        let Ttw = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (c0.x, c0.y, c0.z), xHint: (d0.x, d0.y, d0.z))
        res.nMasks = masks.count
        if masks.count < 8 { res.skipped = boardMode ? .tooFewMasks : .noMasks; return done(res) }
        var tops = [Int]()          // masks 里的序号
        for (i, e) in masks.enumerated() {
            if GMath.viewAngle(W: poses[e.k]!, Ttw: Ttw).el >= 55.0 { tops.append(i) }
        }
        res.nTopViews = tops.count
        if tops.count < 3 { res.skipped = .tooFewTopViews; return done(res) }
        // 俯视帧的采样点（m[::8, ::8] > 0，按行）：与高度无关，先取好
        var topPts = [[(Double, Double)]]()
        for i in tops {
            let e = masks[i]
            let (w, h) = rgbSize(e.k)
            // 整幅图 m[::8, ::8] 里为 1 的点（按行），只在裁剪范围里找；坐标是整幅像素（Python 的 us * 8.0）
            var pts = [(Double, Double)]()
            let va = (max(0, e.m.y0) + 7) / 8 * 8, vb = min(h, e.m.y0 + e.m.h)
            let ua = (max(0, e.m.x0) + 7) / 8 * 8, ub = min(w, e.m.x0 + e.m.w)
            var v = va
            while v < vb {
                var u = ua
                while u < ub {
                    if e.m.at(u, v) { pts.append((Double(u), Double(v))) }
                    u += 8
                }
                v += 8
            }
            topPts.append(pts)
        }
        let Wms = masks.map { GMath.mm(poses[$0.k]!) }
        let Tcws = Wms.map { $0.inverse() }
        // 各点视线方向 d 与 d @ n 与高度无关，先算好；每个高度只算 t = ((ph - o) @ n) / (d @ n) 与 o + t * d（与 _rays_to_plane 同样的运算）
        var topRays = [(d: [V3], dn: [Double], o: V3)]()
        for (j, i) in tops.enumerated() {
            let Kk = K(masks[i].k)
            let Wm = Wms[i]
            let ds = topPts[j].map { GMath.rot(Wm, V3(($0.0 - Kk.2) / Kk.0, ($0.1 - Kk.3) / Kk.1, 1.0)) }
            topRays.append((ds, ds.map { GMath.dot($0, n) }, V3(Wm[0, 3], Wm[1, 3], Wm[2, 3])))
        }

        func fit(_ hh: Double) -> (V3, V3)? {
            let ph = p0 + hh * n
            var cents = [V3](), dirs = [V3]()
            for (j, i) in tops.enumerated() {
                let pts = topPts[j]
                if pts.count < 50 { continue }
                _ = i
                let ry = topRays[j]
                let num = GMath.dot(ph - ry.o, n)
                var P = [V3]()
                P.reserveCapacity(pts.count)
                for q in 0..<pts.count { P.append(ry.o + (num / ry.dn[q]) * ry.d[q]) }
                let c = GMath.medianRows(P)
                P = P.filter { GMath.normRow($0 - c) <= 1.1 * R }
                if P.count < 50 { continue }
                let cm = GMath.meanRows(P)
                guard let vt0 = GMath.svdFirstRight(P.map { $0 - cm }) else { continue }
                var d = GMath.horizontalUnit(vt0, n: n, eps: 1e-9)
                if let d0 = dirs.first, GMath.dot(d, d0) < 0 { d = -d }
                cents.append(cm)
                dirs.append(d)
            }
            if cents.count < 3 { return nil }
            let c = GMath.medianRows(cents)
            var d = GMath.meanRows(dirs)
            d = d - GMath.dot(d, n) * n
            return (c, d / GMath.norm(d))
        }

        let xs = NP.linspace(-0.9 * R, -spanMargin * R, 20) + NP.linspace(spanMargin * R, 0.9 * R, 20)
        var outlineW: [V3]? = nil
        if boardMode, let (ox, oy) = outlineHalf {
            outlineW = [V3(-ox, -oy, 0), V3(ox, -oy, 0), V3(ox, oy, 0), V3(-ox, oy, 0)]
            res.screenOutlineOnly = true
        }

        func cover(_ c: V3, _ d: V3) -> Double {
            let line = xs.map { c + $0 * d }
            var covs = [Double]()
            for (i, e) in masks.enumerated() {
                let (w, h) = rgbSize(e.k)
                let Kk = K(e.k)
                var uv = [(Double, Double)]()
                uv.reserveCapacity(line.count)
                var behind = false
                for p in line {
                    let (u, v, z) = GMath.project(p, Tcws[i], Kk)
                    if z <= 10 { behind = true; break }
                    uv.append((u, v))
                }
                if behind { continue }
                var poly: [(Double, Double)]? = nil
                if let ow = outlineW {
                    var q = [(Double, Double)]()
                    var allFront = true
                    for p in ow {
                        let (u, v, z) = GMath.project(p, Tcws[i], Kk)
                        if !(z > 10) { allFront = false }
                        q.append((u, v))
                    }
                    if allFront { poly = q }
                }
                var nIn = 0, nHit = 0
                for (u, v) in uv {
                    let ui = GMath.roundInt(u), vi = GMath.roundInt(v)
                    if !(ui >= 0 && ui < w && vi >= 0 && vi < h) { continue }
                    if let q = poly, !GMath.insideConvex(u, v, q) { continue }
                    nIn += 1
                    if e.m.at(ui, vi) { nHit += 1 }
                }
                if nIn < 10 { continue }
                covs.append(Double(nHit) / Double(nIn))
            }
            return covs.count >= 8 ? NP.mean(covs) : -1.0
        }

        // 各候选高度互不相关；threads > 1 时并行算，结果按高度顺序排好，与逐个算相同
        func search(_ hs: [Double]) -> [(h: Double, cover: Double, c: V3, d: V3)] {
            var slots = [(h: Double, cover: Double, c: V3, d: V3)?](repeating: nil, count: hs.count)
            if threads > 1 && hs.count > 1 {
                let lock = NSLock()
                DispatchQueue.concurrentPerform(iterations: hs.count) { i in
                    guard let (c, d) = fit(hs[i]) else { return }
                    let r = (h: hs[i], cover: cover(c, d), c: c, d: d)
                    lock.lock(); slots[i] = r; lock.unlock()
                }
            } else {
                for (i, hh) in hs.enumerated() {
                    if let (c, d) = fit(hh) { slots[i] = (hh, cover(c, d), c, d) }
                }
            }
            return slots.compactMap { $0 }
        }

        let coarse = search(NP.arange(max(0.0, h0 - 60.0), h0 + 60.1, 4.0))
        res.coarse = coarse.map { ($0.h, $0.cover) }
        guard var best = coarse.first else { res.skipped = .noFit; return done(res) }
        for x in coarse.dropFirst() where x.cover > best.cover { best = x }
        if best.cover < 0.3 { res.skipped = .lineNeverInside; res.bestCover = best.cover; return done(res) }
        let fine = search(NP.arange(best.h - 3.0, best.h + 3.1, 1.0))
        res.fine = fine.map { ($0.h, $0.cover) }
        guard var bf = fine.first else { res.skipped = .fineEmpty; return done(res) }
        for x in fine.dropFirst() where x.cover > bf.cover { bf = x }
        res.hMM = bf.h
        res.centre = bf.c
        res.dir = bf.d
        res.bestCover = bf.cover
        return done(res)
    }
}
