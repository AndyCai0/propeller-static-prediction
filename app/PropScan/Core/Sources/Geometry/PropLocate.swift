import Foundation

// 找桨：取点之后的部分（移植清单第 13 项的后半与第 15 项的 fit_from_picks；2026-09-25，第二阶段第三批 C）。
// 对应 pipeline/propscan/tabletop.py 的 prop_picks（_split 之后：连通块、筛选、最小外接矩形两端）、picks_at_height、
// fit_from_picks、_locate_prop_once、locate_prop。参数与门槛照搬。
// 位姿 W 为相机到（板）世界，OpenCV 轴，平移米（与 Python 的 fr.pose_arkit 相同，板位姿补帧之后的值）。

/// 一帧的取点：两端像素坐标（整幅 4K，Python 里是 float32）。
public struct PropPick: Equatable {
    public var k: Int
    public var e1: (Float, Float)
    public var e2: (Float, Float)
    public init(k: Int, e1: (Float, Float), e2: (Float, Float)) { self.k = k; self.e1 = e1; self.e2 = e2 }
    public static func == (a: PropPick, b: PropPick) -> Bool { a.k == b.k && a.e1 == b.e1 && a.e2 == b.e2 }
}

/// 找桨的结果（locate_prop 返回的 dict）
public struct PropFit: Equatable {
    public var centreWorld: V3
    public var spanDirWorld: V3
    public var REstMM: Double
    public var nFrames: Int
    public var heightAboveTableMM: Double
    public var centreSpreadMM: Double
    public var method: String
    public var picks: [PropPick] = []            // 这一次用的各帧两端（2026-10-10 任务 J：定高之后 extentFromPicks 重求半径与桨心）
    public init(centreWorld: V3, spanDirWorld: V3, REstMM: Double, nFrames: Int, heightAboveTableMM: Double, centreSpreadMM: Double, method: String) {
        self.centreWorld = centreWorld; self.spanDirWorld = spanDirWorld; self.REstMM = REstMM; self.nFrames = nFrames
        self.heightAboveTableMM = heightAboveTableMM; self.centreSpreadMM = centreSpreadMM; self.method = method
    }
}

public enum PropLocate {
    public static let pickMinLenRBoard = 1.0      // PICK_MIN_LEN_R_BOARD
    public static let pickScale = 0.25            // 找位置用四分之一分辨率

    // ------------------------------------------------------------ prop_picks：_split 之前与之后

    /// 搜索范围（prop_picks 第 583–591 行）：table_frame(n, centre_guess) 上半径 search_radius_mm 的 90 点圆投到画面，
    /// 四分之一分辨率、np.round 取整的多边形（只取在相机前面的点）；不足 3 点返回 nil（整幅都算范围）。
    /// 另给 _block_px 用的各点深度（mm，全部 90 点，含相机后面的）。
    public static func searchPolygon(W: Mat4, K: (Double, Double, Double, Double), n: V3, centreGuess: V3,
                                     searchRadiusMM: Double = 400.0) -> (poly: [Int32]?, z: [Double]) {
        let Ttw = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (centreGuess.x, centreGuess.y, centreGuess.z))
        let Twt = Ttw.inverse()
        let th = NP.linspace(0, 2 * Double.pi, 90, endpoint: false)
        let Tcw = GMath.camFromWorld(W)
        var pts = [Int32]()
        var zs = [Double]()
        for t in th {
            let p = V3(searchRadiusMM * cos(t), searchRadiusMM * sin(t), 0.0)
            let pw = GMath.apply(Twt, p)
            let (u, v, z) = GMath.project(pw, Tcw, K)
            zs.append(z)
            if z > 10 {
                pts.append(Int32(GMath.roundInt(u * pickScale)))
                pts.append(Int32(GMath.roundInt(v * pickScale)))
            }
        }
        return (pts.count >= 6 ? pts : nil, zs)
    }

    /// _block_px(K, z, scale)：LOCAL_BLOCK_MM（40 mm）在这一帧里相当于多少像素；没有深度大于 10 的点时 nil。
    public static func blockPx(fx: Double, z: [Double], scale: Double = pickScale) -> Int? {
        let zf = z.filter { $0 > 10 }
        if zf.isEmpty { return nil }
        let v = (40.0 * fx * scale / NP.median(zf)).rounded(.toNearestOrEven)
        return Int(min(max(v, 8), 400))
    }

    /// _split 之后：在四分之一分辨率的掩码里挑出像桨的一块，返回两端（整幅像素，float32，已除以 0.25）。
    public static func pickEndpoints(mask: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int) -> (e1: (Float, Float), e2: (Float, Float), area: Int)? {
        var r = PSPropPick()
        guard ps_prop_pick_select(mask, Int32(width), Int32(height), Int32(stride), &r) == 1, r.found == 1 else { return nil }
        let s = Float(pickScale)
        return ((r.e1x / s, r.e1y / s), (r.e2x / s, r.e2y / s), Int(r.area))
    }

    // ------------------------------------------------------------ picks_at_height、fit_from_picks

    public struct Ends {
        public var a: [V3]
        public var b: [V3]
        public var nShort: Int
        public var spread: Double
    }

    /// picks_at_height：把各帧两端投到离桌面 hh 的平面上，按长度与中心筛。poses[k] 为这帧当前位姿，K[k] 为彩色内参。
    public static func picksAtHeight(_ picks: [PropPick], poses: [Mat4?], K: [(Double, Double, Double, Double)], n: V3, p0: V3,
                                     RNominal: Double?, hh: Double, boardMethod: Bool) -> Ends {
        let ph = p0 + hh * n
        var ea = [V3](), eb = [V3]()
        ea.reserveCapacity(picks.count); eb.reserveCapacity(picks.count)
        for p in picks {
            let Wm = GMath.mm(poses[p.k]!)
            ea.append(GMath.rayToPlaneMM(Double(p.e1.0), Double(p.e1.1), Wm: Wm, K: K[p.k], n: n, p0: ph))
            eb.append(GMath.rayToPlaneMM(Double(p.e2.0), Double(p.e2.1), Wm: Wm, K: K[p.k], n: n, p0: ph))
        }
        let length = zip(ea, eb).map { GMath.normRow($0.0 - $0.1) }
        var keep = [Bool]()
        if let R = RNominal {
            let lo = (boardMethod ? pickMinLenRBoard : 1.5) * R
            keep = length.map { $0 >= lo && $0 <= 2.5 * R }
        } else {
            let thr = 0.8 * NP.percentile(length, 90)
            keep = length.map { $0 >= thr }
        }
        let nShort = keep.filter { !$0 }.count
        var ka = [V3](), kb = [V3](), kl = [Double]()
        for i in 0..<picks.count where keep[i] { ka.append(ea[i]); kb.append(eb[i]); kl.append(length[i]) }
        if ka.isEmpty { return Ends(a: [], b: [], nShort: nShort, spread: .infinity) }
        let mid = zip(ka, kb).map { 0.5 * ($0.0 + $0.1) }
        let med = GMath.medianRows(mid)
        let dist = mid.map { GMath.normRow($0 - med) }
        var na = [V3](), nb = [V3](), nl = [Double](), nd = [Double]()
        for i in 0..<ka.count where dist[i] <= 40.0 { na.append(ka[i]); nb.append(kb[i]); nl.append(kl[i]); nd.append(dist[i]) }
        if na.isEmpty { return Ends(a: [], b: [], nShort: nShort, spread: .infinity) }
        let mln = NP.median(nl)
        let spread = NP.median(nd) + NP.median(nl.map { abs($0 - mln) })
        return Ends(a: na, b: nb, nShort: nShort, spread: spread)
    }

    /// fit_from_picks：按给定高度由各帧两端定桨心、展向与半径；留下的帧不到 6 帧时 nil。
    public static func fitFromPicks(_ picks: [PropPick], poses: [Mat4?], K: [(Double, Double, Double, Double)], n: V3, p0: V3,
                                    RNominal: Double?, h: Double, boardMethod: Bool) -> PropFit? {
        let e = picksAtHeight(picks, poses: poses, K: K, n: n, p0: p0, RNominal: RNominal, hh: h, boardMethod: boardMethod)
        if e.a.count < 6 { return nil }
        let C = GMath.medianRows(zip(e.a, e.b).map { 0.5 * ($0.0 + $0.1) })
        var E = [V3]()
        E.reserveCapacity(2 * e.a.count)
        for i in 0..<e.a.count { E.append(e.a[i] - C); E.append(e.b[i] - C) }        // ends.reshape(-1, 3)：每帧两端相邻
        let m = GMath.meanRows(E)
        guard let vt0 = GMath.svdFirstRight(E.map { $0 - m }) else { return nil }
        let d = GMath.horizontalUnit(vt0, n: n)
        let R = NP.median(E.map { abs(GMath.dot($0, d)) })
        return PropFit(centreWorld: C, spanDirWorld: d, REstMM: R, nFrames: e.a.count, heightAboveTableMM: h, centreSpreadMM: e.spread,
                            method: "")
    }

    /// _locate_prop_once（取点之后）：高度固定、按一致性搜索或为 0，再 fit_from_picks。取点不到 6 帧时 nil。
    public static func locateOnce(_ picks: [PropPick], poses: [Mat4?], K: [(Double, Double, Double, Double)], n: V3, p0: V3,
                                  RNominal: Double?, searchHeight: Bool, fixedHeightMM: Double?, boardMethod: Bool) -> PropFit? {
        if picks.count < 6 { return nil }
        var hBest = 0.0
        if let f = fixedHeightMM {
            hBest = f
        } else if searchHeight {
            func bestOf(_ hs: [Double]) -> Double {
                let res = hs.map { (hh: $0, e: picksAtHeight(picks, poses: poses, K: K, n: n, p0: p0, RNominal: RNominal, hh: $0, boardMethod: boardMethod)) }
                let nMax = res.map { $0.e.a.count }.max() ?? 0
                let ok = res.filter { Double($0.e.a.count) >= max(6.0, 0.8 * Double(nMax)) }
                guard var best = ok.first else { return 0.0 }
                for r in ok.dropFirst() where r.e.spread < best.e.spread { best = r }
                return best.hh
            }
            let hc = bestOf(NP.arange(0.0, 300.1, 5.0))
            let hf = bestOf(NP.arange(max(0.0, hc - 5.0), hc + 5.1, 1.0))
            hBest = hf >= 20.0 ? hf : 0.0
        }
        guard var fit = fitFromPicks(picks, poses: poses, K: K, n: n, p0: p0, RNominal: RNominal, h: hBest, boardMethod: boardMethod) else { return nil }
        fit.picks = picks
        return fit
    }

    /// extent_from_picks 的结果（2026-10-10 任务 J）
    public struct Extent: Equatable {
        public var centreWorld: V3
        public var REstMM: Double
        public var extentAMM: Double
        public var extentBMM: Double
        public var shiftMM: Double
        public var nEnds: (Int, Int)
        public var nFramesOnLine: Int
        public var nFrames: Int
        public static func == (a: Extent, b: Extent) -> Bool {
            a.centreWorld == b.centreWorld && a.REstMM == b.REstMM && a.extentAMM == b.extentAMM && a.extentBMM == b.extentBMM
                && a.shiftMM == b.shiftMM && a.nEnds == b.nEnds && a.nFramesOnLine == b.nFramesOnLine && a.nFrames == b.nFrames
        }
    }
    public static let extentLineTolMM = 40.0      // EXTENT_LINE_TOL_MM
    public static let extentRank = 2              // EXTENT_RANK

    /// extent_from_picks（tabletop.py，2026-10-10 任务 J）：高度已知（按掩码定高之后）时，由找位置各帧两端求两叶各伸到多远，
    /// 进而求桨心沿展向的位置和半径；不用标称半径。为什么：找位置只看 iPad 外形以内，桨垫高时叶尖沿视线落在外形以外，
    /// 各帧选中的块大多在外形边上断开，fit_from_picks 按"两端到中心距离的中位数"求的半径偏短三成（00:34：100 mm，标称 139.7）。
    /// 断开的一端只会比叶尖近，所以每侧取第 rank 远的端点（第 2 远：至少两帧看到桨叶伸到这么远，单独一帧的杂点不作数）。
    /// 只用两端都在展向线两侧 lineTol 以内的块。中心横向位置与展向沿用传入的，只沿展向挪到两侧伸出距离的中点。某一侧没有端点时 nil。
    public static func extentFromPicks(_ picks: [PropPick], poses: [Mat4?], K: [(Double, Double, Double, Double)], n: V3, p0: V3,
                                       h: Double, centre: V3, dir: V3, lineTol: Double = extentLineTolMM, rank: Int = extentRank) -> Extent? {
        if picks.isEmpty { return nil }
        let ph = p0 + h * n
        let d = GMath.horizontalUnit(dir, n: n)
        let q = V3(n.y * d.z - n.z * d.y, n.z * d.x - n.x * d.z, n.x * d.y - n.y * d.x)      // n × d
        var sPos = [Double](), sNeg = [Double]()
        var onLine = 0
        for p in picks {
            guard let W = poses[p.k] else { continue }
            let Wm = GMath.mm(W)
            let e1 = GMath.rayToPlaneMM(Double(p.e1.0), Double(p.e1.1), Wm: Wm, K: K[p.k], n: n, p0: ph) - centre
            let e2 = GMath.rayToPlaneMM(Double(p.e2.0), Double(p.e2.1), Wm: Wm, K: K[p.k], n: n, p0: ph) - centre
            if abs(GMath.dot(e1, q)) > lineTol || abs(GMath.dot(e2, q)) > lineTol { continue }
            onLine += 1
            for s in [GMath.dot(e1, d), GMath.dot(e2, d)] {
                if s > 0 { sPos.append(s) } else if s < 0 { sNeg.append(-s) }
            }
        }
        if sPos.isEmpty || sNeg.isEmpty { return nil }
        let a = sPos.sorted(by: >), b = sNeg.sorted(by: >)
        let extA = a[min(rank, a.count) - 1], extB = b[min(rank, b.count) - 1]
        let shift = 0.5 * (extA - extB)
        return Extent(centreWorld: centre + shift * d, REstMM: 0.5 * (extA + extB), extentAMM: extA, extentBMM: extB, shiftMM: shift,
                      nEnds: (a.count, b.count), nFramesOnLine: onLine, nFrames: picks.count)
    }

    /// locate_prop：各判据各找一遍，取找到帧数多的一次。picksFor(method) 给出该判据下各帧的取点（按帧下标顺序、没找到的帧不列）。
    public static func locate(methods: [String], picksFor: (String) -> [PropPick], poses: [Mat4?], K: [(Double, Double, Double, Double)],
                              n: V3, p0: V3, RNominal: Double?, searchHeight: Bool, fixedHeightMM: Double?) -> PropFit? {
        var best: PropFit? = nil
        for m in methods {
            let picks = picksFor(m)
            if var loc = locateOnce(picks, poses: poses, K: K, n: n, p0: p0, RNominal: RNominal, searchHeight: searchHeight,
                                    fixedHeightMM: fixedHeightMM, boardMethod: m == "board") {
                if best == nil || loc.nFrames > best!.nFrames {
                    loc.method = m
                    best = loc
                }
            }
        }
        return best
    }
}
