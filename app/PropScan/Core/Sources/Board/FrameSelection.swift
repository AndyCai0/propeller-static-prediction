import Foundation

// 关注点、视角、选帧与覆盖（移植清单第 8 项；2026-09-25，第二阶段第二批）。
// 对应 pipeline/propscan/tabletop.py 的 attention_point、table_frame、view_angles、select_frames、prop_box_corners、
// coverage_report，与 incremental_reconstruct.py output() 里找桨用帧的挑法（第 740–750 行）。参数与门槛照搬。
// poses 为相机到（板）世界，OpenCV 轴，平移米；下标 k 与帧的到达顺序相同。
// numpy 的矩阵乘、点积、求解走 BLAS / LAPACK，这里按普通顺序算，末位可能不同；只在正好落在分格边界上时才会改变选帧。

public enum FrameSelection {
    /// table_frame：T_table_from_world，原点 origin，z = n，x 取 x_hint 在桌面上的投影。
    public static func tableFrame(n: (Double, Double, Double), origin: (Double, Double, Double), xHint: (Double, Double, Double)? = nil) -> Mat4 {
        let nn = (n.0 * n.0 + n.1 * n.1 + n.2 * n.2).squareRoot()
        let z = (n.0 / nn, n.1 / nn, n.2 / nn)
        var x = xHint ?? (1.0, 0.0, 0.0)
        let xz = x.0 * z.0 + x.1 * z.1 + x.2 * z.2
        x = (x.0 - xz * z.0, x.1 - xz * z.1, x.2 - xz * z.2)
        if (x.0 * x.0 + x.1 * x.1 + x.2 * x.2).squareRoot() < 1e-6 {
            x = (0.0 - z.2 * z.0, 0.0 - z.2 * z.1, 1.0 - z.2 * z.2)
        }
        let xn = (x.0 * x.0 + x.1 * x.1 + x.2 * x.2).squareRoot()
        x = (x.0 / xn, x.1 / xn, x.2 / xn)
        let y = (z.1 * x.2 - z.2 * x.1, z.2 * x.0 - z.0 * x.2, z.0 * x.1 - z.1 * x.0)
        let R = [x.0, x.1, x.2, y.0, y.1, y.2, z.0, z.1, z.2]
        var T = Mat4.identity
        for r in 0..<3 {
            for c in 0..<3 { T[r, c] = R[r * 3 + c] }
            T[r, 3] = -(R[r * 3] * origin.0 + R[r * 3 + 1] * origin.1 + R[r * 3 + 2] * origin.2)
        }
        return T
    }

    /// attention_point：各帧光轴最接近的点，再投到桌面（法向 n、过 p0）上。
    public static func attentionPoint(poses: [Mat4?], idx: [Int], n: (Double, Double, Double), p0: (Double, Double, Double)) -> (Double, Double, Double)? {
        var A = [Double](repeating: 0, count: 9)
        var b = [0.0, 0.0, 0.0]
        for k in idx {
            guard let W = poses[k] else { continue }
            let o = [W[0, 3] * 1000.0, W[1, 3] * 1000.0, W[2, 3] * 1000.0]
            let d = [W[0, 2], W[1, 2], W[2, 2]]
            var M = [Double](repeating: 0, count: 9)
            for r in 0..<3 { for c in 0..<3 { M[r * 3 + c] = (r == c ? 1.0 : 0.0) - d[r] * d[c] } }
            for i in 0..<9 { A[i] += M[i] }
            for r in 0..<3 { b[r] += M[r * 3] * o[0] + M[r * 3 + 1] * o[1] + M[r * 3 + 2] * o[2] }
        }
        guard let x = Mat3Math.solve(A, b) else { return nil }
        let s = (x[0] - p0.0) * n.0 + (x[1] - p0.1) * n.1 + (x[2] - p0.2) * n.2
        return (x[0] - s * n.0, x[1] - s * n.1, x[2] - s * n.2)
    }

    public struct ViewAngle: Equatable {
        public var az: Double       // 度
        public var el: Double       // 度
        public var dist: Double     // mm
    }

    /// view_angles：相机相对 T_tw 原点的方位角、仰角（度）与距离（mm）。
    public static func viewAngles(poses: [Mat4?], ks: [Int], T_tw: Mat4) -> [ViewAngle] {
        ks.map { k in
            let W = poses[k]!
            let cw = (W[0, 3] * 1000.0, W[1, 3] * 1000.0, W[2, 3] * 1000.0)
            let ct = T_tw.apply(cw.0, cw.1, cw.2)
            let az = PY.degrees(atan2(ct.1, ct.0))
            let el = PY.degrees(atan2(ct.2, PY.hypot(ct.0, ct.1)))
            return ViewAngle(az: az, el: el, dist: (ct.0 * ct.0 + ct.1 * ct.1 + ct.2 * ct.2).squareRoot())
        }
    }

    public struct SelectInfo: Equatable {
        public var nTracked: Int
        public var nSelected: Int
        public var blurLimitPx: Double
        public var blurMedianAll: Double
        public var blurMedianSelected: Double?
        public var elevationRange: (Double, Double)?
        public var azimuthCoverageDeg: Int
        public var azimuthCoverageBelow45Deg: Int
        public var distanceMedianMM: Double?
        public static func == (a: SelectInfo, b: SelectInfo) -> Bool {
            a.nTracked == b.nTracked && a.nSelected == b.nSelected && a.blurLimitPx == b.blurLimitPx && a.blurMedianAll == b.blurMedianAll
                && a.blurMedianSelected == b.blurMedianSelected && a.elevationRange?.0 == b.elevationRange?.0
                && a.elevationRange?.1 == b.elevationRange?.1 && a.azimuthCoverageDeg == b.azimuthCoverageDeg
                && a.azimuthCoverageBelow45Deg == b.azimuthCoverageBelow45Deg && a.distanceMedianMM == b.distanceMedianMM
        }
    }

    /// select_frames：按"方位 × 仰角"分格，每格取运动模糊最小的一帧。angles 给出时不再自己算视角（回放核对用）。
    public static func selectFrames(poses: [Mat4?], ok: [Int], blur: [Double], T_tw: Mat4, maxFrames: Int = 120, maxBlurPx: Double = 8.0,
                                    relaxBlurPx: Double = 16.0, minFrames: Int = 60, azBin: Double = 10.0, elBin: Double = 8.0,
                                    angles: [ViewAngle]? = nil) -> ([Int], SelectInfo) {
        let ang = angles ?? viewAngles(poses: poses, ks: ok, T_tw: T_tw)
        struct Key: Hashable { let a: Int; let e: Int }
        func pick(_ limit: Double) -> [Int] {
            var cells: [Key: Int] = [:]
            for (i, k) in ok.enumerated() {
                if blur[k] > limit { continue }
                let key = Key(a: Int((ang[i].az / azBin).rounded(.down)), e: Int((ang[i].el / elBin).rounded(.down)))
                if let c = cells[key] {
                    if blur[k] < blur[c] { cells[key] = k }
                } else {
                    cells[key] = k
                }
            }
            return cells.values.sorted()
        }
        var chosen = pick(maxBlurPx)
        var limit = maxBlurPx
        if chosen.count < minFrames {
            chosen = pick(relaxBlurPx)
            limit = relaxBlurPx
        }
        if chosen.count > maxFrames {
            chosen = stableSorted(chosen) { blur[$0] < blur[$1] }.prefix(maxFrames).sorted()
        }
        let a = viewAngles(poses: poses, ks: chosen, T_tw: T_tw)
        let azCover = Set(a.map { Int(($0.az / 30.0).rounded(.down)) }).count * 30
        let lowAz = Set(a.filter { $0.el < 45.0 }.map { Int(($0.az / 30.0).rounded(.down)) }).count * 30
        let info = SelectInfo(nTracked: ok.count, nSelected: chosen.count, blurLimitPx: limit,
                              blurMedianAll: NP.median(ok.map { blur[$0] }),
                              blurMedianSelected: chosen.isEmpty ? nil : NP.median(chosen.map { blur[$0] }),
                              elevationRange: a.isEmpty ? nil : (a.map { $0.el }.min()!, a.map { $0.el }.max()!),
                              azimuthCoverageDeg: azCover, azimuthCoverageBelow45Deg: lowAz,
                              distanceMedianMM: a.isEmpty ? nil : NP.median(a.map { $0.dist }))
        return (chosen, info)
    }

    /// Python sorted(..., key=...) 的稳定排序。
    public static func stableSorted<T>(_ a: [T], by less: (T, T) -> Bool) -> [T] {
        a.enumerated().sorted { x, y in
            if less(x.element, y.element) { return true }
            if less(y.element, x.element) { return false }
            return x.offset < y.offset
        }.map { $0.element }
    }

    /// COVERAGE_BANDS：名字、仰角下限、上限、方位格数、提示仰角（与 CaptureGuide.swift 的 CoverageGrid 相同）。
    public static let coverageBands: [(String, Double, Double, Int, Int)] = [("低圈", 12.0, 35.0, 24, 25), ("中圈", 35.0, 58.0, 24, 45),
                                                                            ("高圈", 58.0, 90.01, 12, 70), ("平视圈", -12.0, 12.0, 24, 0)]
    public static let coverageLevelBand = 3
    public static let coverageMinFrames = 3

    public struct CoverageBand: Equatable {
        public var name: String
        public var coveredDeg: Int
        public var missingRangesDeg: [[Int]]
        public var counts: [Int]
        public var required: Bool
    }

    public struct Coverage: Equatable {
        public var nFramesCounted: Int
        public var raised: Bool
        public var bands: [CoverageBand]
    }

    /// coverage_report：按手机端规则统计各圈已覆盖的方位。maxBlurPx 为 nil 时不按模糊筛。
    public static func coverageReport(poses: [Mat4?], meta: [FrameMeta], ok: [Int], blur: [Double], T_tw: Mat4, R_mm: Double,
                                      maxBlurPx: Double? = 5.0, minSpacingMM: Double = 5.0, raised: Bool = false) -> Coverage {
        let elMin = raised ? coverageBands[coverageLevelBand].1 : coverageBands[0].1
        let T_wt = T_tw.inverse()
        let hl = 1.04 * R_mm, hw = 0.14 * R_mm + 6.0, hh = 35.0
        var box = [(Double, Double, Double)]()
        for z in [0.0, hh] { for (a, b) in [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)] { box.append((a * hl, b * hw, z)) } }
        let cornersW = box.map { T_wt.apply($0.0, $0.1, $0.2) }
        var counts = coverageBands.map { [Int](repeating: 0, count: $0.3) }
        let ang = viewAngles(poses: poses, ks: ok, T_tw: T_tw)
        var last: (Double, Double, Double)? = nil
        var nUsed = 0
        for (i, k) in ok.enumerated() {
            let m = meta[k]
            if let mb = maxBlurPx, !(blur[k] <= mb) { continue }
            let (w, h) = m.rgbSize
            if ang[i].dist > 5.0 * R_mm * m.K.0 / Double(w) { continue }
            // _project(corners_w, cam_from_world(fr), K)
            var W = poses[k]!
            W[0, 3] *= 1000.0; W[1, 3] *= 1000.0; W[2, 3] *= 1000.0
            let T_cw = W.inverse()
            let mg = 0.01 * Double(w)
            var outside = false
            for p in cornersW {
                let c = T_cw.apply(p.0, p.1, p.2)
                let u = m.K.0 * c.0 / c.2 + m.K.2, v = m.K.1 * c.1 / c.2 + m.K.3
                if c.2 <= 10 || u < mg || u > Double(w) - 1 - mg || v < mg || v > Double(h) - 1 - mg { outside = true }
            }
            if outside { continue }
            let cw = (poses[k]![0, 3] * 1000.0, poses[k]![1, 3] * 1000.0, poses[k]![2, 3] * 1000.0)
            if let l = last {
                let dx = cw.0 - l.0, dy = cw.1 - l.1, dz = cw.2 - l.2
                if (dx * dx + dy * dy + dz * dz).squareRoot() < minSpacingMM { continue }
            }
            last = cw
            if ang[i].el < elMin { continue }
            for (b, band) in coverageBands.enumerated() where band.1 <= ang[i].el && ang[i].el < band.2 {
                let nsec = band.3
                // int((az % 360.0) / (360.0 / nsec))：Python 的 % 结果与除数同号
                var am = fmod(ang[i].az, 360.0)
                if am < 0 { am += 360.0 }
                counts[b][min(nsec - 1, Int(am / (360.0 / Double(nsec))))] += 1
                nUsed += 1
            }
        }
        var bands = [CoverageBand]()
        for (b, band) in coverageBands.enumerated() {
            let nsec = band.3
            let step = 360 / nsec
            let miss = counts[b].map { $0 < coverageMinFrames }
            var ranges = [[Int]]()
            if miss.allSatisfy({ $0 }) {
                ranges = [[0, 360]]
            } else if miss.contains(true) {
                let start = (0..<nsec).first { miss[$0] && !miss[($0 - 1 + nsec) % nsec] }!
                var i = 0
                while i < nsec {
                    let s = (start + i) % nsec
                    if miss[s] {
                        var ln = 0
                        while ln < nsec && miss[(s + ln) % nsec] { ln += 1 }
                        let e = ((s + ln) % nsec) * step
                        ranges.append([s * step, e == 0 ? 360 : e])
                        i += ln
                    } else {
                        i += 1
                    }
                }
            }
            bands.append(CoverageBand(name: band.0, coveredDeg: miss.filter { !$0 }.count * step, missingRangesDeg: ranges,
                                      counts: counts[b], required: raised || b != coverageLevelBand))
        }
        return Coverage(nFramesCounted: nUsed, raised: raised, bands: bands)
    }

    /// incremental_reconstruct.py output() 第 740–750 行：找桨用的帧。先按运动模糊取最清楚的 max(60, n/3) 帧，
    /// 其中仰角不低于 30° 的有 20 帧以上时只留这些，再按下标排序后每隔 len/40 取一帧。centreT 为 table_frame(n, 关注点)。
    public static func locateFrames(poses: [Mat4?], ok: [Int], blur: [Double], centreT: Mat4) -> (sharpFirst: [Int], angles: [ViewAngle], locIdx: [Int]) {
        var sharp = Array(stableSorted(ok) { blur[$0] < blur[$1] }.prefix(max(60, ok.count / 3)))
        let ang0 = viewAngles(poses: poses, ks: sharp, T_tw: centreT)
        let high = zip(sharp, ang0).filter { $0.1.el >= 30.0 }.map { $0.0 }
        if high.count >= 20 { sharp = high }
        let s = sharp.sorted()
        let step = max(1, sharp.count / 40)
        let loc = stride(from: 0, to: s.count, by: step).map { s[$0] }
        return (sharp, ang0, loc)
    }
}
