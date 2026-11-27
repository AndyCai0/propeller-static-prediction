import Foundation

// 标记板：几何、逐帧检测、向内偏差、PnP（移植清单第 3、4、5 项；2026-09-25，第二阶段第二批）。
// 对应 pipeline/propscan/board.py 的 grid_board_corners、INWARD 与 BoardPoseEstimator（detect、marker_inset、solve）。
// OpenCV 调用经 PSOpenCV.h（Objective-C++ 外壳）；其余算术照 numpy 的写法。
// numpy.linalg.inv（3×3 单应的逆）走 OpenBLAS / LAPACK，求和顺序无法照搬，这里用列主元 LU，末位可能不同。

/// meta.json 的 board 字段（type = aruco_grid）。
public struct ArucoGridBoard: Equatable {
    public var cols: Int
    public var rows: Int
    public var markerMM: Double
    public var gapMM: Double
    public var dictName: String

    public init(cols: Int, rows: Int, markerMM: Double, gapMM: Double, dictName: String = "DICT_4X4_50") {
        self.cols = cols; self.rows = rows; self.markerMM = markerMM; self.gapMM = gapMM; self.dictName = dictName
    }

    /// 从 meta.json 的 board 字典读。类型不是 aruco_grid 时返回 nil。
    public init?(json: [String: Any]) {
        guard (json["type"] as? String) == "aruco_grid",
              let c = (json["cols"] as? NSNumber)?.intValue, let r = (json["rows"] as? NSNumber)?.intValue,
              let m = (json["marker_mm"] as? NSNumber)?.doubleValue, let g = (json["gap_mm"] as? NSNumber)?.doubleValue else { return nil }
        self.init(cols: c, rows: r, markerMM: m, gapMM: g, dictName: (json["dict"] as? String) ?? "DICT_4X4_50")
    }

    /// cv::aruco::PredefinedDictionaryType 的值。
    public var dictionaryID: Int32? {
        let names = ["DICT_4X4_50", "DICT_4X4_100", "DICT_4X4_250", "DICT_4X4_1000", "DICT_5X5_50", "DICT_5X5_100", "DICT_5X5_250",
                     "DICT_5X5_1000", "DICT_6X6_50", "DICT_6X6_100", "DICT_6X6_250", "DICT_6X6_1000", "DICT_7X7_50", "DICT_7X7_100",
                     "DICT_7X7_250", "DICT_7X7_1000", "DICT_ARUCO_ORIGINAL"]
        return names.firstIndex(of: dictName).map { Int32($0) }
    }

    /// board.py grid_board_corners：编号 → 四角（左上、右上、右下、左下）的板坐标（mm，z = 0）。
    public func nominalCorners() -> [Int: [(Double, Double)]] {
        let pitch = markerMM + gapMM
        var out: [Int: [(Double, Double)]] = [:]
        for r in 0..<rows {
            for c in 0..<cols {
                let cx = (Double(c) - Double(cols - 1) / 2.0) * pitch
                let cy = (Double(rows - 1) / 2.0 - Double(r)) * pitch
                let h = markerMM / 2.0
                out[r * cols + c] = [(cx - h, cy + h), (cx + h, cy + h), (cx + h, cy - h), (cx - h, cy - h)]
            }
        }
        return out
    }
}

/// board.py INWARD：四角指向标记中心的方向。
public let boardInward: [(Double, Double)] = [(1.0, -1.0), (-1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)]

/// 一帧检出的、属于这块板的标记（顺序与 OpenCV 输出相同）。corners 每个标记 8 个数：四角的 x y（float32 转成的 Double）。
public struct BoardDetection: Equatable {
    public var ids: [Int]
    public var corners: [Double]
    public init(ids: [Int] = [], corners: [Double] = []) { self.ids = ids; self.corners = corners }
    public var count: Int { ids.count }
}

/// 一次 PnP 的结果：T_cam_from_board（mm）与重投影 RMS（像素）。
public struct BoardPnP: Equatable {
    public var T: Mat4
    public var rms: Double
}

/// board.py BoardPoseEstimator：检测器、名义四角、当前的向内偏差。不是线程安全的，只在一个串行队列上用。
public final class BoardPoseEstimator {
    public let board: ArucoGridBoard
    public let minMarkers: Int
    public private(set) var insetMM: Double = 0
    public let nominal: [Int: [(Double, Double)]]
    /// set_inset 之后的物方四角：(名义 + 偏移) 按 numpy 的 astype(np.float32) 取成 float32 再转回 Double（board.py 第 88 行）。
    public private(set) var objectPoints: [Int: [Double]] = [:]
    private let detector: OpaquePointer

    public init?(board: ArucoGridBoard, minMarkers: Int = 4) {
        guard let dict = board.dictionaryID,
              let d = ps_aruco_create(dict, 1 /* CORNER_REFINE_SUBPIX */, 5) else { return nil }
        self.board = board
        self.minMarkers = minMarkers
        self.nominal = board.nominalCorners()
        self.detector = d
        setInset(0)
    }

    deinit { ps_aruco_destroy(detector) }

    public func setInset(_ mm: Double) {
        insetMM = mm
        objectPoints = nominal.mapValues { c in
            var o = [Double]()
            o.reserveCapacity(12)
            for j in 0..<4 {
                o.append(Double(Float(c[j].0 + boardInward[j].0 * mm)))
                o.append(Double(Float(c[j].1 + boardInward[j].1 * mm)))
                o.append(Double(Float(0.0)))
            }
            return o
        }
    }

    /// detect：灰度图 → 属于这块板的标记。
    public func detect(gray: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int) -> BoardDetection {
        let maxN = 1024
        var ids = [Int32](repeating: 0, count: maxN)
        var cs = [Float](repeating: 0, count: maxN * 8)
        let n = Int(ps_aruco_detect(detector, gray, Int32(width), Int32(height), rowBytes, &ids, &cs, Int32(maxN)))
        var out = BoardDetection()
        if n <= 0 { return out }
        for k in 0..<min(n, maxN) where nominal[Int(ids[k])] != nil {
            out.ids.append(Int(ids[k]))
            for j in 0..<8 { out.corners.append(Double(cs[k * 8 + j])) }
        }
        return out
    }

    /// marker_inset：标记不到 4 个或单应求不出时 nil。
    public func markerInset(_ det: BoardDetection) -> Double? {
        let n = det.count
        if n < 4 { return nil }
        var O = [Double](), P = det.corners
        O.reserveCapacity(8 * n)
        for i in det.ids { for (x, y) in nominal[i]! { O.append(x); O.append(y) } }
        var H = [Double](repeating: 0, count: 9)
        guard ps_find_homography(O, P, Int32(4 * n), &H) == 1, H.allSatisfy({ $0.isFinite }) else { return nil }
        guard let Hi = Mat3Math.inverse(H) else { return nil }
        var back = [Double](repeating: 0, count: 8 * n)
        guard ps_perspective_transform(&P, Int32(4 * n), Hi, &back) == 1 else { return nil }
        // np.mean(np.sum(res * INWARD[None], axis=2)) / 2.0：每角两个分量相加，再对 4n 个数求平均（成对求和）
        var per = [Double](repeating: 0, count: 4 * n)
        for q in 0..<(4 * n) {
            let j = q % 4
            let rx = back[2 * q] - O[2 * q], ry = back[2 * q + 1] - O[2 * q + 1]
            per[q] = rx * boardInward[j].0 + ry * boardInward[j].1
        }
        return NP.mean(per) / 2.0
    }

    /// solve：insetMM 为 nil 时用 setInset 之后的物方点（float32），否则按给的偏差（float64，board.py 第 125–127 行）。
    public func solve(_ det: BoardDetection, K: (Double, Double, Double, Double), insetMM inset: Double? = nil,
                      dist: [Double]? = nil) -> BoardPnP? {
        let n = det.count
        var obj = [Double]()
        obj.reserveCapacity(12 * n)
        for i in det.ids {
            if let s = inset {
                let c = nominal[i]!
                for j in 0..<4 {
                    obj.append(c[j].0 + boardInward[j].0 * s); obj.append(c[j].1 + boardInward[j].1 * s); obj.append(0.0)
                }
            } else {
                obj.append(contentsOf: objectPoints[i]!)
            }
        }
        let img = det.corners
        var K4 = [K.0, K.1, K.2, K.3]
        var rv = [Double](repeating: 0, count: 3), tv = rv
        var R = [Double](repeating: 0, count: 9)
        var proj = [Double](repeating: 0, count: 8 * n)
        let ok: Int32
        if let d = dist {
            ok = ps_solve_pnp_ippe_iterative(obj, img, Int32(4 * n), &K4, d, &rv, &tv, &R, &proj)
        } else {
            ok = ps_solve_pnp_ippe_iterative(obj, img, Int32(4 * n), &K4, nil, &rv, &tv, &R, &proj)
        }
        guard ok == 1 else { return nil }
        // err = np.linalg.norm(proj - img, axis=1)；rms = sqrt(mean(err ** 2))
        var e2 = [Double](repeating: 0, count: 4 * n)
        for q in 0..<(4 * n) {
            let dx = proj[2 * q] - img[2 * q], dy = proj[2 * q + 1] - img[2 * q + 1]
            let e = (dx * dx + dy * dy).squareRoot()
            e2[q] = e * e
        }
        let rms = NP.mean(e2).squareRoot()
        let T = Mat4([R[0], R[1], R[2], tv[0], R[3], R[4], R[5], tv[1], R[6], R[7], R[8], tv[2], 0, 0, 0, 1])
        return BoardPnP(T: T, rms: rms)
    }
}

/// 3×3 小工具（行优先 9 个数）。
public enum Mat3Math {
    /// 列主元 LU 求逆（与 LAPACK dgesv 同一算法；numpy.linalg.inv 走 OpenBLAS，末位可能不同）。奇异时 nil。
    public static func inverse(_ m: [Double]) -> [Double]? {
        var a = m
        var piv = [0, 1, 2]
        for j in 0..<3 {
            var p = j
            var best = abs(a[j * 3 + j])
            for i in (j + 1)..<3 where abs(a[i * 3 + j]) > best { best = abs(a[i * 3 + j]); p = i }
            if best == 0 { return nil }
            if p != j {
                for c in 0..<3 { a.swapAt(j * 3 + c, p * 3 + c) }
                piv.swapAt(j, p)
            }
            let r = 1.0 / a[j * 3 + j]
            for i in (j + 1)..<3 {
                a[i * 3 + j] *= r
                let l = a[i * 3 + j]
                for c in (j + 1)..<3 { a[i * 3 + c] -= l * a[j * 3 + c] }
            }
        }
        var x = [Double](repeating: 0, count: 9)
        for col in 0..<3 {
            var b = [Double](repeating: 0, count: 3)
            for i in 0..<3 { b[i] = piv[i] == col ? 1 : 0 }
            for i in 0..<3 { for k in 0..<i { b[i] -= a[i * 3 + k] * b[k] } }
            for i in stride(from: 2, through: 0, by: -1) {
                for k in (i + 1)..<3 { b[i] -= a[i * 3 + k] * b[k] }
                b[i] /= a[i * 3 + i]
            }
            for i in 0..<3 { x[i * 3 + col] = b[i] }
        }
        return x
    }

    /// 解 A x = b（列主元高斯消元；numpy.linalg.solve 走 OpenBLAS，末位可能不同）。
    public static func solve(_ A: [Double], _ b: [Double]) -> [Double]? {
        var a = A, v = b
        for j in 0..<3 {
            var p = j
            var best = abs(a[j * 3 + j])
            for i in (j + 1)..<3 where abs(a[i * 3 + j]) > best { best = abs(a[i * 3 + j]); p = i }
            if best == 0 { return nil }
            if p != j { for c in 0..<3 { a.swapAt(j * 3 + c, p * 3 + c) }; v.swapAt(j, p) }
            let r = 1.0 / a[j * 3 + j]
            for i in (j + 1)..<3 {
                let l = a[i * 3 + j] * r
                for c in (j + 1)..<3 { a[i * 3 + c] -= l * a[j * 3 + c] }
                v[i] -= l * v[j]
            }
        }
        var x = [0.0, 0.0, 0.0]
        for i in stride(from: 2, through: 0, by: -1) {
            var s = v[i]
            for k in (i + 1)..<3 { s -= a[i * 3 + k] * x[k] }
            x[i] = s / a[i * 3 + i]
        }
        return x
    }
}
