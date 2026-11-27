import Foundation

// 逐帧记录（移植清单第 1、6、7 项与第 3、5 项的逐帧调用；2026-09-25，第二阶段第二批）。
// 对应 pipeline/tools/incremental_reconstruct.py 的 Incremental.ingest、propscan/session.py 的帧头、
// propscan/tabletop.py 的 load_raw_info、tracked_frames、estimate_blur_px。
// 帧头里的数按 Double 读（Python 用 float() 读 JSON 文本）；FrameHeader（Core/Sources/FrameHeader.swift）把位姿存成 Float，
// 用它会与 Python 差在末位，所以这里另读一遍。

/// 一帧的帧头：位姿已换成 OpenCV 相机轴（相机到 ARKit 世界，平移米），与 session.py arkit_pose_to_cv 相同。
public struct FrameMeta: Equatable {
    public var index: Int
    public var tSec: Double
    public var K: (Double, Double, Double, Double)        // fx fy cx cy（彩色帧像素）
    public var rgbSize: (Int, Int)
    public var depthSize: (Int, Int)
    public var poseArkit: Mat4?

    public static func == (a: FrameMeta, b: FrameMeta) -> Bool {
        a.index == b.index && a.tSec == b.tSec && a.K == b.K && a.rgbSize == b.rgbSize && a.depthSize == b.depthSize && a.poseArkit == b.poseArkit
    }

    /// frames/NNNNNN.json 的内容；type 是 session_start / session_end 的行返回 nil。
    public static func parse(_ data: Data) -> FrameMeta? {
        guard let h = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        if let t = h["type"] as? String, t == "session_start" || t == "session_end" { return nil }
        func d(_ x: Any?) -> Double? { (x as? NSNumber)?.doubleValue }
        guard let idx = (h["index"] as? NSNumber)?.intValue,
              let kk = h["intrinsics"] as? [Any], kk.count == 4, let rs = h["rgb_size"] as? [Any], let ds = h["depth_size"] as? [Any] else { return nil }
        let K = (d(kk[0])!, d(kk[1])!, d(kk[2])!, d(kk[3])!)
        var pose: Mat4? = nil
        if let p = h["pose_arkit"] as? [Any], p.count == 16 {
            // 16 个数列主序；再右乘 diag(1, -1, -1, 1)（ARKit 相机轴 → OpenCV 相机轴）。+0.0 使 -0 与 numpy 矩阵乘的结果一样为 +0
            let v = p.map { d($0)! }
            let f = [1.0, -1.0, -1.0, 1.0]
            var m = [Double](repeating: 0, count: 16)
            for r in 0..<4 { for c in 0..<4 { m[r * 4 + c] = v[c * 4 + r] * f[c] + 0.0 } }
            pose = Mat4(m)
        }
        return FrameMeta(index: idx, tSec: d(h["t_sec"]) ?? 0.0, K: K,
                         rgbSize: ((rs[0] as! NSNumber).intValue, (rs[1] as! NSNumber).intValue),
                         depthSize: ((ds[0] as! NSNumber).intValue, (ds[1] as! NSNumber).intValue), poseArkit: pose)
    }

    /// 会话目录里全部帧头，按文件名排序（与 session.py 的 sorted(glob) 相同）。
    public static func loadSession(_ dir: URL) throws -> [(meta: FrameMeta, stem: URL)] {
        let fdir = dir.appendingPathComponent("frames")
        let names = try FileManager.default.contentsOfDirectory(atPath: fdir.path).filter { $0.hasSuffix(".json") }.sorted()
        var out: [(FrameMeta, URL)] = []
        for n in names {
            let u = fdir.appendingPathComponent(n)
            if let m = parse(try Data(contentsOf: u)) { out.append((m, u.deletingPathExtension())) }
        }
        return out
    }
}

/// raw/video_frames.jsonl（或 raw_info.json）里与 frames/ 对应的行：追踪状态与曝光时间。
public struct RawFrameInfo: Equatable {
    public var tracking: String?
    public var exposureS: Double?
    public init(tracking: String?, exposureS: Double?) { self.tracking = tracking; self.exposureS = exposureS }

    /// tabletop.py load_raw_info。
    public static func load(sessionDir dir: URL) -> [Int: RawFrameInfo] {
        var out: [Int: RawFrameInfo] = [:]
        let q = dir.appendingPathComponent("raw_info.json")
        if let d = try? Data(contentsOf: q), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
            for (k, v) in j {
                guard let key = Int(k), let row = v as? [String: Any] else { continue }
                out[key] = RawFrameInfo(tracking: row["tracking"] as? String, exposureS: (row["exposure_s"] as? NSNumber)?.doubleValue)
            }
            return out
        }
        let p = dir.appendingPathComponent("raw/video_frames.jsonl")
        guard let text = try? String(contentsOf: p, encoding: .utf8) else { return out }
        for line in text.split(separator: "\n") where !line.trimmingCharacters(in: .whitespaces).isEmpty {
            guard let f = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any],
                  let k = (f["frames_index"] as? NSNumber)?.intValue else { continue }
            out[k] = RawFrameInfo(tracking: f["tracking"] as? String, exposureS: (f["exposure_s"] as? NSNumber)?.doubleValue)
        }
        return out
    }
}

public enum PerFrame {
    /// tracked_frames 的单帧判据：有位姿、平移不全为 0（np.allclose，atol 1e-8）、追踪状态为空或"追踪正常"。
    public static func isTracked(_ pose: Mat4?, _ tracking: String?) -> Bool {
        guard let W = pose else { return false }
        if abs(W[0, 3]) <= 1e-8 && abs(W[1, 3]) <= 1e-8 && abs(W[2, 3]) <= 1e-8 { return false }
        if let t = tracking, t != "追踪正常" { return false }
        return true
    }

    /// 深度中位数（mm）：float(np.median(d[d > 0])) * 1000。numpy 对 float32 求中位数：偶数个时两个中间值在 float32 里相加再除以 2。
    /// 没有正值时 nil。
    public static func depthMedianMM(_ d: UnsafeBufferPointer<Float>) -> Double? {
        var v = [Float]()
        v.reserveCapacity(d.count)
        for x in d where x > 0 { v.append(x) }
        let n = v.count
        if n == 0 { return nil }
        let med: Float
        if n % 2 == 1 {
            med = select(&v, n / 2)
        } else {
            let hi = select(&v, n / 2)
            var lo = -Float.infinity                  // select 之后下标 n/2 之前的都不大于 hi，其中最大的就是第 n/2-1 小
            for i in 0..<(n / 2) where v[i] > lo { lo = v[i] }
            med = (lo + hi) / 2
        }
        return Double(med) * 1000.0
    }

    /// 第 k 小（从 0 数），就地部分排序（Hoare 划分）。
    static func select(_ a: inout [Float], _ k: Int) -> Float {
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

    /// estimate_blur_px：按原始 ARKit 位姿估计每帧运动模糊（像素）。poses 为相机到世界（OpenCV 轴，米）。
    /// 3 维范数、3×3 矩阵乘在 numpy 里走 BLAS，这里按普通顺序算，末位可能不同。
    public static func blurPx(poses: [Mat4?], tSec: [Double], fx: [Double], exposureS: [Double?], distanceMM: Double) -> [Double] {
        let n = poses.count
        var blur = [Double](repeating: .infinity, count: n)
        for k in 0..<n {
            let a = max(k - 1, 0), b = min(k + 1, n - 1)
            guard a != b, let Wa = poses[a], let Wb = poses[b] else { continue }
            let dt = tSec[b] - tSec[a]
            if !(0 < dt && dt < 1.0) { continue }
            let dx = Wb[0, 3] * 1000.0 - Wa[0, 3] * 1000.0, dy = Wb[1, 3] * 1000.0 - Wa[1, 3] * 1000.0, dz = Wb[2, 3] * 1000.0 - Wa[2, 3] * 1000.0
            let v = (dx * dx + dy * dy + dz * dz).squareRoot() / dt
            var tr = 0.0
            for i in 0..<3 {
                var s = 0.0
                for q in 0..<3 { s += Wa[q, i] * Wb[q, i] }
                tr += s
            }
            let w = acos(max(-1.0, min(1.0, (tr - 1) / 2))) / dt
            // Python：.get("exposure_s") or 0.01，没有或为 0 都取 0.01
            let e = (exposureS[k] ?? 0) != 0 ? exposureS[k]! : 0.01
            blur[k] = e * (v * fx[k] / max(distanceMM, 1.0) + w * fx[k])
        }
        return blur
    }
}

/// 每帧到达时的记录（Incremental.ingest）。画面本身不留。
public struct FrameRecord {
    public var meta: FrameMeta
    public var raw: RawFrameInfo?
    public var depthMedianMM: Double?
    public var tracked: Bool
    /// 追踪正常的帧才检测；nil 表示没有检测
    public var detection: BoardDetection?
    /// 不补偿向内偏差时（缩进 0）的 PnP 残差，只作核对
    public var rms0: Double?
}

/// 各步用时（秒），回放与实时接收时量用时用。
public struct IngestTiming {
    public var depthMedian = 0.0
    public var detect = 0.0
    public var pnp = 0.0
}
