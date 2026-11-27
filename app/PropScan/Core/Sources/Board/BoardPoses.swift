import Foundation

// 逐帧记录的累积与板位姿（移植清单第 1、3 到 5 项与第 8 项的板位姿门槛、补帧；2026-09-25，第二阶段第二批）。
// 对应 pipeline/tools/incremental_reconstruct.py 的 Incremental.ingest 与 update_poses、propscan/tabletop_board.py 的
// _spread_order、bridge_pose 与 solve_board_poses 的自适应门槛。参数与门槛照搬：
//   向内偏差：最多 3 × 40 个候选帧、标记不少于 16 个的帧取够 40 帧、不到 5 帧时取 0；
//   位姿门槛：中位数加 3 倍稳健标准差（1.4826 × MAD），限制在 2 到 4 px；
//   补帧：时间上最近的合格帧（相等时取下标小的），按 ARKit 相对运动接过去。
// 第二批没有移植原型的"稳定后保持"（--hold-*）；第三批 D 给 update 加了 holdInset 参数（传 StabilityHold.inset），不传时每次输出都按当前估计。

public let insetFrames = 40            // tabletop_board.solve_board_poses 的 inset_frames
public let insetMinMarkers = 16        // inset_min_markers

/// update_poses 的结果。
public struct BoardPoseUpdate {
    public var insetMM: Double
    /// 这次按帧估计的向内偏差（稳定后保持之前；不保持时与 insetMM 相同）
    public var insetRawMM: Double
    public var nInsetFrames: Int
    public var maxRmsPx: Double
    /// 通过门槛的帧（下标 k）
    public var solved: [Int]
    public var firstAnchor: Int?
    public var boardFromArkit: Mat4?
    public var nBridged: Int
    /// 追踪正常的每帧（下标 k）在板世界里的位姿：相机到板世界，OpenCV 轴，平移米。没有合格帧时为空
    public var poses: [Int: Mat4]
    /// 这次是否因为向内偏差变了而重解了全部帧
    public var resolvedAll: Bool
}

/// 一次会话的逐帧记录与板位姿。帧按时间顺序 ingest；update 按到目前为止的帧重算板位姿。不是线程安全的。
public final class BoardPoseTracker {
    public let estimator: BoardPoseEstimator
    public private(set) var records: [FrameRecord] = []
    /// k → 按当前向内偏差解的位姿（解不出为 nil）；只含检出不少于 minMarkers 个标记的帧
    public private(set) var pnp: [Int: BoardPnP?] = [:]
    /// k → 这一帧的向内偏差估计（求不出为 nil），只算用到的帧
    public private(set) var insetVal: [Int: Double?] = [:]
    public private(set) var poseInset: Double? = nil
    public var timing = IngestTiming()

    public init(estimator: BoardPoseEstimator) { self.estimator = estimator }

    /// 一帧到达。gray 为 nil 时只记帧头与深度（例如没有位姿的帧）；追踪正常的帧必须给灰度图。
    /// depth：float32（米），宽 × 高与帧头的 depth_size 相同。
    public func ingest(meta: FrameMeta, raw: RawFrameInfo?, depth: UnsafeBufferPointer<Float>?,
                       gray: (UnsafePointer<UInt8>, Int, Int, Int)?) {
        let k = records.count
        var t = CFAbsoluteTimeGetCurrent()
        let dm = depth.flatMap { PerFrame.depthMedianMM($0) }
        timing.depthMedian += CFAbsoluteTimeGetCurrent() - t
        var rec = FrameRecord(meta: meta, raw: raw, depthMedianMM: dm, tracked: PerFrame.isTracked(meta.poseArkit, raw?.tracking),
                              detection: nil, rms0: nil)
        if rec.tracked, let g = gray {
            t = CFAbsoluteTimeGetCurrent()
            let det = estimator.detect(gray: g.0, width: g.1, height: g.2, rowBytes: g.3)
            timing.detect += CFAbsoluteTimeGetCurrent() - t
            rec.detection = det
            if det.count >= estimator.minMarkers {
                t = CFAbsoluteTimeGetCurrent()
                if poseInset != nil { pnp[k] = estimator.solve(det, K: meta.K) }
                if poseInset != 0.0 { rec.rms0 = estimator.solve(det, K: meta.K, insetMM: 0.0)?.rms }
                timing.pnp += CFAbsoluteTimeGetCurrent() - t
            }
        }
        records.append(rec)
    }

    /// 追踪正常的帧下标（tracked_frames）。
    public var trackedIndices: [Int] { records.indices.filter { records[$0].tracked } }

    /// _spread_order：从候选帧里均匀取最多 nMax 帧，按"先稀后密"排（第 0、3、6… 个，再第 1、4、7… 个，再第 2、5、8… 个）。
    public static func spreadOrder(_ indices: [Int], _ nMax: Int) -> [Int] {
        if indices.isEmpty { return [] }
        let num = min(indices.count, nMax)
        let lin = NP.linspace(0, Double(indices.count - 1), num)
        var pos = [Int]()
        for x in lin { let r = Int(x.rounded(.toNearestOrEven)); if pos.last != r { pos.append(r) } }   // np.unique（已递增）
        let cand = pos.map { indices[$0] }
        var out = [Int]()
        for s in 0..<3 { var i = s; while i < cand.count { out.append(cand[i]); i += 3 } }
        return out
    }

    /// update_poses：向内偏差、按它重解、门槛、补帧。ok 为追踪正常的帧（下标递增）。
    /// holdInset：稳定后保持（原型 hold_inset(raw, n_vals)，第三批 D 加），在按偏差重解位姿之前调用；nil 时直接用这次的估计。
    public func update(ok: [Int], holdInset: ((_ raw: Double, _ nVals: Int) -> Double)? = nil) -> BoardPoseUpdate {
        var vals = [Double]()
        for k in BoardPoseTracker.spreadOrder(ok, 3 * insetFrames) {
            guard let det = records[k].detection, det.count >= insetMinMarkers else { continue }
            if insetVal[k] == nil { insetVal[k] = .some(estimator.markerInset(det)) }
            if let s = insetVal[k]!, s.isFinite { vals.append(s) }
            if vals.count >= insetFrames { break }
        }
        let insetRaw = vals.count >= 5 ? NP.median(vals) : 0.0
        let inset = holdInset?(insetRaw, vals.count) ?? insetRaw
        var resolved = false
        if inset != poseInset {
            estimator.setInset(inset)
            for (k, r) in records.enumerated() {
                guard let det = r.detection, det.count >= estimator.minMarkers else { continue }
                pnp[k] = estimator.solve(det, K: r.meta.K)
            }
            poseInset = inset
            resolved = true
        }
        var solved: [Int: Mat4] = [:]
        var rmsAll = [Double]()
        var solvedOrder = [Int]()
        for k in ok {
            guard let p = pnp[k] else { continue }
            guard let r = p else { continue }                  // (None, None)
            rmsAll.append(r.rms)
            if !r.T.m.allSatisfy({ $0.isFinite }) || !r.rms.isFinite { continue }
            var W = r.T.inverse()
            if W[2, 3] <= 0 { continue }
            W[0, 3] /= 1000.0; W[1, 3] /= 1000.0; W[2, 3] /= 1000.0
            solved[k] = W
            solvedOrder.append(k)
        }
        var thr = 2.0
        if !rmsAll.isEmpty {
            let med = NP.median(rmsAll)
            let mad = 1.4826 * NP.median(rmsAll.map { abs($0 - med) })
            thr = min(4.0, max(2.0, med + 3 * mad))
        }
        for k in solvedOrder where (pnp[k]!!).rms > thr { solved[k] = nil }
        solvedOrder = solvedOrder.filter { solved[$0] != nil }
        var out = BoardPoseUpdate(insetMM: inset, insetRawMM: insetRaw, nInsetFrames: vals.count, maxRmsPx: thr, solved: solvedOrder, firstAnchor: nil,
                                  boardFromArkit: nil, nBridged: 0, poses: [:], resolvedAll: resolved)
        if solvedOrder.isEmpty { return out }
        let anchors = solvedOrder.sorted { (records[$0].meta.tSec, $0) < (records[$1].meta.tSec, $1) }
        let ta = anchors.map { records[$0].meta.tSec }
        let first = anchors[0]
        let orig = { (k: Int) -> Mat4 in self.records[k].meta.poseArkit! }
        out.firstAnchor = first
        out.boardFromArkit = solved[first]! * orig(first).inverse()
        for k in ok {
            if let W = solved[k] { out.poses[k] = W; continue }
            let t = records[k].meta.tSec
            // bisect_left(ta, t)
            var lo = 0, hi = ta.count
            while lo < hi { let mid = (lo + hi) / 2; if ta[mid] < t { lo = mid + 1 } else { hi = mid } }
            var cand = [Int]()
            for j in [lo - 1, lo] where j >= 0 && j < anchors.count { cand.append(anchors[j]) }
            let near = cand.min { (abs(records[$0].meta.tSec - t), $0) < (abs(records[$1].meta.tSec - t), $1) }!
            // bridge_pose：board_anchor @ inv(arkit_anchor) @ arkit_current（numpy 从左往右乘）
            out.poses[k] = (solved[near]! * orig(near).inverse()) * orig(k)
            out.nBridged += 1
        }
        return out
    }
}
