import CryptoKit
import Foundation

// 逐帧部分的回放核对（2026-09-25，第二阶段第二批）：读会话里的帧（只读），用 Core/Sources/Board 的 Swift 版逐帧算，
// 与 Python（tools/export_perframe.py 导出的 perframe.json）逐项比较。
// 用法：见 run_perframe_replay.sh。输出 <out>/perframe_check.json 与 perframe_check.txt。
//
// 比较分两种：
//   Swift 全链：Swift 自己从帧头、JPEG、深度算起，逐项与 Python 比（能逐位相同的写“相同”，否则列差的大小与帧数）；
//   Python 输入：把 Python 的中间结果（视角、位姿、模糊）原样交给 Swift 的同一步，只看这一步本身的规则是否相同。

@main
struct PerframeReplay {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        let exportPath = opt("--export")
        let outDir = opt("--out")
        let threads = opt("--threads").flatMap { Int32($0) }
        let limit = opt("--limit").flatMap { Int($0) }
        guard let sessionPath = args.first, let exportPath, let outDir else {
            print("用法：PerframeReplay <会话目录> --export <perframe.json> --out <目录> [--threads N] [--limit 帧数]")
            exit(2)
        }
        if let t = threads { ps_opencv_set_num_threads(t) }
        let r = try Replay(session: URL(fileURLWithPath: sessionPath), export: URL(fileURLWithPath: exportPath), limit: limit)
        try r.run()
        try r.write(to: URL(fileURLWithPath: outDir))
    }
}

// ---------------------------------------------------------------- 小工具
func hexD(_ s: Any?) -> Double? {
    guard let s = s as? String else { return nil }
    if s == "inf" { return .infinity }
    guard let u = UInt64(s, radix: 16) else { return nil }
    return Double(bitPattern: u)
}
func hexA(_ a: Any?) -> [Double]? { (a as? [Any])?.map { hexD($0)! } }
func mat4(_ a: Any?) -> Mat4? { hexA(a).map { Mat4($0) } }
func now() -> Double { CFAbsoluteTimeGetCurrent() }
func rotDeg(_ a: Mat4, _ b: Mat4) -> Double {
    var s = 0.0
    for r in 0..<3 { for c in 0..<3 { let d = a[r, c] - b[r, c]; s += d * d } }
    return 2 * asin(min(1, s.squareRoot() / (2 * 2.0.squareRoot()))) * 180 / .pi
}
func transMM(_ a: Mat4, _ b: Mat4, scale: Double = 1) -> Double {
    let dx = a[0, 3] - b[0, 3], dy = a[1, 3] - b[1, 3], dz = a[2, 3] - b[2, 3]
    return (dx * dx + dy * dy + dz * dz).squareRoot() * scale
}
func stats(_ v: [Double]) -> [String: Double] {
    if v.isEmpty { return [:] }
    let s = v.sorted()
    func q(_ p: Double) -> Double { s[min(s.count - 1, Int((p * Double(s.count - 1)).rounded()))] }
    return ["n": Double(s.count), "median_ms": 1000 * q(0.5), "p95_ms": 1000 * q(0.95), "max_ms": 1000 * s.last!,
            "mean_ms": 1000 * s.reduce(0, +) / Double(s.count), "total_s": s.reduce(0, +)]
}
func fmt(_ x: Double) -> String { String(format: "%.3g", x) }

/// 一组数的差：逐位相同几个、最大绝对差、出现差的项数
struct Diff {
    var n = 0, same = 0
    var maxAbs = 0.0
    var worstKey = ""
    mutating func add(_ a: Double?, _ b: Double?, _ key: String = "") {
        n += 1
        if let a, let b {
            if a.bitPattern == b.bitPattern || (a == b) { same += 1; return }
            let d = abs(a - b)
            if d > maxAbs || maxAbs.isNaN { maxAbs = d; worstKey = key }
        } else if a == nil && b == nil {
            same += 1
        } else {
            maxAbs = .infinity; worstKey = key
        }
    }
    var json: [String: Any] { ["n": n, "bit_identical": same, "different": n - same, "max_abs_diff": maxAbs.isFinite ? maxAbs : "inf", "worst": worstKey] }
    var text: String { same == n ? "相同（\(n) 项）" : "\(n - same)/\(n) 项不同，最大差 \(fmt(maxAbs))（\(worstKey)）" }
}

final class Replay {
    let dir: URL
    let py: [String: Any]
    let pyFrames: [[String: Any]]
    let limit: Int?
    var lines: [String] = []
    var result: [String: Any] = [:]

    init(session: URL, export: URL, limit: Int?) throws {
        dir = session
        py = try JSONSerialization.jsonObject(with: Data(contentsOf: export)) as! [String: Any]
        pyFrames = py["frames"] as! [[String: Any]]
        self.limit = limit
    }

    func say(_ s: String) { print(s); lines.append(s) }

    func run() throws {
        say("会话 \(dir.path)")
        say("OpenCV \(String(cString: ps_opencv_version()))，线程 \(ps_opencv_get_num_threads())；Python cv2 \((py["opencv"] as! [String: Any])["version"]!)，线程 \((py["opencv"] as! [String: Any])["threads"]!)")
        say("机器负载（开始）：\(loadAvg())")
        // ---- 1. 帧头、原始信息
        let tH = now()
        var session = try FrameMeta.loadSession(dir)
        let raw = RawFrameInfo.load(sessionDir: dir)
        let tHeaders = now() - tH
        if let l = limit { session = Array(session.prefix(l)) }
        let N = session.count
        if N > pyFrames.count { fatalError("帧数比导出的多") }
        var dHead = Diff(), dRaw = 0
        for k in 0..<N {
            let m = session[k].meta, p = pyFrames[k]
            if m.index != p["index"] as! Int { fatalError("k=\(k) 帧号 \(m.index) 与导出 \(p["index"]!) 不同") }
            dHead.add(m.tSec, hexD(p["t_sec"]), "k=\(k) t_sec")
            let K = hexA(p["K"])!
            dHead.add(m.K.0, K[0], "k=\(k) fx"); dHead.add(m.K.1, K[1], "k=\(k) fy"); dHead.add(m.K.2, K[2], "k=\(k) cx"); dHead.add(m.K.3, K[3], "k=\(k) cy")
            let pp = hexA(p["pose_arkit"])
            if let pm = m.poseArkit, let pp { for i in 0..<16 { dHead.add(pm.m[i], pp[i], "k=\(k) pose[\(i)]") } } else { dHead.add(m.poseArkit == nil ? nil : 0, pp == nil ? nil : 0, "k=\(k) pose") }
            let ri = raw[m.index]
            if ri?.tracking != p["tracking"] as? String || ri?.exposureS != hexD(p["exposure_s"]) { dRaw += 1 }
        }
        say("帧 \(N)（Python \(pyFrames.count)）；帧头读取 \(String(format: "%.2f", tHeaders)) s")
        say("1. 帧头（时间、内参、位姿，Double）：\(dHead.text)；追踪状态与曝光不同的帧 \(dRaw)")
        result["headers"] = dHead.json
        result["raw_info_mismatch"] = dRaw

        // ---- 2. 逐帧：深度中位数、解码、检测、不补偿的 PnP
        let board = ArucoGridBoard(json: py["board"] as! [String: Any])!
        let est = BoardPoseEstimator(board: board, minMarkers: py["min_markers"] as! Int)!
        let tracker = BoardPoseTracker(estimator: est)
        var tDecode = [Double](), tDetect = [Double](), tPnp = [Double](), tDepth = [Double](), tIngest = [Double]()
        var dDepth = Diff(), dCorner = Diff(), dRms0 = Diff()
        var grayMismatch = 0, grayChecked = 0, idsMismatch = 0, nDetected = 0, trackedMismatch = 0
        var idsMismatchFrames = [Int]()
        for k in 0..<N {
            let (m, stem) = session[k]
            let p = pyFrames[k]
            let rawK = raw[m.index]
            // 深度（float32 小端）
            let dData = try Data(contentsOf: stem.appendingPathExtension("depth"))
            if dData.count != m.depthSize.0 * m.depthSize.1 * 4 { fatalError("深度长度不对 k=\(k)") }
            let tracked = PerFrame.isTracked(m.poseArkit, rawK?.tracking)
            var gray: UnsafeMutablePointer<UInt8>? = nil
            var gw: Int32 = 0, gh: Int32 = 0
            if tracked {
                let t0 = now()
                guard ps_imread_gray(stem.appendingPathExtension("jpg").path, &gray, &gw, &gh) == 1 else { fatalError("读不了 \(stem).jpg") }
                tDecode.append(now() - t0)
                if let sha = p["gray_sha256"] as? String {
                    let h = SHA256.hash(data: Data(bytesNoCopy: gray!, count: Int(gw * gh), deallocator: .none)).map { String(format: "%02x", $0) }.joined()
                    grayChecked += 1
                    if h != sha { grayMismatch += 1 }
                }
            }
            let before = tracker.timing
            let t1 = now()
            dData.withUnsafeBytes { rb in
                let fb = rb.bindMemory(to: Float.self)
                if let g = gray {
                    tracker.ingest(meta: m, raw: rawK, depth: fb, gray: (UnsafePointer(g), Int(gw), Int(gh), Int(gw)))
                } else {
                    tracker.ingest(meta: m, raw: rawK, depth: fb, gray: nil)
                }
            }
            tIngest.append(now() - t1)
            let after = tracker.timing
            tDepth.append(after.depthMedian - before.depthMedian)
            if tracked { tDetect.append(after.detect - before.detect) }
            if after.pnp > before.pnp { tPnp.append(after.pnp - before.pnp) }
            free(gray)
            let rec = tracker.records[k]
            dDepth.add(rec.depthMedianMM, hexD(p["depth_median_mm"]), "k=\(k)")
            if rec.tracked != (p["detected"] as! Bool) { trackedMismatch += 1 }
            if let det = rec.detection, (p["detected"] as! Bool) {
                nDetected += 1
                let pid = p["ids"] as! [Int]
                if pid != det.ids {
                    idsMismatch += 1; idsMismatchFrames.append(k)
                } else if !pid.isEmpty {
                    let pc = hexA(p["corners"])!
                    for i in 0..<pc.count { dCorner.add(det.corners[i], pc[i], "k=\(k) #\(i)") }
                }
            }
            if k % 500 == 0 { print("  逐帧 \(k)/\(N)") }
        }
        let up = py["update_poses"] as! [String: Any]
        let pyRms0 = up["rms0"] as! [String: Any]
        for (k, r) in tracker.records.enumerated() where r.rms0 != nil || pyRms0[String(k)] != nil {
            dRms0.add(r.rms0, hexD(pyRms0[String(k)] as? String), "k=\(k)")
        }
        say("2. 深度中位数：\(dDepth.text)")
        say("   追踪正常（要检测）的帧：Swift \(tracker.trackedIndices.count)，与 Python 判断不同 \(trackedMismatch) 帧")
        say("   灰度图（OpenCV imgcodecs 解 JPEG）SHA-256：核对 \(grayChecked) 帧，不同 \(grayMismatch) 帧")
        say("   检出的标记编号（含顺序）：\(nDetected) 帧里不同 \(idsMismatch) 帧\(idsMismatchFrames.isEmpty ? "" : "（例如 k=\(idsMismatchFrames.prefix(5))）")")
        say("   角点（float32 → Double）：\(dCorner.text)")
        say("   不补偿向内偏差的 PnP 残差 RMS：\(dRms0.text)")
        result["depth_median"] = dDepth.json
        result["tracked_mismatch"] = trackedMismatch
        result["gray_sha"] = ["checked": grayChecked, "different": grayMismatch]
        result["ids"] = ["frames": nDetected, "different": idsMismatch, "frames_different": idsMismatchFrames]
        result["corners"] = dCorner.json
        result["rms0"] = dRms0.json

        // ---- 3. 向内偏差、重解、门槛、补帧
        let ok = tracker.trackedIndices
        let pyOk = up["ok"] as! [Int]
        let tU = now()
        let u = tracker.update(ok: ok)
        let tUpdate = now() - tU
        var dInsetVal = Diff()
        let pyInsetVal = up["inset_val"] as! [String: Any]
        for (ks, v) in pyInsetVal {
            let k = Int(ks)!
            let sv: Double? = tracker.insetVal[k].flatMap { $0 }
            dInsetVal.add(sv, hexD(v as? String), "k=\(k)")
        }
        let onlySwiftInset = tracker.insetVal.keys.filter { pyInsetVal[String($0)] == nil }.count
        var dInset = Diff(); dInset.add(u.insetMM, hexD(up["inset_mm"]), "inset")
        var dThr = Diff(); dThr.add(u.maxRmsPx, hexD(up["max_rms_px"]), "thr")
        say("3. 追踪正常的帧列表与 Python \(ok == pyOk ? "相同" : "不同")（\(ok.count) 帧）")
        say("   每帧向内偏差估计：\(dInsetVal.text)；Swift 多算的帧 \(onlySwiftInset)")
        say("   向内偏差 \(String(format: "%.6f", u.insetMM)) mm（\(u.nInsetFrames) 帧；Python \(up["n_inset_frames"]!) 帧）：\(dInset.text)")
        var dPnpT = [Double](), dPnpR = [Double](), dPnpRms = Diff(), dPnpBits = Diff()
        var pnpMissing = 0
        let pyPnp = up["pnp"] as! [String: Any]
        for (ks, v) in pyPnp {
            let k = Int(ks)!
            let pv = v as! [String: Any]
            let pT = mat4(pv["T"]), pR = hexD(pv["rms"])
            guard let sv = tracker.pnp[k] else { pnpMissing += 1; continue }
            if let s = sv, let pT, let pR {
                dPnpT.append(transMM(s.T, pT)); dPnpR.append(rotDeg(s.T, pT))
                dPnpRms.add(s.rms, pR, "k=\(k)")
                for i in 0..<16 { dPnpBits.add(s.T.m[i], pT.m[i], "k=\(k) T[\(i)]") }
            } else if (sv == nil) != (pT == nil) { pnpMissing += 1 }
        }
        say("   按偏差重解的 PnP（\(pyPnp.count) 帧）：位姿矩阵元素 \(dPnpBits.text)；平移差最大 \(fmt(dPnpT.max() ?? 0)) mm，转角差最大 \(fmt(dPnpR.max() ?? 0))°；RMS \(dPnpRms.text)；一边有一边没有 \(pnpMissing) 帧")
        say("   位姿门槛 \(String(format: "%.4f", u.maxRmsPx)) px：\(dThr.text)；通过 \(u.solved.count) 帧（Python \(up["n_board"]!)），通过的帧集合\(Set(u.solved) == Set(up["solved"] as! [Int]) ? "相同" : "不同")")
        // 2026-10-25（Andy 定）：不合格的帧不补、不进入选帧与重建，所以两端判出的不合格帧集合要相同；按原因分开数
        let solvedSet = Set(u.solved), pySolved = Set(up["solved"] as! [Int])
        let rejected = ok.filter { !solvedSet.contains($0) }, pyRejected = pyOk.filter { !pySolved.contains($0) }
        var rejFew = 0, rejRms = 0, rejOther = 0
        for k in rejected {
            if let det = tracker.records[k].detection, det.count >= tracker.estimator.minMarkers {
                if let p = tracker.pnp[k], let r = p, r.rms.isFinite, r.rms > u.maxRmsPx { rejRms += 1 } else { rejOther += 1 }
            } else { rejFew += 1 }
        }
        say("   不合格的帧（流水线默认 --board-bridge none 时不补、不进入选帧与重建）：Swift \(rejected.count) 帧（\(String(format: "%.1f", 100 * Double(rejected.count) / Double(max(ok.count, 1))))%；"
            + "标记不足 \(tracker.estimator.minMarkers) 个 \(rejFew)，残差超门槛 \(rejRms)，其它 \(rejOther)），Python \(pyRejected.count) 帧，集合\(Set(rejected) == Set(pyRejected) ? "相同" : "不同")")
        result["rejected"] = ["n_swift": rejected.count, "n_python": pyRejected.count, "same_set": Set(rejected) == Set(pyRejected),
                              "few_markers": rejFew, "rms_exceeded": rejRms, "other": rejOther]
        let pyPose = up["pose_after"] as! [String: Any]
        var dPoseT = [Double](), dPoseR = [Double](), dPoseBits = Diff()
        for k in ok {
            guard let sW = u.poses[k], let pW = mat4(pyPose[String(k)]) else { continue }
            dPoseT.append(transMM(sW, pW, scale: 1000)); dPoseR.append(rotDeg(sW, pW))
            for i in 0..<16 { dPoseBits.add(sW.m[i], pW.m[i], "k=\(k) W[\(i)]") }
        }
        say("   补帧后每帧位姿（\(dPoseT.count) 帧；按 ARKit 补 \(u.nBridged)，Python \(up["n_arkit_bridged"]!)）：矩阵元素 \(dPoseBits.text)；平移差最大 \(fmt(dPoseT.max() ?? 0)) mm，转角差最大 \(fmt(dPoseR.max() ?? 0))°；第一张合格帧 \(u.firstAnchor ?? -1)（Python \(up["first_anchor"] ?? "nil")）")
        result["inset_val"] = dInsetVal.json
        result["inset"] = ["swift": u.insetMM, "diff": dInset.json, "n": u.nInsetFrames]
        result["pnp"] = ["bits": dPnpBits.json, "max_trans_mm": dPnpT.max() ?? 0, "max_rot_deg": dPnpR.max() ?? 0, "rms": dPnpRms.json, "missing": pnpMissing]
        result["threshold"] = ["swift": u.maxRmsPx, "diff": dThr.json, "n_solved": u.solved.count, "same_set": Set(u.solved) == Set(up["solved"] as! [Int])]
        result["poses"] = ["bits": dPoseBits.json, "max_trans_mm": dPoseT.max() ?? 0, "max_rot_deg": dPoseR.max() ?? 0, "n_bridged": u.nBridged]

        // ---- 4. 运动模糊、关注点、找桨用帧
        let tB = now()
        let nF = tracker.records.count
        var dm = [Double]()
        var i = 0
        while i < nF { if let v = tracker.records[i].depthMedianMM { dm.append(v) }; i += max(1, nF / 20) }
        let dist = dm.isEmpty ? 250.0 : NP.median(dm)
        let arkitPoses = tracker.records.map { $0.meta.poseArkit }
        let blur = PerFrame.blurPx(poses: arkitPoses, tSec: tracker.records.map { $0.meta.tSec }, fx: tracker.records.map { $0.meta.K.0 },
                                   exposureS: tracker.records.map { $0.raw?.exposureS }, distanceMM: dist)
        let tBlur = now() - tB
        let pyBlur = py["blur"] as! [String: Any]
        var dDist = Diff(); dDist.add(dist, hexD(pyBlur["distance_mm"]), "dist")
        let pb = (pyBlur["blur"] as! [Any]).map { hexD($0)! }
        var dBlur = Diff(); var relBlur = 0.0
        for k in 0..<nF {
            dBlur.add(blur[k], pb[k], "k=\(k)")
            if blur[k].isFinite && pb[k].isFinite && pb[k] != 0 { relBlur = max(relBlur, abs(blur[k] - pb[k]) / abs(pb[k])) }
        }
        say("4. 运动模糊的距离 \(String(format: "%.3f", dist)) mm：\(dDist.text)；每帧模糊：\(dBlur.text)，最大相对差 \(fmt(relBlur))")
        // 板世界位姿（下标 k）
        var boardPoses = [Mat4?](repeating: nil, count: nF)
        for (k, W) in u.poses { boardPoses[k] = W }
        var pyPoses = [Mat4?](repeating: nil, count: nF)
        for (ks, v) in pyPose { pyPoses[Int(ks)!] = mat4(v) }
        let att = py["attention"] as! [String: Any]
        let tA = now()
        let centre = FrameSelection.attentionPoint(poses: boardPoses, idx: ok, n: (0, 0, 1), p0: (0, 0, 0))!
        let tAtt = now() - tA
        let pc = hexA(att["centre"])!
        var dCentre = Diff(); dCentre.add(centre.0, pc[0], "x"); dCentre.add(centre.1, pc[1], "y"); dCentre.add(centre.2, pc[2], "z")
        let centrePy = FrameSelection.attentionPoint(poses: pyPoses, idx: pyOk, n: (0, 0, 1), p0: (0, 0, 0))!
        var dCentrePy = Diff(); dCentrePy.add(centrePy.0, pc[0], "x"); dCentrePy.add(centrePy.1, pc[1], "y"); dCentrePy.add(centrePy.2, pc[2], "z")
        say("   关注点（\(String(format: "%.2f, %.2f, %.2f", centre.0, centre.1, centre.2)) mm）：Swift 全链 \(dCentre.text)；Python 位姿输入 \(dCentrePy.text)")
        let T0 = FrameSelection.tableFrame(n: (0, 0, 1), origin: centre)
        let loc = FrameSelection.locateFrames(poses: boardPoses, ok: ok, blur: blur, centreT: T0)
        let pyLoc = py["locate_prop_idx"] as! [Int]
        let va = py["view_angles_first"] as! [String: Any]
        say("   找桨用的帧：Swift 全链 \(loc.locIdx.count) 帧，与 Python \(loc.locIdx == pyLoc ? "相同" : "不同（交集 \(Set(loc.locIdx).intersection(pyLoc).count)，Swift 多 \(Set(loc.locIdx).subtracting(pyLoc).count)，少 \(Set(pyLoc).subtracting(loc.locIdx).count)）")")
        // Python 输入：Python 位姿、模糊、关注点
        let T0py = FrameSelection.tableFrame(n: (0, 0, 1), origin: (pc[0], pc[1], pc[2]))
        let locPy = FrameSelection.locateFrames(poses: pyPoses, ok: pyOk, blur: pb, centreT: T0py)
        var dT0 = Diff(); let pT0 = hexA(va["T_tw"])!; for i in 0..<16 { dT0.add(T0py.m[i], pT0[i], "T[\(i)]") }
        var dAng0 = Diff(); let pAng0 = hexA(va["ang"])!
        for (j, a) in locPy.angles.enumerated() { dAng0.add(a.az, pAng0[3 * j], "az"); dAng0.add(a.el, pAng0[3 * j + 1], "el"); dAng0.add(a.dist, pAng0[3 * j + 2], "dist") }
        say("   找桨用的帧（Python 输入）：按模糊取的帧 \(locPy.sharpFirst.count >= 0 && (va["ks"] as! [Int]) == Array(FrameSelection.stableSorted(pyOk) { pb[$0] < pb[$1] }.prefix(max(60, pyOk.count / 3))) ? "相同" : "不同")；桌面坐标系 \(dT0.text)；视角 \(dAng0.text)；结果 \(locPy.locIdx == pyLoc ? "相同" : "不同")")
        result["blur"] = ["distance": dDist.json, "per_frame": dBlur.json, "max_rel_diff": relBlur]
        result["attention"] = ["swift_chain": dCentre.json, "python_input": dCentrePy.json]
        result["locate_idx"] = ["swift_chain_same": loc.locIdx == pyLoc, "python_input_same": locPy.locIdx == pyLoc, "n": pyLoc.count]

        // ---- 5. 选帧（Python 记下的每次调用）与覆盖
        var selRes = [[String: Any]]()
        var tSelect = [Double]()
        for (ci, call) in (py["select_frames"] as! [[String: Any]]).enumerated() {
            let T = mat4(call["T_tw"])!
            let cOk = call["ok"] as! [Int]
            let pyChosen = call["chosen"] as! [Int]
            let mf = call["max_frames"] as! Int
            let mb = hexD(call["max_blur_px"])!, rb = hexD(call["relax_blur_px"])!, mfn = call["min_frames"] as! Int
            let az = hexD(call["az_bin"])!, el = hexD(call["el_bin"])!
            let pAng = hexA(call["ang"])!
            let angPy = (0..<cOk.count).map { FrameSelection.ViewAngle(az: pAng[3 * $0], el: pAng[3 * $0 + 1], dist: pAng[3 * $0 + 2]) }
            // Python 输入：Python 的视角、模糊、帧列表
            let (chPy, infoPy) = FrameSelection.selectFrames(poses: pyPoses, ok: cOk, blur: pb, T_tw: T, maxFrames: mf, maxBlurPx: mb, relaxBlurPx: rb,
                                                             minFrames: mfn, azBin: az, elBin: el, angles: angPy)
            let angSw = FrameSelection.viewAngles(poses: pyPoses, ks: cOk, T_tw: T)
            var dAng = Diff()
            for j in 0..<cOk.count { dAng.add(angSw[j].az, angPy[j].az, "az"); dAng.add(angSw[j].el, angPy[j].el, "el"); dAng.add(angSw[j].dist, angPy[j].dist, "dist") }
            // Swift 全链：Swift 的位姿与模糊；帧列表按 Swift 自己的规则（第二次调用先按最低仰角筛）
            var okS = ok
            let isFinal = ci == (py["select_frames"] as! [[String: Any]]).count - 1
            if isFinal, let minEl = (py["args"] as! [String: Any])["min_elevation"] as? Double, minEl > -90 {
                okS = zip(ok, FrameSelection.viewAngles(poses: boardPoses, ks: ok, T_tw: T)).filter { $0.1.el >= minEl }.map { $0.0 }
            }
            let t0 = now()
            let (chS, infoS) = FrameSelection.selectFrames(poses: boardPoses, ok: okS, blur: blur, T_tw: T, maxFrames: mf, maxBlurPx: mb,
                                                           relaxBlurPx: rb, minFrames: mfn, azBin: az, elBin: el)
            tSelect.append(now() - t0)
            let inter = Set(chS).intersection(pyChosen).count
            let pyInfo = call["info"] as! [String: Any]
            let infoMatchPy = infoPy.blurLimitPx == (pyInfo["blur_limit_px"] as! Double) && infoPy.azimuthCoverageDeg == (pyInfo["azimuth_coverage_deg"] as! Int)
                && infoPy.nSelected == (pyInfo["n_selected"] as! Int) && hexD((call["info_hex"] as! [String: Any])["blur_px_median_all"]) == infoPy.blurMedianAll
            say("5.\(ci + 1) 选帧（\(isFinal ? "最终，T_tw2" : "求桨高，T_probe")，最多 \(mf) 帧）：Python 选 \(pyChosen.count) 帧")
            say("     Python 输入（视角、模糊、帧列表都用 Python 的）：选中的帧\(chPy == pyChosen ? "相同" : "不同")，统计\(infoMatchPy ? "相同" : "不同")；Swift 由 Python 位姿算的视角 \(dAng.text)")
            say("     Swift 全链：帧列表 \(okS == cOk ? "相同" : "不同（Swift \(okS.count)，Python \(cOk.count)）")，选中 \(chS.count) 帧，交集 \(inter)，Swift 多 \(chS.count - inter)，少 \(pyChosen.count - inter)；模糊上限 \(infoS.blurLimitPx)（Python \(pyInfo["blur_limit_px"]!)），方位覆盖 \(infoS.azimuthCoverageDeg)°（Python \(pyInfo["azimuth_coverage_deg"]!)°）；用时 \(String(format: "%.1f", 1000 * (now() - t0))) ms")
            selRes.append(["call": ci, "final": isFinal, "python_input_same": chPy == pyChosen, "python_input_info_same": infoMatchPy, "angles_from_python_poses": dAng.json,
                           "swift_ok_same": okS == cOk, "swift_n": chS.count, "python_n": pyChosen.count, "intersection": inter,
                           "swift_only": Array(Set(chS).subtracting(pyChosen)).sorted(), "python_only": Array(Set(pyChosen).subtracting(chS)).sorted()])
            if isFinal {
                // idx_h 那样的仰角筛（求桨高）不在这里；覆盖统计只跟最终选帧
                let cov = py["coverage_report"] as! [String: Any]
                let cT = mat4(cov["T_tw"])!, R = hexD(cov["R_mm"])!, cmb = hexD(cov["max_blur_px"])!, raised = cov["raised"] as! Bool
                let covOk = cov["ok"] as! [Int]
                let pyBands = ((cov["result"] as! [String: Any])["bands"] as! [[String: Any]])
                let metas = tracker.records.map { $0.meta }
                let c1 = FrameSelection.coverageReport(poses: pyPoses, meta: metas, ok: covOk, blur: pb, T_tw: cT, R_mm: R, maxBlurPx: cmb, raised: raised)
                let t1 = now()
                let c2 = FrameSelection.coverageReport(poses: boardPoses, meta: metas, ok: okS, blur: blur, T_tw: cT, R_mm: R, maxBlurPx: infoS.blurLimitPx, raised: raised)
                let tCov = now() - t1
                func same(_ c: FrameSelection.Coverage) -> Bool {
                    zip(c.bands, pyBands).allSatisfy { $0.counts == ($1["counts"] as! [Int]) && $0.coveredDeg == ($1["covered_deg"] as! Int)
                        && $0.missingRangesDeg == ($1["missing_ranges_deg"] as! [[Int]]) } && c.nFramesCounted == ((cov["result"] as! [String: Any])["n_frames_counted"] as! Int)
                }
                let desc = { (c: FrameSelection.Coverage) in c.bands.map { "\($0.name) \($0.coveredDeg)°" }.joined(separator: "、") }
                say("   覆盖统计（Python：\(pyBands.map { "\($0["name"]!) \($0["covered_deg"]!)°" }.joined(separator: "、"))）：Python 输入 \(same(c1) ? "相同" : "不同（\(desc(c1))）")；Swift 全链 \(same(c2) ? "相同" : "不同（\(desc(c2))）")；用时 \(String(format: "%.1f", 1000 * tCov)) ms")
                result["coverage"] = ["python_input_same": same(c1), "swift_chain_same": same(c2), "swift_chain": desc(c2), "ms": 1000 * tCov]
            }
        }
        result["select_frames"] = selRes

        // ---- 6. 用时
        say("6. 用时（Mac，OpenCV 线程 \(ps_opencv_get_num_threads())；负载 \(loadAvg())）")
        let sDec = stats(tDecode), sDet = stats(tDetect), sPnp = stats(tPnp), sDep = stats(tDepth), sIng = stats(tIngest)
        func row(_ name: String, _ s: [String: Double]) { if !s.isEmpty { say("   \(name)：\(Int(s["n"]!)) 次，中位 \(fmt(s["median_ms"]!)) ms，95% \(fmt(s["p95_ms"]!)) ms，最大 \(fmt(s["max_ms"]!)) ms，合计 \(fmt(s["total_s"]!)) s") } }
        row("解 JPEG（灰度，imgcodecs）", sDec); row("标记检测", sDet); row("帧到达时的 PnP（缩进 0 一次）", sPnp); row("深度中位数", sDep); row("ingest 合计（不含解码）", sIng)
        say("   update_poses（向内偏差 + 全部帧按偏差重解 \(u.resolvedAll ? "是" : "否") + 门槛 + 补帧）：\(fmt(1000 * tUpdate)) ms；运动模糊 \(fmt(1000 * tBlur)) ms；关注点 \(fmt(1000 * tAtt)) ms")
        say("   选帧：\(tSelect.map { fmt(1000 * $0) + " ms" }.joined(separator: "、"))")
        let pyT = py["timers"] as! [String: Any]
        for key in ["frame:read_gray_4k", "frame:aruco_detect", "frame:pnp", "frame:depth_median", "output:pnp_resolve_all"] {
            if let t = pyT[key] as? [String: Any] { say("   Python \(key)：\(t["calls"]!) 次，每项平均 \(fmt(t["mean_per_item_ms"] as! Double)) ms，中位 \(fmt(t["median_per_call_item_ms"] as! Double)) ms") }
        }
        result["timing"] = ["decode": sDec, "detect": sDet, "pnp_ingest": sPnp, "depth_median": sDep, "ingest": sIng, "update_poses_ms": 1000 * tUpdate,
                            "blur_ms": 1000 * tBlur, "attention_ms": 1000 * tAtt, "select_ms": tSelect.map { 1000 * $0 }, "threads": Int(ps_opencv_get_num_threads()),
                            "load": loadAvg()]
    }

    func loadAvg() -> String {
        var l = [Double](repeating: 0, count: 3)
        getloadavg(&l, 3)
        return l.map { String(format: "%.2f", $0) }.joined(separator: " ")
    }

    func write(to out: URL) throws {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        try JSONSerialization.data(withJSONObject: result, options: [.prettyPrinted, .sortedKeys]).write(to: out.appendingPathComponent("perframe_check.json"))
        try (lines.joined(separator: "\n") + "\n").write(to: out.appendingPathComponent("perframe_check.txt"), atomically: true, encoding: .utf8)
        print("写出 \(out.path)")
    }
}
