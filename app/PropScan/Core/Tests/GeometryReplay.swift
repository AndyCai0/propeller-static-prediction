import Foundation

// 全局几何（移植清单第 15 项，Core/Sources/Geometry）的回放核对（2026-09-25，第二阶段第三批 C）。
// 读会话帧头与深度（只读）和 Python 的导出（tools/export_geometry.py：geometry.json、blobs.bin），按原型每 10 s 一次的输出时刻，
// 逐次比较 Swift 与 Python。用法见 run_geometry_replay.sh。输出 <out>/geometry_check.json、geometry_check.txt、final_geometry.json。
//
// 比较分两种：
//   逐步（Python 输入）：每一步的输入都用 Python 这一次输出里的原值（位姿、取点、掩码、找桨结果……），只看这一步本身；
//   串联（Swift 链）：GlobalGeometry.run 从 Python 的板位姿、运动模糊、关注点起，Swift 自己一步步算到支撑物半径；
//     需要画面的取点、掩码、Vision 掩码按帧号取 Python 这次输出记下的那份（Swift 要的帧 Python 没有记时计数）。
// 毂顶两种都用 HubDepthStore：帧按到达顺序存小块（到达时的位姿用这帧在下一次输出时的位姿代替，锚点是上一次找桨的桨心）；
// 另用整张深度图直接算一遍（"整图"），核对逐帧函数本身。

@main
struct GeometryReplay {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        let exportDir = opt("--export")
        let outDir = opt("--out")
        let margin = opt("--hub-margin").flatMap { Double($0) }
        let zHi = opt("--hub-zhi").flatMap { Double($0) }
        let st = opt("--search-threads").flatMap { Int($0) } ?? 1     // 逐步核对里桨高搜索的线程数（串联一直用 1）
        if let t = opt("--threads").flatMap({ Int32($0) }) { ps_opencv_set_num_threads(t) }
        guard let sessionPath = args.first, let exportDir, let outDir else {
            print("用法：GeometryReplay <会话目录> --export <导出目录/geometry> --out <目录> [--threads N] [--hub-margin mm] [--hub-zhi mm]")
            exit(2)
        }
        var hp = HubDepthStore.Params()
        if let m = margin { hp.marginMM = m }
        if let z = zHi { hp.zHiMM = z }
        let r = try Replay(session: URL(fileURLWithPath: sessionPath), export: URL(fileURLWithPath: exportDir), hubParams: hp)
        r.searchThreads = st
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
func hx(_ x: Double?) -> Any { x.map { String(format: "%016llx", $0.bitPattern) } ?? NSNull() }
func hexA(_ a: Any?) -> [Double]? { (a as? [Any])?.map { hexD($0)! } }
func v3(_ a: Any?) -> V3? { hexA(a).map { V3($0[0], $0[1], $0[2]) } }
func v3s(_ a: [Double]) -> [V3] { stride(from: 0, to: a.count, by: 3).map { V3(a[$0], a[$0 + 1], a[$0 + 2]) } }
func now() -> Double { CFAbsoluteTimeGetCurrent() }
func maxAbs(_ a: V3, _ b: V3) -> Double { max(abs(a.x - b.x), abs(a.y - b.y), abs(a.z - b.z)) }
func same(_ a: V3, _ b: V3) -> Bool { a.x == b.x && a.y == b.y && a.z == b.z }
func fmt(_ x: Double?) -> String { x.map { String(format: "%.6g", $0) } ?? "—" }
func stats(_ v: [Double]) -> [String: Double] {
    if v.isEmpty { return [:] }
    let s = v.sorted()
    func q(_ p: Double) -> Double { s[min(s.count - 1, Int((p * Double(s.count - 1)).rounded()))] }
    return ["n": Double(s.count), "median_ms": 1000 * q(0.5), "p95_ms": 1000 * q(0.95), "max_ms": 1000 * s.last!,
            "mean_ms": 1000 * s.reduce(0, +) / Double(s.count), "total_s": s.reduce(0, +)]
}

/// 一项比较的累计：总数、逐位相同数、最大差
struct Tally {
    var n = 0, same = 0
    var maxDiff = 0.0
    var notes = [String]()
    mutating func add(_ eq: Bool, _ diff: Double = 0, note: @autoclosure () -> String = "") {
        n += 1
        if eq { same += 1 } else if notes.count < 12 { let s = note(); if !s.isEmpty { notes.append(s) } }
        if diff.isFinite { maxDiff = max(maxDiff, diff) } else if !eq { maxDiff = .infinity }
    }
    var json: [String: Any] { ["n": n, "same": same, "max_diff": maxDiff.isFinite ? maxDiff : -1, "notes": notes] }
    var line: String { "\(same)/\(n) 相同，最大差 \(maxDiff.isFinite ? String(format: "%.3g", maxDiff) : "inf")" }
}

final class Replay {
    let sessionDir: URL
    let E: [String: Any]
    let blobs: Data
    let metas: [FrameMeta]
    let stems: [URL]
    let RNom: Double?
    let outline: (Double, Double)?
    let hPhone: Double?, hPhoneAt: Double?
    let store: HubDepthStore
    var arrived = 0
    var tally: [String: Tally] = [:]
    var perOutput: [[String: Any]] = []
    var timings: [String: [Double]] = [:]
    var chainHold = StabilityHold()
    var stepHold = StabilityHold()
    var finalGeometry: [String: Any] = [:]
    var hubArriveSec: [Double] = []
    var searchThreads = 1

    init(session: URL, export: URL, hubParams: HubDepthStore.Params) throws {
        sessionDir = session
        let j = try JSONSerialization.jsonObject(with: Data(contentsOf: export.appendingPathComponent("geometry.json")))
        E = j as! [String: Any]
        blobs = try Data(contentsOf: export.appendingPathComponent("blobs.bin"), options: .alwaysMapped)
        let fr = try FrameMeta.loadSession(session)
        metas = fr.map { $0.meta }
        stems = fr.map { $0.stem }
        RNom = hexD(E["R_nom"])
        if let o = hexA(E["outer_half"]) { outline = (o[0], o[1]) } else { outline = nil }
        hPhone = hexD(E["h_phone"])
        hPhoneAt = hexD(E["h_phone_at"])
        store = HubDepthStore(params: hubParams)
    }

    func blob(_ ref: Any?) -> Data {
        let r = ref as! [Any]
        let off = (r[0] as! NSNumber).intValue, len = (r[1] as! NSNumber).intValue
        return blobs.subdata(in: off..<(off + len))
    }
    func doubles(_ ref: Any?) -> [Double] {
        let d = blob(ref)
        return d.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) }
    }
    func poses(_ ref: Any?) -> [Mat4?] {
        let a = doubles(ref)
        return stride(from: 0, to: a.count, by: 16).map { i in a[i].isNaN ? nil : Mat4(Array(a[i..<(i + 16)])) }
    }
    func mask(_ m: Any?) -> (Int, PackedMask) {
        let d = m as! [String: Any]
        func i(_ k: String) -> Int { (d[k] as! NSNumber).intValue }
        return (i("k"), PackedMask(x0: i("x0"), y0: i("y0"), w: i("w"), h: i("h"), bits: [UInt8](blob(d["bits"]))))
    }
    func loc(_ a: Any?) -> PropFit? {
        guard let d = a as? [String: Any] else { return nil }
        return PropFit(centreWorld: v3(d["centre_world"])!, spanDirWorld: v3(d["span_dir_world"])!, REstMM: hexD(d["R_est_mm"])!,
                            nFrames: (d["n_frames"] as! NSNumber).intValue, heightAboveTableMM: hexD(d["height_above_table_mm"]) ?? 0,
                            centreSpreadMM: hexD(d["centre_spread_mm"]) ?? .nan, method: (d["method"] as? String) ?? "")
    }
    func t(_ key: String, _ eq: Bool, _ diff: Double = 0, _ note: @autoclosure () -> String = "") {
        tally[key, default: Tally()].add(eq, diff, note: note())
    }
    func cmpLoc(_ key: String, _ a: PropFit?, _ b: PropFit?, _ tag: String) {
        guard let a, let b else { t(key, a == nil && b == nil, a == nil && b == nil ? 0 : .infinity, "\(tag)：一边没有结果"); return }
        let d = max(maxAbs(a.centreWorld, b.centreWorld), maxAbs(a.spanDirWorld, b.spanDirWorld), abs(a.REstMM - b.REstMM),
                    abs(a.heightAboveTableMM - b.heightAboveTableMM))
        let eq = same(a.centreWorld, b.centreWorld) && same(a.spanDirWorld, b.spanDirWorld) && a.REstMM == b.REstMM
            && a.heightAboveTableMM == b.heightAboveTableMM && a.nFrames == b.nFrames
        t(key, eq, a.nFrames == b.nFrames ? d : .infinity,
          "\(tag)：差 \(fmt(d))（桨心 \(fmt(maxAbs(a.centreWorld, b.centreWorld)))、展向 \(fmt(maxAbs(a.spanDirWorld, b.spanDirWorld)))、R \(fmt(abs(a.REstMM - b.REstMM)))），帧数 \(a.nFrames)/\(b.nFrames)")
    }
    func readDepth(_ k: Int) -> ([Float], [UInt8]?) {
        let st = stems[k]
        let d = (try? Data(contentsOf: st.appendingPathExtension("depth"))) ?? Data()
        let depth = d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let c = try? Data(contentsOf: st.appendingPathExtension("conf"))
        return (depth, c.map { [UInt8]($0) })
    }
    func Kd(_ k: Int) -> (Double, Double, Double, Double) {
        DepthIntrinsics.from(rgbK: metas[k].K, rgbSize: metas[k].rgbSize, depthSize: metas[k].depthSize)
    }

    // ------------------------------------------------------------ 主循环
    func run() throws {
        let outs = E["outputs"] as! [[String: Any]]
        var prevLocated: V3? = nil
        for (oi, o) in outs.enumerated() {
            let tcap = o["t"] as! Double
            let N = (o["n_frames"] as! NSNumber).intValue
            let strict = o["strict"] as! Bool
            guard o["poses"] != nil else { print("输出 \(oi) t=\(tcap) 没有位姿（\(o["stage"] ?? "")）"); continue }
            let P = poses(o["poses"])
            // 帧到达：到这次输出为止的帧存进毂顶小块（位姿用这次输出时的值代替到达时的值）
            if let a = prevLocated { store.setAnchor(a) }
            while arrived < N {
                let k = arrived
                let (dep, conf) = readDepth(k)
                let m = metas[k]
                let t0 = now()
                dep.withUnsafeBufferPointer { dp in
                    if let c = conf {
                        c.withUnsafeBufferPointer { cp in
                            store.arrive(k: k, W: P[k], rgbK: m.K, rgbSize: m.rgbSize, depthSize: m.depthSize, depth: dp, conf: cp)
                        }
                    } else {
                        store.arrive(k: k, W: P[k], rgbK: m.K, rgbSize: m.rgbSize, depthSize: m.depthSize, depth: dp, conf: nil)
                    }
                }
                hubArriveSec.append(now() - t0)
                arrived += 1
            }
            var rec: [String: Any] = ["t": tcap, "strict": strict, "n_frames": N, "stage_py": o["stage"] ?? ""]
            let blur = o["blur"] != nil ? doubles(o["blur"]) : []
            let L = o["locals"] as? [String: Any] ?? [:]
            // ---- 取点（_split 之后）与搜索范围
            let pickCalls = o["picks_calls"] as! [[String: Any]]
            let cg = pickCalls.first.flatMap { v3($0["centre_guess"]) }
            var tp = [Double]()
            for pf in o["pick_frames"] as! [[String: Any]] {
                let k = (pf["k"] as! NSNumber).intValue
                guard let sh = pf["shape"] as? [NSNumber] else { continue }
                let hs = sh[0].intValue, ws = sh[1].intValue
                if let cgv = cg, let roiRef = pf["roi"] {
                    let (poly, zs) = PropLocate.searchPolygon(W: P[k]!, K: metas[k].K, n: GlobalGeometry.n, centreGuess: cgv)
                    var roi = [UInt8](repeating: 0, count: hs * ws)
                    if let p = poly { ps_fill_poly_roi(p, Int32(p.count / 2), Int32(ws), Int32(hs), &roi) } else { roi = [UInt8](repeating: 1, count: hs * ws) }
                    let packed = PackedMask.pack(x0: 0, y0: 0, w: ws, h: hs, bytes: roi, stride: ws).bits
                    let pyRoi = [UInt8](blob(roiRef))
                    let nd = zip(packed, pyRoi).reduce(0) { $0 + ($1.0 == $1.1 ? 0 : 1) }
                    t("picks_roi", nd == 0, Double(nd), "帧 \(k)：\(nd) 字节不同")
                    let bp = PropLocate.blockPx(fx: metas[k].K.0, z: zs)
                    let pyBp = (pf["block_px"] as? NSNumber)?.intValue
                    t("picks_block_px", bp == pyBp, bp == pyBp ? 0 : .infinity, "帧 \(k)：\(String(describing: bp)) / \(String(describing: pyBp))")
                }
                guard let mref = pf["mask"], !(mref is NSNull) else { continue }
                let bits = [UInt8](blob(mref))
                var bytes = [UInt8](repeating: 0, count: hs * ws)
                for i in 0..<(hs * ws) where bits[i >> 3] & (0x80 >> UInt8(i & 7)) != 0 { bytes[i] = 1 }
                let t0 = now()
                let r = bytes.withUnsafeBufferPointer { PropLocate.pickEndpoints(mask: $0.baseAddress!, width: ws, height: hs, stride: ws) }
                tp.append(now() - t0)
                let py = pf["result"] as? [String: Any]
                if let r, let py {
                    let e1 = hexA(py["e1"])!, e2 = hexA(py["e2"])!
                    let eq = Double(r.e1.0) == e1[0] && Double(r.e1.1) == e1[1] && Double(r.e2.0) == e2[0] && Double(r.e2.1) == e2[1]
                    let d = max(abs(Double(r.e1.0) - e1[0]), abs(Double(r.e1.1) - e1[1]), abs(Double(r.e2.0) - e2[0]), abs(Double(r.e2.1) - e2[1]))
                    t("picks_endpoints", eq, d, "帧 \(k)：差 \(fmt(d)) px")
                } else {
                    t("picks_endpoints", r == nil && py == nil, r == nil && py == nil ? 0 : .infinity, "帧 \(k)：一边没有找到")
                }
            }
            timings["picks_select_per_frame", default: []] += tp
            // ---- 找桨（取点之后）
            var picksByMethod = [String: [PropPick]]()
            for pc in pickCalls {
                let m = pc["method"] as! String
                picksByMethod[m] = (pc["picks"] as! [[String: Any]]).map { p in
                    let e1 = hexA(p["e1"])!, e2 = hexA(p["e2"])!
                    return PropPick(k: (p["k"] as! NSNumber).intValue, e1: (Float(e1[0]), Float(e1[1])), e2: (Float(e2[0]), Float(e2[1])))
                }
            }
            var located: PropFit? = nil
            for lc in o["locate"] as! [[String: Any]] {
                let methods = lc["methods"] as! [String]
                let t0 = now()
                let sw = PropLocate.locate(methods: methods, picksFor: { picksByMethod[$0] ?? [] }, poses: P, K: metas.map { $0.K },
                                           n: v3(lc["n"])!, p0: v3(lc["p0"])!, RNominal: hexD(lc["R_nominal_mm"]),
                                           searchHeight: lc["search_height"] as! Bool, fixedHeightMM: hexD(lc["fixed_height_mm"]))
                timings["locate", default: []].append(now() - t0)
                let py = loc(lc["result"])
                cmpLoc("locate", sw, py, "t=\(Int(tcap))")
                if let s = sw, let p = py { t("locate_method", s.method == p.method, 0, "\(s.method)/\(p.method)"); t("locate_spread", s.centreSpreadMM == p.centreSpreadMM, abs(s.centreSpreadMM - p.centreSpreadMM)) }
                if py != nil { located = py }
                rec["locate"] = ["n_frames": py?.nFrames ?? -1, "h_mm": py?.heightAboveTableMM ?? -1, "R_est_mm": py?.REstMM ?? -1,
                                 "centre_diff_mm": (sw != nil && py != nil) ? maxAbs(sw!.centreWorld, py!.centreWorld) : -1]
            }
            // ---- 毂顶
            for hb in o["hub"] as! [[String: Any]] {
                let idx = (hb["idx"] as! [NSNumber]).map { $0.intValue }
                let c = v3(hb["centre_world"])!
                let r = store.hubHeight(idx: idx, poses: P, Kd: Kd, centre: c)
                timings["hub_height", default: []].append(r.seconds)
                for (k, fr) in r.frames {
                    guard case .missing = fr else { continue }
                    let p = store.patches[k]
                    let (u, v, z) = GMath.project(c, GMath.camFromWorld(P[k]!), Kd(k))
                    let note = "t=\(Int(tcap)) 帧 \(k)：" + (p.map { "小块 x \($0.x0)–\($0.x0 + $0.w) y \($0.y0)–\($0.y0 + $0.h)" } ?? "没有存")
                        + String(format: "，桨心投在 (%.1f, %.1f)，z %.0f", u, v, z)
                    if (tally["hub_store_missing"]?.notes.count ?? 0) < 12 { tally["hub_store_missing", default: Tally()].notes.append(note) }
                    tally["hub_store_missing", default: Tally()].n += 1
                }
                let py = hexD(hb["h_top"])
                let pyN = (hb["n_depth"] as! NSNumber).intValue
                t("hub_store", r.hTopMM == py && r.nDepth == pyN, (r.hTopMM != nil && py != nil) ? abs(r.hTopMM! - py!) : (r.hTopMM == nil && py == nil ? 0 : .infinity),
                  "t=\(Int(tcap))：\(fmt(r.hTopMM))/\(fmt(py)) mm，帧 \(r.nDepth)/\(pyN)，缺 \(r.nMissing)")
                // 整图直接算：逐帧核对函数本身
                var vals = [Double]()
                let rows = hb["frames"] as! [[String: Any]]
                var fe = Tally()
                let t1 = now()
                for (i, k) in idx.enumerated() {
                    let (dep, conf) = readDepth(k)
                    var dd = dep
                    if let cf = conf { for j in 0..<dd.count where cf[j] < 1 { dd[j] = 0 } }
                    let full = DepthPatch(x0: 0, y0: 0, w: metas[k].depthSize.0, h: metas[k].depthSize.1, fullW: metas[k].depthSize.0,
                                          fullH: metas[k].depthSize.1, depth: dd)
                    let fr = HubDepth.frameValue(W: P[k], Kd: Kd(k), patch: full, centre: c, n: GlobalGeometry.n, p0: GlobalGeometry.p0)
                    let pv = hexD(rows[i]["val"])
                    if let v = fr.value { vals.append(v) }
                    fe.add(fr.value == pv, (fr.value != nil && pv != nil) ? abs(fr.value! - pv!) : (fr.value == nil && pv == nil ? 0 : .infinity))
                }
                _ = t1
                tally["hub_frames_fullmap", default: Tally()].n += fe.n
                tally["hub_frames_fullmap", default: Tally()].same += fe.same
                tally["hub_frames_fullmap", default: Tally()].maxDiff = max(tally["hub_frames_fullmap"]!.maxDiff, fe.maxDiff)
                let hFull: Double? = vals.count < 5 ? nil : NP.median(vals)
                t("hub_fullmap", hFull == py, (hFull != nil && py != nil) ? abs(hFull! - py!) : 0)
                rec["hub"] = ["py": py ?? -1, "store": r.hTopMM ?? -1, "n_py": pyN, "n_store": r.nDepth, "missing": r.nMissing, "full": hFull ?? -1]
            }
            // ---- 桨高搜索
            let bmc = o["board_masks_calls"] as! [[String: Any]]
            for (hi, hb) in (o["height_by_masks"] as! [[String: Any]]).enumerated() {
                let loc0 = loc(hb["loc0"])!
                let h0 = hexD(hb["h0"])!
                let masks = (bmc[hi]["masks"] as! [Any]).map { mask($0) }.map { (k: $0.0, m: $0.1) }
                let (Tprobe, ringW, hubW) = HeightByMasks.cropRing(loc0: loc0, n: GlobalGeometry.n, RNominal: hexD(hb["R_nominal_mm"]), h0: h0)
                let pr = v3s(hexA(bmc[hi]["ring_w"])!), ph = v3(bmc[hi]["hub_w"])!
                let dr = zip(ringW, pr).map { maxAbs($0.0, $0.1) }.max() ?? 0
                t("height_crop_ring", dr == 0 && same(hubW, ph), max(dr, maxAbs(hubW, ph)))
                if let tpy = hexA((L["T_probe"] as? [String: Any])?["v"]) {
                    let d = zip(Tprobe.m, tpy).map { abs($0.0 - $0.1) }.max()!
                    t("height_T_probe", d == 0, d)
                }
                // 求桨高用的帧：select_frames(max 60) 再按仰角 ≥ 15° 筛
                let idxPy = (hb["idx"] as! [NSNumber]).map { $0.intValue }
                if !blur.isEmpty, let okv = o["ok"] as? [NSNumber] {
                    let ok = okv.map { $0.intValue }
                    let (sel, _) = FrameSelection.selectFrames(poses: P, ok: ok, blur: blur, T_tw: Tprobe, maxFrames: 60, maxBlurPx: 8.0)
                    let idxH = sel.filter { GMath.viewAngle(W: P[$0]!, Ttw: Tprobe).el >= 15.0 }
                    t("height_idx", idxH == idxPy, idxH == idxPy ? 0 : .infinity, "t=\(Int(tcap))：\(idxH.count)/\(idxPy.count) 帧")
                }
                let r = HeightByMasks.search(masks: masks, loc0: loc0, n: GlobalGeometry.n, p0: GlobalGeometry.p0, RNominal: hexD(hb["R_nominal_mm"]),
                                             h0: h0, boardMode: hb["board_mode"] as! Bool, outlineHalf: outline, threads: searchThreads, poses: P,
                                             K: { self.metas[$0].K }, rgbSize: { self.metas[$0].rgbSize })
                timings["height_search", default: []].append(r.seconds)
                let pyh = hexD(hb["h"])
                let info = hb["info"] as? [String: Any] ?? [:]
                if let h = r.hMM, let p = pyh {
                    let pc = v3(hb["c"])!, pd = v3(hb["d"])!
                    let d = max(abs(h - p), maxAbs(r.centre!, pc), maxAbs(r.dir!, pd))
                    t("height_result", h == p && same(r.centre!, pc) && same(r.dir!, pd), d, "t=\(Int(tcap))：\(h)/\(p)，差 \(fmt(d))")
                    let bc = hexD(hb["best_cover"])!
                    t("height_best_cover", r.bestCover == bc, abs(r.bestCover! - bc))
                } else {
                    t("height_result", r.hMM == nil && pyh == nil, (r.hMM == nil && pyh == nil) ? 0 : .infinity,
                      "t=\(Int(tcap))：\(fmt(r.hMM))/\(fmt(pyh))，跳过 \(r.skipped?.rawValue ?? "")/\(info["skipped"] ?? "")")
                }
                if let co = info["coarse"] as? [String: Any] {
                    var nOk = 0, nAll = 0
                    for (h, c) in r.coarse {
                        let key = String(format: "%.0f", h)
                        if let pv = (co[key] as? NSNumber)?.doubleValue {
                            nAll += 1
                            if abs((c * 1000).rounded() / 1000 - pv) < 1e-9 { nOk += 1 }
                        }
                    }
                    t("height_coarse_curve", nOk == nAll && nAll == co.count, Double(nAll - nOk), "t=\(Int(tcap))：\(nOk)/\(nAll)/\(co.count)")
                }
                rec["height"] = ["py": pyh ?? -1, "swift": r.hMM ?? -1, "n_masks": masks.count, "n_top": r.nTopViews, "best_cover": r.bestCover ?? -1]
            }
            // ---- 保持
            for hi in o["hold_inset"] as! [[String: Any]] {
                let r = stepHold.inset(raw: hexD(hi["raw"])!, nVals: (hi["n_vals"] as! NSNumber).intValue, strict: strict)
                let p = hexD(hi["result"])!
                t("hold_inset", r == p, abs(r - p))
            }
            for hp in o["hold_place"] as! [[String: Any]] {
                let li = loc(hp["loc_in"])!
                let t0 = now()
                let (lo, ho, hr) = stepHold.place(loc: li, hSup: hexD(hp["h_in"])!, haveMask: hp["have_mask"] as! Bool, strict: strict)
                timings["hold", default: []].append(now() - t0)
                let po = loc(hp["loc_out"])!
                let prec = hp["rec"] as! [String: Any]
                cmpLoc("hold_place", lo, po, "t=\(Int(tcap))")
                t("hold_height", ho == hexD(hp["h_out"])!, abs(ho - hexD(hp["h_out"])!))
                let chg = (prec["changed"] as? Bool) ?? false, held = (prec["held"] as? Bool) ?? false
                t("hold_flags", hr.changed == chg && hr.held == held, 0, "t=\(Int(tcap))：换 \(hr.changed)/\(chg)，保持 \(hr.held)/\(held)")
                rec["hold"] = ["held": held, "changed": chg, "h_used": ho, "h_raw": hexD(hp["h_in"])!]
            }
            // ---- T_tw2、范围与裁剪带、选帧（用 Python 的保持后位置）
            if let Lloc = loc(L["loc"]), let hsup = hexD(L["h_sup"]), let T2py = hexA((L["T_tw2"] as? [String: Any])?["v"]) {
                let n = GlobalGeometry.n
                var origin = Lloc.centreWorld
                if hsup > 0 { origin = Lloc.centreWorld - GlobalGeometry.planeBelow * n }
                let d = Lloc.spanDirWorld
                let T2 = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (origin.x, origin.y, origin.z), xHint: (d.x, d.y, d.z))
                let dT = zip(T2.m, T2py).map { abs($0.0 - $0.1) }.max()!
                t("T_tw2", dT == 0, dT)
                if !blur.isEmpty, let okv = o["ok"] as? [NSNumber], let idxPy = (L["idx"] as? [NSNumber])?.map({ $0.intValue }) {
                    let ok = okv.map { $0.intValue }
                    let ok2 = ok.filter { GMath.viewAngle(W: P[$0]!, Ttw: T2).el >= 15.0 }
                    if let ok2py = (L["ok2"] as? [NSNumber])?.map({ $0.intValue }) { t("select_ok2", ok2 == ok2py, ok2 == ok2py ? 0 : .infinity) }
                    let (idx, _) = FrameSelection.selectFrames(poses: P, ok: ok2, blur: blur, T_tw: T2, maxFrames: 120, maxBlurPx: 8.0)
                    t("select_idx", idx == idxPy, idx == idxPy ? 0 : .infinity, "t=\(Int(tcap))：\(idx.count)/\(idxPy.count)")
                }
                if let vr = hexA((L["vring_w"] as? [String: Any])?["v"]) {
                    let Rcov = RNom ?? Lloc.REstMM
                    let support = hsup > 0
                    let zMid = support ? GlobalGeometry.planeBelow : 6.0
                    let Twt = T2.inverse()
                    let vpoly = GMath.capsulePolygon(Rcov + 20.0, 0.16 * Rcov + 20.0)
                    var vring = [V3]()
                    for z in [zMid - 20, zMid + 20] { for p in vpoly { vring.append(GMath.apply(Twt, V3(p.0, p.1, z))) } }
                    let dv = zip(vring, v3s(vr)).map { maxAbs($0.0, $0.1) }.max()!
                    t("crop_vring", dv == 0, dv)
                    let hubW = GMath.apply(Twt, V3(0, 0, zMid))
                    let dh = maxAbs(hubW, v3((L["hub_w"] as? [String: Any])?["v"])!)
                    t("crop_hub", dh == 0, dh)
                    let hl = Lloc.REstMM + 45.0, hw = 0.18 * Lloc.REstMM + 55.0
                    var ring = [V3]()
                    let hHull = support ? 45.0 : 30.0
                    for z in [0.0, hHull] { for p in GMath.capsulePolygon(hl, hw) { ring.append(GMath.apply(Twt, V3(p.0, p.1, z))) } }
                    let drg = zip(ring, v3s(hexA((L["ring_w"] as? [String: Any])?["v"])!)).map { maxAbs($0.0, $0.1) }.max()!
                    t("crop_ring", drg == 0, drg)
                    let th = NP.linspace(0, 2 * Double.pi, 24, endpoint: false)
                    let core = th.map { GMath.apply(Twt, V3(10.0 * cos($0), 10.0 * sin($0), support ? 21.0 : 4.0)) }
                    let dc = zip(core, v3s(hexA((L["core_w"] as? [String: Any])?["v"])!)).map { maxAbs($0.0, $0.1) }.max()!
                    t("crop_core", dc == 0, dc)
                    if let tw = hexA((L["tall_w"] as? [String: Any])?["v"]) {
                        var tall = [V3]()
                        for z in [min(zMid - 20, 15.0 - 55.0 - 10.0), zMid + 20] { for p in vpoly { tall.append(GMath.apply(Twt, V3(p.0, p.1, z))) } }
                        let dtl = zip(tall, v3s(tw)).map { maxAbs($0.0, $0.1) }.max()!
                        t("crop_tall", dtl == 0, dtl)
                    }
                }
            }
            // ---- 支撑物
            for sf in o["side_frames"] as! [[String: Any]] {
                let idx = (sf["idx"] as! [NSNumber]).map { $0.intValue }
                let T = Mat4(hexA(sf["T_tw"])!)
                let r = SupportRadius.sideFrames(idx: idx, poses: P, Ttw: T)
                let py = (sf["result"] as! [NSNumber]).map { $0.intValue }
                t("support_side_frames", r == py, r == py ? 0 : .infinity)
            }
            for sr in o["support_radius"] as! [[String: Any]] {
                let vis = (sr["vision"] as! [Any]).map { mask($0) }.map { (k: $0.0, m: $0.1) }
                let sup = sr["support"] as! [String: Any]
                let T = Mat4(hexA(sr["T_tw"])!)
                let t0 = now()
                let (r, _) = SupportRadius.measure(vision: vis, Ttw: T, zTop: hexD(sup["z_top_mm"])!, zBottom: hexD(sup["z_bottom_mm"])!, poses: P,
                                                   K: { self.metas[$0].K }, rgbSize: { self.metas[$0].rgbSize })
                timings["support_radius", default: []].append(now() - t0)
                let py = hexD(sr["result"])
                t("support_radius", r == py, (r != nil && py != nil) ? abs(r! - py!) : (r == nil && py == nil ? 0 : .infinity),
                  "t=\(Int(tcap))：\(fmt(r))/\(fmt(py))")
                rec["support_radius"] = ["py": py ?? -1, "swift": r ?? -1, "n_masks": vis.count]
            }
            // ---- 串联：GlobalGeometry.run
            if !blur.isEmpty, let okv = o["ok"] as? [NSNumber], let att = v3(o["attention"]) {
                chained(o: o, oi: oi, tcap: tcap, strict: strict, P: P, blur: blur, ok: okv.map { $0.intValue }, centre: att, L: L, rec: &rec)
            }
            // 毂顶小块的锚点：这次输出按掩码求出桨高时，掩码定的桨心（与 GlobalGeometry.run 相同的规则）
            if let hb = (o["height_by_masks"] as! [[String: Any]]).last, hexD(hb["h"]) != nil, let c = v3(hb["c"]) { prevLocated = c } else { prevLocated = nil }
            _ = located
            perOutput.append(rec)
            print(String(format: "t=%6.1f%@ 帧 %d：", tcap, strict ? "（严格）" : "", N) + summaryLine(rec))
        }
    }

    func summaryLine(_ r: [String: Any]) -> String {
        var s = ""
        if let h = r["hub"] as? [String: Any] { s += "毂顶 py \(fmt(h["py"] as? Double)) store \(fmt(h["store"] as? Double)) 缺 \(h["missing"] ?? 0)；" }
        if let h = r["height"] as? [String: Any] { s += "桨高 py \(fmt(h["py"] as? Double)) sw \(fmt(h["swift"] as? Double))；" }
        if let h = r["support_radius"] as? [String: Any] { s += "支撑物 py \(fmt(h["py"] as? Double)) sw \(fmt(h["swift"] as? Double))；" }
        if let c = r["chain"] as? [String: Any] { s += "串联 \(c["stage"] ?? "")，桨高 \(fmt(c["h_sup"] as? Double))，与 Python 差 \(fmt(c["max_diff"] as? Double))" }
        return s
    }

    // ------------------------------------------------------------ 串联
    func chained(o: [String: Any], oi: Int, tcap: Double, strict: Bool, P: [Mat4?], blur: [Double], ok: [Int], centre: V3, L: [String: Any],
                 rec: inout [String: Any]) {
        var gp = GlobalGeometry.Params()
        gp.RNominal = RNom
        gp.outlineHalf = outline
        gp.updateHubAnchor = false
        let gg = GlobalGeometry(params: gp, hold: chainHold, hubStore: store)
        var picksByK = [String: [Int: PropPick]]()
        for pc in o["picks_calls"] as! [[String: Any]] {
            let m = pc["method"] as! String
            for p in pc["picks"] as! [[String: Any]] {
                let e1 = hexA(p["e1"])!, e2 = hexA(p["e2"])!
                let k = (p["k"] as! NSNumber).intValue
                picksByK[m, default: [:]][k] = PropPick(k: k, e1: (Float(e1[0]), Float(e1[1])), e2: (Float(e2[0]), Float(e2[1])))
            }
        }
        var pyPickIdx = [String: Set<Int>]()
        for pc in o["picks_calls"] as! [[String: Any]] { pyPickIdx[pc["method"] as! String] = Set((pc["idx"] as! [NSNumber]).map { $0.intValue }) }
        var hm = [Int: PackedMask]()
        var hmIdx = Set<Int>()
        for c in o["board_masks_calls"] as! [[String: Any]] {
            for m in c["masks"] as! [Any] { let (k, pm) = mask(m); hm[k] = pm }
            hmIdx.formUnion((c["idx"] as! [NSNumber]).map { $0.intValue })
        }
        var vis = [Int: PackedMask]()
        var visIdx = Set<Int>()
        for s in o["support_radius"] as! [[String: Any]] { for m in s["vision"] as! [Any] { let (k, pm) = mask(m); vis[k] = pm } }
        for c in o["vision_calls"] as! [[String: Any]] where (c["kind"] as? String) == "tall" { visIdx.formUnion((c["idx"] as! [NSNumber]).map { $0.intValue }) }
        var notRecorded = 0
        let prov = GlobalGeometry.Providers(
            picks: { idx, m, _ in
                let have = pyPickIdx[m] ?? []
                notRecorded += idx.filter { !have.contains($0) }.count
                return idx.compactMap { picksByK[m]?[$0] } },
            heightMasks: { idx, _, _, _ in
                notRecorded += idx.filter { !hmIdx.contains($0) }.count
                return idx.compactMap { k in hm[k].map { (k: k, m: $0) } } },
            vision: { idx, _, _, _, kind in
                if kind == "tall" { notRecorded += idx.filter { !visIdx.contains($0) }.count }
                return idx.compactMap { k in vis[k].map { (k: k, m: $0) } } })
        let frames = metas.map { GlobalGeometry.FrameInfo(K: $0.K, rgbSize: $0.rgbSize, depthSize: $0.depthSize) }
        let hPh: Double? = (hPhone != nil && tcap >= hPhoneAt!) ? hPhone : nil
        let t0 = now()
        let out = gg.run(ok: ok, poses: P, frames: frames, blur: blur, centre: centre, hPhone: hPh, strict: strict, providers: prov)
        let total = now() - t0
        let provSum = out.providerSeconds.reduce(0) { $0 + $1.1 }
        timings["chain_total_excl_providers", default: []].append(total - provSum)
        for (k, v) in out.timings { timings["chain:" + k, default: []].append(v) }
        // 与 Python 这次输出的最终几何比较
        var md = 0.0
        var eqAll = true
        func cmp(_ name: String, _ a: Double?, _ b: Double?) {
            let d = (a != nil && b != nil) ? abs(a! - b!) : ((a == nil) == (b == nil) ? 0 : Double.infinity)
            let eq = a == b
            t("chain_" + name, eq, d, "t=\(Int(tcap))：\(fmt(a))/\(fmt(b))")
            md = max(md, d); eqAll = eqAll && eq
        }
        cmp("h_cons", out.hCons, hexD(L["h_cons"]))
        cmp("h_top", out.hub?.hTopMM, hexD(L["h_top"]))
        cmp("h_mask", out.height?.hMM, hexD(L["h_mask"]))
        cmp("h_sup", out.hSup, hexD(L["h_sup"]))
        cmp("R_est", out.REst, hexD(L["R_est"]))
        if let a = out.loc, let b = loc(L["loc"]) {
            cmpLoc("chain_loc", a, b, "t=\(Int(tcap))")
            md = max(md, maxAbs(a.centreWorld, b.centreWorld), maxAbs(a.spanDirWorld, b.spanDirWorld))
            eqAll = eqAll && same(a.centreWorld, b.centreWorld) && same(a.spanDirWorld, b.spanDirWorld)
        }
        if let T = out.Ttw2, let Tp = hexA((L["T_tw2"] as? [String: Any])?["v"]) {
            let d = zip(T.m, Tp).map { abs($0.0 - $0.1) }.max()!
            t("chain_T_tw2", d == 0, d); md = max(md, d); eqAll = eqAll && d == 0
        }
        if let idxPy = (L["idx"] as? [NSNumber])?.map({ $0.intValue }) { t("chain_idx", out.idx == idxPy, out.idx == idxPy ? 0 : .infinity) }
        if let hPy = (L["idx_h"] as? [NSNumber])?.map({ $0.intValue }) { t("chain_idx_h", out.idxH == hPy, out.idxH == hPy ? 0 : .infinity) }
        let supPy = (L["support"] as? [String: Any]).flatMap { hexD($0["radius_mm"]) }
        cmp("support_radius", out.support?.radiusMM, supPy)
        t("chain_stage", (out.stage == .ready) == ((o["stage"] as? String) == "stopped_after_support_radius"), 0, "t=\(Int(tcap))：\(out.stage.rawValue)/\(o["stage"] ?? "")")
        t("chain_all_same", eqAll, md)
        rec["chain"] = ["stage": out.stage.rawValue, "h_sup": out.hSup, "max_diff": md, "not_recorded": notRecorded,
                        "hold_changed": out.hold?.changed ?? false, "hold_held": out.hold?.held ?? false,
                        "timings_ms": Dictionary(uniqueKeysWithValues: out.timings.map { ($0.0, 1000 * $0.1) }),
                        "provider_ms": out.providerSeconds.reduce(into: [String: Double]()) { $0[$1.0, default: 0] += 1000 * $1.1 },
                        "total_excl_providers_ms": 1000 * (total - provSum)]
        if notRecorded > 0 { t("chain_provider_requests_recorded", false, Double(notRecorded)) }
        if strict || oi == (E["outputs"] as! [Any]).count - 1, let T = out.Ttw2, let l = out.loc {
            finalGeometry = ["t": tcap, "strict": strict, "T_tw2": T.m, "h_sup": out.hSup, "R_est": out.REst, "R_cov": out.RCov,
                             "support_radius_mm": out.support?.radiusMM ?? NSNull(), "support_z_top_mm": out.support?.zTopMM ?? NSNull(),
                             "support_z_bottom_mm": out.support?.zBottomMM ?? NSNull(), "h_hull": out.hHull,
                             "half_len": out.crops?.halfLen ?? NSNull(), "half_wid": out.crops?.halfWid ?? NSNull(), "z_mid": out.crops?.zMid ?? NSNull(),
                             "centre": [l.centreWorld.x, l.centreWorld.y, l.centreWorld.z], "span": [l.spanDirWorld.x, l.spanDirWorld.y, l.spanDirWorld.z],
                             "idx": out.idx, "max_diff_vs_python": md, "all_bitwise_same": eqAll,
                             "hex": ["T_tw2": T.m.map { hx($0) }, "R_cov": hx(out.RCov), "z_mid": hx(out.crops?.zMid), "half_len": hx(out.crops?.halfLen),
                                     "half_wid": hx(out.crops?.halfWid), "h_hull": hx(out.hHull), "R_nom": hx(RNom),
                                     "support_radius_mm": hx(out.support?.radiusMM), "support_z_top_mm": hx(out.support?.zTopMM),
                                     "support_z_bottom_mm": hx(out.support?.zBottomMM)]]
        }
    }

    func write(to dir: URL) throws {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var tl = [String: Any]()
        for (k, v) in timings { tl[k] = stats(v) }
        tl["hub_store_arrive_per_frame"] = stats(hubArriveSec)
        let st = store.stats
        let hubStore: [String: Any] = ["arrived": st.nArrived, "stored_patch": st.nStoredPatch, "stored_full": st.nStoredFull,
                                       "skipped_low_el": st.nSkippedLowEl, "no_depth": st.nNoDepth, "bytes": st.bytes,
                                       "margin_mm": store.params.marginMM, "z_range_mm": [store.params.zLoMM, store.params.zHiMM]]
        let j: [String: Any] = ["tally": tally.mapValues { $0.json }, "outputs": perOutput, "timings": tl, "hub_store": hubStore,
                                "final_geometry": finalGeometry]
        try JSONSerialization.data(withJSONObject: j, options: [.prettyPrinted, .sortedKeys]).write(to: dir.appendingPathComponent("geometry_check.json"))
        try JSONSerialization.data(withJSONObject: finalGeometry, options: [.prettyPrinted, .sortedKeys]).write(to: dir.appendingPathComponent("final_geometry.json"))
        var s = "全局几何回放核对：\(sessionDir.lastPathComponent)\n\n逐项（相同数/总数，最大差）：\n"
        for k in tally.keys.sorted() {
            s += "  \(k)：\(tally[k]!.line)\n"
            for nte in tally[k]!.notes { s += "      \(nte)\n" }
        }
        s += "\n毂顶小块：到达 \(st.nArrived) 帧，存小块 \(st.nStoredPatch)，整张 \(st.nStoredFull)，仰角不够不存 \(st.nSkippedLowEl)，共 \(String(format: "%.1f", Double(st.bytes) / 1e6)) MB\n"
        s += "\n用时（中位 / p95 / 最大，ms）：\n"
        for k in tl.keys.sorted() {
            if let v = tl[k] as? [String: Double], let m = v["median_ms"] {
                s += String(format: "  %@：%.3f / %.3f / %.3f（%d 次）\n", k, m, v["p95_ms"]!, v["max_ms"]!, Int(v["n"]!))
            }
        }
        try s.write(to: dir.appendingPathComponent("geometry_check.txt"), atomically: true, encoding: .utf8)
        print(s)
    }
}
