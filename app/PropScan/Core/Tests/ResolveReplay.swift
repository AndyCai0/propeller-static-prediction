import CryptoKit
import Foundation
import Metal

// Swift 重解（Core/Sources/Recon）的回放核对（2026-09-25，第二阶段第一批）。
//
// 输入：pipeline/tools/gpu/export_views.py --replay 导出的目录（含 export/replay/ 与原型的 final/sections.csv）。
// 做的事：
// 1. 读导出的 120 个视角（缓存条目的位图、K、T、尺寸）与全局几何，在 Mac 上用 Swift 重解一次，写出与 Python 同格式的 sections.csv；
// 2. 逐步与 Python 这一次重解的记录（trace.json）比较：支撑物区域、各视角距离图的 SHA-256（初建、置 NaN 之后、圆柱挪位之后）、
//    两次筛选留下的视角、粗外形的点、桨坐标系、叶尖、每次截面雕刻的场、每次外包轮廓、每次逐帧边界线求点；
// 3. 另用 Python 的原样输入重放每次截面雕刻、外包轮廓与边界线求点（不受上游末位差的影响），只看这一步本身是否相同；
// 4. 截面结果与 Python 逐站比较，按简报的通过线判断；量用时（第 1 次含上传位图，之后 --repeat 次复用位图）与内存。
// 用法见 run_resolve_replay.sh。

struct Fail: Error, CustomStringConvertible { let description: String }

func hexD(_ s: Any?) -> Double? {
    guard let s = s as? String, let u = UInt64(s, radix: 16) else { return nil }
    return Double(bitPattern: u)
}
func hexArr(_ a: Any?) -> [Double] { (a as? [Any] ?? []).map { hexD($0)! } }
/// 可选值写进 JSON：nil 写 null
func nz(_ x: Any?) -> Any { x ?? NSNull() }
func dstr(_ x: Double?) -> String { x.map { String(format: "%.6g", $0) } ?? "—" }

func sha256Canon(_ p: UnsafePointer<Float>, _ n: Int) -> String {
    var u = [UInt32](repeating: 0, count: n)
    for i in 0..<n {
        let f = p[i]
        u[i] = f.isNaN ? 0x7FC0_0000 : f.bitPattern
    }
    let d = u.withUnsafeBytes { SHA256.hash(data: $0) }
    return d.map { String(format: "%02x", $0) }.joined()
}

func sha256(_ a: [Float]) -> String { a.withUnsafeBufferPointer { sha256Canon($0.baseAddress!, a.count) } }

func rssMB() -> Double {
    var ru = rusage()
    getrusage(RUSAGE_SELF, &ru)
    return Double(ru.ru_maxrss) / 1e6
}

final class Report {
    var lines = [String]()
    var json = [String: Any]()
    func say(_ s: String) { print(s); lines.append(s) }
}

@main
struct ResolveReplay {
    static func main() {
        do { try run() } catch {
            print("出错：\(error)")
            exit(1)
        }
    }

    static func run() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        let metallib = opt("--metallib")
        let metalSrc = opt("--metal-source")
        let outDirArg = opt("--out")
        let repeats = Int(opt("--repeat") ?? "3") ?? 3
        let uiucPath = opt("--uiuc")
        guard let dirArg = args.first else {
            throw Fail(description: "用法：ResolveReplay <导出目录> [--metallib x.metallib | --metal-source kernels_sampling.metal] [--out 目录] [--repeat N] [--uiuc geom.txt]")
        }
        var exportDir = URL(fileURLWithPath: dirArg)
        var rdir = exportDir.appendingPathComponent("export/replay")
        if !FileManager.default.fileExists(atPath: rdir.appendingPathComponent("replay.json").path) {
            rdir = exportDir
            exportDir = exportDir.deletingLastPathComponent().deletingLastPathComponent()
        }
        let outDir = URL(fileURLWithPath: outDirArg ?? rdir.deletingLastPathComponent().appendingPathComponent("swift").path)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let R = Report()

        // ------------------------------------------------------------ 读数据
        let t0 = DispatchTime.now().uptimeNanoseconds
        let rj = try JSONSerialization.jsonObject(with: Data(contentsOf: rdir.appendingPathComponent("replay.json"))) as! [String: Any]
        let tj = try JSONSerialization.jsonObject(with: Data(contentsOf: rdir.appendingPathComponent("trace.json"))) as! [String: Any]
        let bits = try Data(contentsOf: rdir.appendingPathComponent("bits.bin"), options: .alwaysMapped)
        let regBin = try Data(contentsOf: rdir.appendingPathComponent("regions.bin"), options: .alwaysMapped)
        let trBin = try Data(contentsOf: rdir.appendingPathComponent("trace.bin"), options: .alwaysMapped)
        func sub(_ d: Data, _ o: Any?) -> Data { let a = o as! [Int]; return d.subdata(in: a[0]..<(a[0] + a[1])) }
        func int32s(_ d: Data) -> [Int32] { d.withUnsafeBytes { Array($0.bindMemory(to: Int32.self)) } }
        func floats(_ d: Data) -> [Float] { d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
        func doubles(_ d: Data) -> [Double] { d.withUnsafeBytes { Array($0.bindMemory(to: Double.self)) } }

        let vj = rj["views"] as! [[String: Any]]
        var inputs = [ReconViewInput]()
        var pyView = [Int: [String: Any]]()
        for v in vj {
            let k = v["k"] as! Int
            let rect = v["rect"] as! [Int]
            let ei = v["entry_info"] as? [String: Any] ?? [:]
            inputs.append(ReconViewInput(key: k, rect: (rect[0], rect[1], rect[2], rect[3]), maskBits: [UInt8](sub(bits, v["mask"])),
                                         unkBits: [UInt8](sub(bits, v["unk"])), K: hexArr(v["K_hex"]), Tcw: Mat4(hexArr(v["T_hex"])),
                                         hadSupport: v["had_sup"] as! Bool, entryAreaPx: ei["area_px"] as? Int))
            pyView[k] = v
            let sz = v["size"] as! [Int]
            if sz[0] != rect[0] + rect[2] || sz[1] != rect[1] + rect[3] { throw Fail(description: "视角 \(k) 的尺寸不是左上角对齐") }
        }
        let Ttw = Mat4(hexArr(rj["T_tw2_hex"]))
        var support: SupportCylinder? = nil
        if let sh = rj["support_hex"] as? [String: Any] {
            support = SupportCylinder(radiusMM: hexD(sh["radius_mm"])!, zTopMM: hexD(sh["z_top_mm"])!, zBottomMM: hexD(sh["z_bottom_mm"])!)
        }
        let geo = ResolveGeometry(Ttw: Ttw, Rcov: hexD(rj["R_cov_hex"])!, zMid: hexD(rj["z_mid_hex"])!, halfLen: hexD(rj["half_len_hex"])!,
                                  halfWid: hexD(rj["half_wid_hex"])!, hHull: hexD(rj["h_hull_hex"])!, support: support, Rnom: hexD(rj["R_nom_hex"]))
        var params = ResolveParams()
        params.silStepMM = rj["sil_step_mm"] as! Double
        params.silOutlierFrac = rj["sil_outlier_frac"] as! Double
        params.silTolPx = rj["sil_tol_px"] as! Double
        params.measuredRadius = rj["measured_radius"] as! Bool
        func ref(_ name: String) -> ReferenceTable? {
            guard let r = (rj["refs"] as? [String: Any])?[name] as? [String: Any] else { return nil }
            let rows = (r["rows_hex"] as! [[Any]]).map { a -> (Double, Double, Double) in
                let x = a.map { hexD($0)! }; return (x[0], x[1], x[2])
            }
            return ReferenceTable(name: name, rows: rows)
        }
        let pe0 = ref("pe0")
        var uiuc = ref("uiuc")
        // UIUC 表：Swift 自己读原文件，与 Python 读出的行比较
        let uiucFile = uiucPath ?? ((rj["ref_paths"] as? [String: Any])?["uiuc"] as? String)
        if let p = uiucFile, let txt = try? String(contentsOfFile: p, encoding: .utf8) {
            let mine = ReferenceTable.uiuc(text: txt)
            let same = uiuc != nil && mine.rows.count == uiuc!.rows.count
                && zip(mine.rows, uiuc!.rows).allSatisfy { $0.0 == $1.0 && $0.1 == $1.1 && $0.2 == $1.2 }
            R.say("UIUC 参照表：Swift 读 \(URL(fileURLWithPath: p).lastPathComponent) 得 \(mine.rows.count) 行，与 Python 读出的逐位相同：\(same)")
            R.json["uiuc_parse_same"] = same
            if same { uiuc = mine }
        }
        R.say("读回放数据 \(inputs.count) 个视角，用时 \(String(format: "%.2f", Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)) s；会话 \(rj["session"] as? String ?? "")")

        // ------------------------------------------------------------ GPU
        let src: ReconGPU.LibrarySource
        if let m = metallib { src = .metallib(URL(fileURLWithPath: m)) }
        else if let s = metalSrc { src = .source(try String(contentsOfFile: s, encoding: .utf8)) }
        else { throw Fail(description: "要给 --metallib 或 --metal-source") }
        let gpu = try ReconGPU(library: src)
        R.say("GPU：\(gpu.device.name)，着色器库：\(metallib != nil ? "离线编译 \(URL(fileURLWithPath: metallib!).lastPathComponent)" : "运行时编译源码")（\(String(format: "%.3f", gpu.libraryCompileSeconds)) s），倒角距离每线程组 \(gpu.chamferThreads) 线程")
        R.json["library"] = metallib != nil ? "metallib" : "source"

        // ------------------------------------------------------------ 第 1 次：带逐步核对
        var checks = [String: Any]()
        var sectionReplays = [String: Any]()
        let trace = SectionTrace(keepFields: true)
        let resolver = Resolver(gpu: gpu)
        resolver.params = params
        resolver.trace = trace
        let pyChords = tj["chord"] as! [[String: Any]]
        func replayChords(stage: String, views: [ReconView]) throws -> [String: Any] {
            var nSame = 0, nTot = 0, maxPos = 0.0, maxC = 0.0, maxB = 0.0, nNil = 0
            var bad = [String]()
            for (i, c) in pyChords.enumerated() where (c["stage"] as? String) == stage {
                nTot += 1
                let T = Mat4(hexArr(c["T_hex"]))
                let P = hexArr(c["P_hex"]), Q = hexArr(c["Q_hex"])
                let r = try SectionSolver.chordEndsByMedian(views, gpu: gpu, Tbp: T, z: hexD(c["z_hex"])!, P: (P[0], P[1]), Q: (Q[0], Q[1]),
                                                            reachMM: hexD(c["reach_mm_hex"])!, ds: c["ds"] as! Double, hMM: c["h_mm"] as! Double,
                                                            minSlope: c["min_slope"] as! Double, minViews: c["min_views"] as! Int,
                                                            fromOutside: c["from_outside"] as! Bool, huberMM: c["huber_mm"] as! Double,
                                                            huberMad: c["huber_mad"] as? Double, partial: c["partial"] as! Bool)
                let po = c["out_hex"] as? [String: Any]
                guard let o = r, let p = po else { if r == nil && po == nil { nSame += 1; nNil += 1 } else { bad.append("#\(i) 一边为空") }; continue }
                let pnP = p["n_P"] as! Int, pnQ = p["n_Q"] as! Int
                var ok = o.nP == pnP && o.nQ == pnQ
                func cmpXY(_ mine: (Double, Double)?, _ key: String) {
                    let py = p[key] as? [Any]
                    if (mine == nil) != (py == nil) { ok = false; return }
                    guard let m = mine, let q = py else { return }
                    let a = hexD(q[0])!, b = hexD(q[1])!
                    maxPos = max(maxPos, abs(m.0 - a), abs(m.1 - b))
                }
                cmpXY(o.Pxy, "P_xy"); cmpXY(o.Qxy, "Q_xy")
                if let pc = hexD(p["c_mm"]) { if let mc = o.cMM { maxC = max(maxC, abs(mc - pc)) } else { ok = false } }
                else if o.cMM != nil { ok = false }
                if let pb = hexD(p["beta_deg"]), let mb = o.betaDeg { maxB = max(maxB, abs(mb - pb)) }
                if ok { nSame += 1 } else if bad.count < 6 { bad.append("#\(i) n_P/n_Q Swift \(o.nP)/\(o.nQ) Python \(pnP)/\(pnQ)") }
            }
            return ["n": nTot, "counts_and_presence_same": nSame, "max_abs_xy_mm": maxPos, "max_abs_c_mm": maxC, "max_abs_beta_deg": maxB,
                    "n_none": nNil, "bad": bad]
        }
        resolver.checkpoint = { name, views in
            switch name {
            case "build":
                var regSame = 0, regBoth = 0, hashSame = 0, areaSame = 0
                var firstBad = [String]()
                for v in views {
                    let pv = pyView[v.key]!
                    let preg = (pv["region"] as? [Int]).map { int32s(sub(regBin, $0)) }
                    let mine = v.supportBits?.pack()
                    if preg == nil && mine == nil { regBoth += 1; regSame += 1 } else if preg == mine { regSame += 1 }
                    else if firstBad.count < 3 { firstBad.append("区域 k=\(v.key)") }
                    let h = sha256Canon(v.gpu.sdfPointer, v.gpu.W * v.gpu.H)
                    if h == pv["sdf_hash"] as? String { hashSame += 1 } else if firstBad.count < 6 { firstBad.append("距离图 k=\(v.key)") }
                    let pa = (pv["view_info"] as? [String: Any])?["area_px"] as? Int
                    if pa == v.areaPx { areaSame += 1 }
                }
                checks["build"] = ["n": views.count, "region_pack_same": regSame, "region_both_none": regBoth, "sdf_sha256_same": hashSame,
                                   "area_same": areaSame, "bad": firstBad]
                R.say("建距离图（初建，切掉支撑物区域）：支撑物区域 \(regSame)/\(views.count) 相同，距离图 SHA-256 \(hashSame)/\(views.count) 相同，掩码面积 \(areaSame)/\(views.count) 相同" + (firstBad.isEmpty ? "" : "；不同：\(firstBad)"))
            case "apply_support_mask":
                let ph = (tj["apply_support_mask"] as! [String: Any])["hash"] as! [String: String]
                var same = 0
                for v in views where ph[String(v.key)] == sha256Canon(v.gpu.sdfPointer, v.gpu.W * v.gpu.H) { same += 1 }
                checks["apply_support_mask"] = ["n": views.count, "sdf_sha256_same": same]
                R.say("支撑物区域置 NaN 之后：距离图 SHA-256 \(same)/\(views.count) 相同")
                let rp = try replayChords(stage: "tips", views: views)
                sectionReplays["tips_chords"] = rp
                R.say("叶尖定准的边界线求点（用 Python 的原样输入重放 \(rp["n"]!) 次）：视角数与有无结果相同 \(rp["counts_and_presence_same"]!)/\(rp["n"]!)，端点最大差 \(dstr(rp["max_abs_xy_mm"] as? Double)) mm")
            case "recentre_support":
                let rc = tj["recentre_support"] as! [String: Any]
                let ph = rc["hash"] as! [String: String]
                var same = 0
                for v in views where ph[String(v.key)] == sha256Canon(v.gpu.sdfPointer, v.gpu.W * v.gpu.H) { same += 1 }
                // 挪位后的支撑物区域：用 Swift 求出的两叶尖中点重算，与 Python 的比较
                let pyTw = hexArr(rc["T_wt_new_hex"])
                var regSame = 0, regN = 0
                if let sup = support, let tpw = resolver.lastTpw {
                    let M = Ttw * tpw.inverse()
                    var Ts = Mat4.identity; Ts[0, 3] = M[0, 3]; Ts[1, 3] = M[1, 3]
                    let TwtNew = Ttw.inverse() * Ts
                    checks["recentre_T_wt_new_max_abs_diff"] = zip(TwtNew.m, pyTw).map { abs($0 - $1) }.max() ?? 0
                    let regs = rc["regions"] as! [String: Any]
                    for v in views {
                        guard let pr = regs[String(v.key)] else { continue }
                        regN += 1
                        let mine = SupportRegion.compute(Tcw: v.T, K: v.K, size: v.size, Twt: TwtNew, support: sup)?.pack()
                        let py = (pr as? [Int]).map { int32s(sub(regBin, $0)) }
                        if mine == py { regSame += 1 }
                    }
                }
                checks["recentre_support"] = ["n": views.count, "sdf_sha256_same": same, "region_pack_same": regSame, "region_n": regN,
                                              "n_recentred_python": nz(rc["n"])]
                R.say("支撑物圆柱挪位之后：挪位区域 \(regSame)/\(regN) 相同，距离图 SHA-256 \(same)/\(views.count) 相同（T_wt_new 与 Python 最大差 \(dstr(checks["recentre_T_wt_new_max_abs_diff"] as? Double))）")
            default: break
            }
        }
        gpu.resetStats()
        // 位图上传到 GPU（每个视角第一次出现时做一次；边拍边算时在视角选中、逐帧掩码算好时就做）单独计时，各次重解都复用
        let tUp = DispatchTime.now().uptimeNanoseconds
        let allG = try allGPUViews(inputs: inputs, keep: [:], gpu: gpu)
        let uploadSec = Double(DispatchTime.now().uptimeNanoseconds - tUp) / 1e9
        let allocAfterUpload = gpu.device.currentAllocatedSize
        let tRun0 = DispatchTime.now().uptimeNanoseconds
        let (res, views, summary) = try resolver.solve(inputs, geometry: geo, pe0: pe0, uiuc: uiuc, existing: allG)
        let run1Wall = Double(DispatchTime.now().uptimeNanoseconds - tRun0) / 1e9
        let statsRun1 = gpu.stats
        let peak1 = gpu.peakAllocatedBytes
        let allocAfter1 = gpu.device.currentAllocatedSize
        R.say("阶段：\(res.stage.rawValue)")

        // ---- 筛选、粗外形、桨坐标系、叶尖
        let fa = tj["filter_area"] as! [String: Any], fs = tj["filter_span"] as! [String: Any]
        let areaSame = res.viewsAfterArea == (fa["out"] as! [Int]), spanSame = res.viewsAfterSpan == (fs["out"] as! [Int])
        let pyCov = fs["cover_hex"] as! [String: Any]
        var covSame = 0, covN = 0
        // 留下的视角：Swift 端 spanCover 与 Python 记下的覆盖比例按位比较
        checks["filter_area"] = ["same": areaSame, "n_out_swift": res.viewsAfterArea.count, "n_out_python": (fa["out"] as! [Int]).count]
        checks["filter_span"] = ["same": spanSame, "n_out_swift": res.viewsAfterSpan.count, "n_out_python": (fs["out"] as! [Int]).count]
        R.say("按面积筛：留下 \(res.viewsAfterArea.count) 个（Python \((fa["out"] as! [Int]).count)），相同 \(areaSame)；按展向筛：留下 \(res.viewsAfterSpan.count) 个（Python \((fs["out"] as! [Int]).count)），相同 \(spanSame)")
        for v in views {
            covN += 1
            let p = pyCov[String(v.key)]
            let pv = hexD(p)
            if (p is NSNull && v.spanCover == nil) || (pv != nil && v.spanCover == pv) { covSame += 1 }
        }
        checks["span_cover_same_kept"] = ["same": covSame, "n": covN]
        let ch = (tj["coarse_hull"] as! [[String: Any]]).last!
        let pyPts = doubles(sub(trBin, ch["pts"]))
        var hullSame = pyPts.count == 3 * res.coarseHullPoints.count
        if hullSame {
            for (i, p) in res.coarseHullPoints.enumerated() where p.0 != pyPts[3 * i] || p.1 != pyPts[3 * i + 1] || p.2 != pyPts[3 * i + 2] {
                hullSame = false; break
            }
        }
        checks["coarse_hull"] = ["n_swift": res.coarseHullPoints.count, "n_python": nz(ch["n_pts"]), "points_identical": hullSame,
                                 "calls_python": (tj["coarse_hull"] as! [Any]).count, "tol_px_swift": res.hullTolPx]
        R.say("粗外形：Swift \(res.coarseHullPoints.count) 个点，Python \(ch["n_pts"]!) 个，逐点相同 \(hullSame)")
        if let al = res.align {
            let pa = tj["align"] as! [String: Any]
            let dT = zip(al.Tpw.m, hexArr(pa["T_pw_hex"])).map { abs($0 - $1) }.max()!
            let dR = abs(al.R - hexD(pa["R_hex"])!)
            let pA = hexArr(pa["tipA_hex"]), pB = hexArr(pa["tipB_hex"])
            let dApex = max(abs(al.apexA.0 - pA[0]), abs(al.apexA.1 - pA[1]), abs(al.apexB.0 - pB[0]), abs(al.apexB.1 - pB[1]))
            let dh = abs(al.hTip - hexD(pa["h_tip_hex"])!)
            let p95 = hexD((pa["info_hex"] as! [String: Any])["hull_height_p95_mm"])!
            checks["align"] = ["T_pw_max_abs_diff": dT, "R_abs_diff_mm": dR, "apex_max_abs_diff_mm": dApex, "h_tip_abs_diff_mm": dh,
                               "hull_p95_same": al.hullHeightP95 == p95]
            R.say("粗外形定桨坐标系：T_pw 最大差 \(dstr(dT))，粗半径差 \(dstr(dR)) mm，叶尖最外点最大差 \(dstr(dApex)) mm，叶尖高度差 \(dstr(dh)) mm，高度 95% 分位相同 \(al.hullHeightP95 == p95)")
        }
        if let tp = res.tips {
            let pt = tj["refine_tips"] as! [String: Any]
            let rec = pt["rec"] as! [String: Any]
            let a = hexArr(pt["tipA_hex"]), b = hexArr(pt["tipB_hex"])
            let d = max(abs(tp.tipA.0 - a[0]), abs(tp.tipA.1 - a[1]), abs(tp.tipB.0 - b[0]), abs(tp.tipB.1 - b[1]))
            let nSame = tp.nA == rec["n_A"] as? Int && tp.nB == rec["n_B"] as? Int && tp.heightMM == rec["height_mm"] as? Double
            // 2026-09-26 并入改法 V8：高度是连续值，按十六进制位模式比；另比选中的一格与各格两端的可用视角
            let rh = pt["rec_hex"] as? [String: Any] ?? [:]
            let hBits = hexD(rh["height_mm"]).map { $0.bitPattern == tp.heightMM.bitPattern }
            let gBits = hexD(rh["height_grid_mm"]).map { $0.bitPattern == tp.heightGridMM.bitPattern }
            var candSame: Bool? = nil
            if let pc = rh["height_candidates"] as? [[String: Any]] {
                candSame = pc.count == tp.candidates.count && zip(pc, tp.candidates).allSatisfy { p, s in
                    hexD(p["height_mm"])?.bitPattern == s.heightMM.bitPattern && p["n_A"] as? Int == s.nA && p["n_B"] as? Int == s.nB
                }
            }
            checks["refine_tips"] = ["tip_max_abs_diff_mm": d, "n_and_height_same": nSame, "n_A": tp.nA, "n_B": tp.nB, "height_mm": tp.heightMM,
                                     "rule": tp.rule.rawValue, "height_grid_mm": tp.heightGridMM, "height_bits_same": nz(hBits),
                                     "height_grid_bits_same": nz(gBits), "candidates_same": nz(candSame),
                                     "candidates": tp.candidates.map { [$0.heightMM, Double($0.nA), Double($0.nB)] }]
            R.say("叶尖定准（\(tp.rule.rawValue)）：可用视角 A \(tp.nA)、B \(tp.nB)（Python \(rec["n_A"]!)、\(rec["n_B"]!)），高度 \(tp.heightMM) mm（Python \(rec["height_mm"]!)，位模式相同 \(hBits.map { "\($0)" } ?? "—")），"
                  + "峰所在的格 \(tp.heightGridMM) mm（相同 \(gBits.map { "\($0)" } ?? "—")），各格可用视角相同 \(candSame.map { "\($0)" } ?? "—")，叶尖最大差 \(dstr(d)) mm")
        }
        if let tpw = res.Tpw {
            let ps = tj["shift_prop_frame"] as! [String: Any]
            let dT = zip(tpw.m, hexArr(ps["T_pw_hex"])).map { abs($0 - $1) }.max()!
            let dR = abs(res.Rmeasured! - hexD(ps["R_hex"])!)
            checks["shift_prop_frame"] = ["T_pw_max_abs_diff": dT, "R_abs_diff_mm": dR]
            R.say("叶尖定准后的桨坐标系：T_pw 最大差 \(dstr(dT))，半径差 \(dstr(dR)) mm")
        }

        // ---- 截面：Swift 自己这一遍与 Python 逐次比较（上游有末位差时这里可能不同）
        let pyCarves = tj["carve"] as! [[String: Any]]
        var carveSameOwn = 0
        for (i, c) in trace.carves.enumerated() where i < pyCarves.count {
            if sha256(c.field) == pyCarves[i]["field_hash"] as? String { carveSameOwn += 1 }
        }
        let pyContours = tj["contour"] as! [[String: Any]]
        var contourSameOwn = 0
        for (i, c) in trace.contours.enumerated() where i < pyContours.count {
            let pc = pyContours[i]
            if let mine = c, let po = pc["pts"] as? [Int] {
                let p = doubles(sub(trBin, po))
                if p.count == 2 * mine.count && mine.enumerated().allSatisfy({ $0.element.0 == p[2 * $0.offset] && $0.element.1 == p[2 * $0.offset + 1] }) {
                    contourSameOwn += 1
                }
            } else if c == nil && pc["pts"] is NSNull { contourSameOwn += 1 }
        }
        checks["sections_own_pass"] = ["carve_n_swift": trace.carves.count, "carve_n_python": pyCarves.count, "carve_field_sha256_same": carveSameOwn,
                                       "contour_same": contourSameOwn, "chord_n_swift": trace.chords.filter { $0.stage == "sections" }.count,
                                       "chord_n_python": pyChords.filter { ($0["stage"] as? String) == "sections" }.count]
        R.say("各站位（Swift 自己这一遍）：截面雕刻 \(trace.carves.count) 次（Python \(pyCarves.count)），场的 SHA-256 相同 \(carveSameOwn)；外包轮廓逐点相同 \(contourSameOwn)/\(min(trace.contours.count, pyContours.count))")

        // ---- 截面：用 Python 的原样输入重放每次雕刻、取轮廓、边界线求点
        var carveSame = 0, seenSame = 0
        for c in pyCarves {
            let T = Mat4(hexArr(c["T_hex"]))
            let xr = hexArr(c["x_rng_hex"]), yr = hexArr(c["y_rng_hex"])
            let (field, xs, ys, nSeen) = try SectionSolver.carveSlice(views, gpu: gpu, Tbp: T, z: hexD(c["z_hex"])!, xRng: (xr[0], xr[1]), yRng: (yr[0], yr[1]),
                                                                       step: c["step"] as! Double, outliers: c["outliers"] as! Int, tolPx: c["tol_px"] as! Double,
                                                                       edgeMarginPx: c["edge_margin_px"] as! Int, minSeenFrac: c["min_seen_frac"] as! Double)
            let shape = c["shape"] as! [Int]
            if shape == [xs.count, ys.count] && sha256(field) == c["field_hash"] as? String { carveSame += 1 }
            if int32s(sub(trBin, c["n_seen"])) == nSeen { seenSame += 1 }
        }
        var contourSame = 0
        for (i, c) in pyCarves.enumerated() where i < pyContours.count {
            let xr = hexArr(c["x_rng_hex"]), yr = hexArr(c["y_rng_hex"])
            let step = c["step"] as! Double
            let xs = NP.arange(xr[0], xr[1] + 1e-9, step), ys = NP.arange(yr[0], yr[1] + 1e-9, step)
            let field = floats(sub(trBin, c["field"]))
            let mine = SectionSolver.pickContourLargest(field, xs: xs, ys: ys)
            let pc = pyContours[i]
            if let m = mine, let po = pc["pts"] as? [Int] {
                let p = doubles(sub(trBin, po))
                if p.count == 2 * m.count && m.enumerated().allSatisfy({ $0.element.0 == p[2 * $0.offset] && $0.element.1 == p[2 * $0.offset + 1] }) {
                    contourSame += 1
                }
            } else if mine == nil && pc["pts"] is NSNull { contourSame += 1 }
        }
        let secCh = try replayChords(stage: "sections", views: views)
        sectionReplays["carve"] = ["n": pyCarves.count, "field_sha256_same": carveSame, "n_seen_same": seenSame]
        sectionReplays["contour"] = ["n": pyCarves.count, "points_identical": contourSame]
        sectionReplays["sections_chords"] = secCh
        R.say("用 Python 的原样输入重放：截面雕刻 \(pyCarves.count) 次，场 SHA-256 相同 \(carveSame)、看到的视角数相同 \(seenSame)；外包轮廓（用 Python 的场）逐点相同 \(contourSame)/\(pyCarves.count)")
        R.say("用 Python 的原样输入重放：各站位边界线求点 \(secCh["n"]!) 次，视角数与有无结果相同 \(secCh["counts_and_presence_same"]!)，端点最大差 \(dstr(secCh["max_abs_xy_mm"] as? Double)) mm，弦长最大差 \(dstr(secCh["max_abs_c_mm"] as? Double)) mm，β 最大差 \(dstr(secCh["max_abs_beta_deg"] as? Double))°")
        R.json["checks"] = checks
        R.json["replays_with_python_inputs"] = sectionReplays

        // ------------------------------------------------------------ 截面结果与 Python 比较
        let csv = ReconReport.sectionsCSV(res.rows)
        try csv.write(to: outDir.appendingPathComponent("sections.csv"), atomically: true, encoding: .utf8)
        let pyCSVPath = exportDir.appendingPathComponent("final/sections.csv")
        let pyCSV = (try? String(contentsOf: pyCSVPath, encoding: .utf8)) ?? ""
        let csvSame = csv == pyCSV
        R.json["sections_csv_identical"] = csvSame
        R.say("sections.csv 与 Python（\(pyCSVPath.path)）逐字节相同：\(csvSame)")
        let pyRows = (tj["result"] as! [String: Any])["rows_hex"] as! [[String: Any]]
        let pyRowsPlain = (tj["result"] as! [String: Any])["rows"] as! [[String: Any]]
        var stRows = [[String: Any]]()
        var fieldDiffs = 0, fieldTotal = 0
        var diffByKey = [String: (Int, Double, Double)]()     // 字段 → (不同的站数, 最大绝对差, 最大相对差)；非浮点的不同记 inf
        R.say("逐站差（Swift − Python；c/R 差按百分点，β 差按度）：")
        R.say(" r/R |  c/R Py   c/R Sw   差pp  |  β Py    β Sw    差°  |  βA 差°  βB 差° | 可信 Py/Sw")
        for (i, r) in res.rows.enumerated() where i < pyRows.count {
            let p = pyRows[i], pp = pyRowsPlain[i]
            func pv(_ k: String) -> Double? { hexD(p[k]) }
            func sv(_ k: String) -> Double? { r[k]?.double }
            func df(_ k: String) -> Double? { if let a = sv(k), let b = pv(k) { return a - b }; return nil }
            let keys = Set(r.keys).union(p.keys)
            for k in keys {
                fieldTotal += 1
                let a = r[k] ?? .null
                let b = p[k]
                var same: Bool
                switch a {
                case .null: same = b == nil || b is NSNull
                case .d(let x): same = hexD(b) == x
                case .i(let x): same = (b as? Int) == x
                case .b(let x): same = (b as? Bool) == x
                case .s(let x): same = (b as? String) == x
                }
                if !same {
                    fieldDiffs += 1
                    var e = diffByKey[k] ?? (0, 0.0, 0.0)
                    e.0 += 1
                    if case .d(let x) = a, let y = hexD(b) {
                        e.1 = max(e.1, abs(x - y))
                        e.2 = max(e.2, abs(x - y) / max(abs(y), 1e-300))
                    } else { e.1 = .infinity }
                    diffByKey[k] = e
                }
            }
            let relP = pp["ab_reliable"] as? Bool, relS = r["ab_reliable"]?.bool
            let e: [String: Any] = ["r_R": r["r_R"]!.double!, "c_R_py": nz(pv("c_R")), "c_R_sw": nz(sv("c_R")), "d_c_R": nz(df("c_R")),
                                    "beta_py": nz(pv("beta_deg")), "beta_sw": nz(sv("beta_deg")), "d_beta": nz(df("beta_deg")),
                                    "d_beta_A": nz(df("beta_deg_A_sil")), "d_beta_B": nz(df("beta_deg_B_sil")),
                                    "d_c_R_A": nz(df("c_R_A_sil")), "d_c_R_B": nz(df("c_R_B_sil")),
                                    "reliable_py": nz(relP), "reliable_sw": nz(relS)]
            stRows.append(e)
            func f(_ x: Double?, _ w: Int, _ p: Int) -> String { x.map { String(format: "%\(w).\(p)f", $0) } ?? String(repeating: " ", count: w - 1) + "—" }
            R.say(String(format: "%4.2f", r["r_R"]!.double!) + " | " + f(pv("c_R"), 7, 4) + "  " + f(sv("c_R"), 7, 4) + "  " + f(df("c_R").map { $0 * 100 }, 6, 3)
                  + " | " + f(pv("beta_deg"), 6, 2) + "  " + f(sv("beta_deg"), 6, 2) + "  " + f(df("beta_deg"), 6, 3)
                  + " | " + f(df("beta_deg_A_sil"), 6, 3) + "  " + f(df("beta_deg_B_sil"), 6, 3)
                  + " | " + "\(relP.map { $0 ? "是" : "否" } ?? "—")/\(relS.map { $0 ? "是" : "否" } ?? "—")")
        }
        R.json["stations"] = stRows
        R.json["row_fields"] = ["total": fieldTotal, "different": fieldDiffs]
        R.say("各站位字段：共 \(fieldTotal) 个，与 Python 按位不同 \(fieldDiffs) 个")
        let maxAbs = diffByKey.values.map { $0.1 }.max() ?? 0, maxRel = diffByKey.values.map { $0.2 }.max() ?? 0
        let nonFloat = diffByKey.filter { $0.value.1.isInfinite }.map { $0.key }.sorted()
        R.say("  按位不同的字段都是浮点末位差：最大绝对差 \(dstr(maxAbs))，最大相对差 \(dstr(maxRel))" + (nonFloat.isEmpty ? "；类型或有无不同的字段没有" : "；类型或有无不同的字段：\(nonFloat)"))
        R.json["row_field_diffs_by_key"] = Dictionary(uniqueKeysWithValues: diffByKey.map { ($0.key, ["n": $0.value.0, "max_abs": $0.value.1.isInfinite ? -1 : $0.value.1, "max_rel": $0.value.2]) })

        // ---- 汇总与通过线
        let psum = (tj["result"] as! [String: Any])["summary"] as! [String: Any]
        let pU = psum["vs_uiuc"] as! [String: Any], pP = psum["vs_pe0"] as! [String: Any]
        let pAB = psum["ab_quality"] as! [String: Any]
        let pyDia = (tj["rec_frame"] as! [String: Any])["diameter_in"] as! Double
        let s = summary!
        let dCR = abs((s.cRUIUC ?? .nan) - (pU["cR_median_abs_relerr"] as! Double)) * 100
        let dB = abs((s.betaUIUC ?? .nan) - (pU["beta_median_abs_diff_deg"] as! Double))
        let dDia = abs(res.diameterIn! - pyDia) / pyDia * 100
        let dRel = abs(s.nReliable - (pAB["n_reliable_stations"] as! Int))
        let pass = dCR <= 0.15 && dB <= 0.15 && dDia <= 0.2 && dRel <= 1
        R.say("汇总（Swift / Python / 差 / 通过线）：")
        R.say(String(format: "  c/R 对 UIUC 中位误差  %.4f%% / %.4f%% / %.4f 个百分点 / ≤ 0.15", (s.cRUIUC ?? .nan) * 100, (pU["cR_median_abs_relerr"] as! Double) * 100, dCR))
        R.say(String(format: "  β 对 UIUC 中位差      %.4f° / %.4f° / %.4f° / ≤ 0.15°", s.betaUIUC ?? .nan, pU["beta_median_abs_diff_deg"] as! Double, dB))
        R.say(String(format: "  直径                  %.4f in / %.4f in / %.4f%% / ≤ 0.2%%", res.diameterIn!, pyDia, dDia))
        R.say("  可信站（r/R 0.35–0.85） \(s.nReliable)/\(s.nBand) / \(pAB["n_reliable_stations"]!)/\(pAB["n_stations"]!) / \(dRel) / ≤ 1")
        R.say(String(format: "  （参考）c/R 对 PE0 %.4f%% / %.4f%%，β 对 PE0 %.4f° / %.4f°", (s.cRPE0 ?? .nan) * 100, (pP["cR_median_abs_relerr"] as! Double) * 100,
                     s.betaPE0 ?? .nan, pP["beta_median_abs_diff_deg"] as! Double))
        R.say("  通过线：\(pass ? "全部通过" : "有不通过的项")")
        R.json["summary"] = ["swift": ["cR_uiuc": nz(s.cRUIUC), "beta_uiuc": nz(s.betaUIUC), "cR_pe0": nz(s.cRPE0), "beta_pe0": nz(s.betaPE0),
                                       "n_reliable": s.nReliable, "n_band": s.nBand, "diameter_in": nz(res.diameterIn), "ab_beta_median": nz(s.abBeta),
                                       "unconverged": s.unconverged],
                             "python": ["cR_uiuc": nz(pU["cR_median_abs_relerr"]), "beta_uiuc": nz(pU["beta_median_abs_diff_deg"]),
                                        "cR_pe0": nz(pP["cR_median_abs_relerr"]), "beta_pe0": nz(pP["beta_median_abs_diff_deg"]),
                                        "n_reliable": nz(pAB["n_reliable_stations"]), "diameter_in": pyDia],
                             "diff": ["cR_uiuc_pp": dCR, "beta_uiuc_deg": dB, "diameter_pct": dDia, "n_reliable": dRel], "pass": pass]

        // ------------------------------------------------------------ 用时
        func fmtT(_ t: [(String, Double)]) -> String { t.map { "\($0.0) \(String(format: "%.3f", $0.1))" }.joined(separator: "，") }
        let tot1 = res.timings.reduce(0) { $0 + $1.1 }
        R.say(String(format: "上传 %d 个视角的位图到 GPU：%.3f s（不计入下面的重解用时）", allG.count, uploadSec))
        R.say("用时（第 1 次；不含核对）：合计 \(String(format: "%.3f", tot1)) s：\(fmtT(res.timings))")
        R.say("  其中截面雕刻 \(trace.nCarve) 次 \(String(format: "%.3f", trace.carveSeconds)) s，边界线求点 \(trace.nChord) 次 \(String(format: "%.3f", trace.chordSeconds)) s，外包轮廓 \(String(format: "%.3f", trace.contourSeconds)) s")
        var runs = [[String: Any]]()
        runs.append(["run": 1, "upload_s": uploadSec, "total_s": tot1, "steps": Dictionary(uniqueKeysWithValues: res.timings), "wall_s_incl_checks": run1Wall,
                     "gpu_ms": statsRun1.gpuMs, "host_ms": statsRun1.hostMs, "calls": statsRun1.calls,
                     "carve_s": trace.carveSeconds, "chord_s": trace.chordSeconds, "contour_s": trace.contourSeconds])
        var sameAcross = true
        var allocAfterRuns = [allocAfter1]
        for rix in 0..<repeats {
            let r2 = Resolver(gpu: gpu)
            r2.params = params
            let tr2 = SectionTrace()
            r2.trace = tr2
            gpu.resetStats()
            let (res2, _, _) = try r2.solve(inputs, geometry: geo, pe0: pe0, uiuc: uiuc, existing: allG)
            let tot = res2.timings.reduce(0) { $0 + $1.1 }
            let st = gpu.stats
            allocAfterRuns.append(gpu.device.currentAllocatedSize)
            if ReconReport.sectionsCSV(res2.rows) != csv { sameAcross = false }
            R.say("用时（第 \(rix + 2) 次）：合计 \(String(format: "%.3f", tot)) s：\(fmtT(res2.timings))；截面雕刻 \(String(format: "%.3f", tr2.carveSeconds)) s，边界线 \(String(format: "%.3f", tr2.chordSeconds)) s，轮廓 \(String(format: "%.3f", tr2.contourSeconds)) s")
            runs.append(["run": rix + 2, "total_s": tot, "steps": Dictionary(uniqueKeysWithValues: res2.timings), "gpu_ms": st.gpuMs, "host_ms": st.hostMs,
                         "calls": st.calls, "carve_s": tr2.carveSeconds, "chord_s": tr2.chordSeconds, "contour_s": tr2.contourSeconds])
        }
        R.say("\(repeats + 1) 次运行的 sections.csv 相同：\(sameAcross)")
        var gpuSum = [String]()
        for (k, v) in statsRun1.gpuMs.sorted(by: { $0.key < $1.key }) {
            gpuSum.append("\(k) \(statsRun1.calls[k] ?? 0) 次 GPU \(String(format: "%.0f", v)) ms / 宿主 \(String(format: "%.0f", statsRun1.hostMs[k] ?? 0)) ms")
        }
        R.say("GPU 分项（第 1 次）：" + gpuSum.joined(separator: "；"))
        var sdfBytes = 0, bitBytes = 0
        for g in allG.values { sdfBytes += g.sdfBytes; bitBytes += 2 * ((g.W * g.H + 7) / 8) }
        R.say(String(format: "内存：距离图（float32，rect）%.2f GB，位图 %.0f MB；Metal 已分配：上传位图后 %.2f GB，第 1 次重解中峰值 %.2f GB、刚结束时 %.2f GB，最后一次重解中峰值 %.2f GB；进程常驻内存峰值 %.2f GB",
                     Double(sdfBytes) / 1e9, Double(bitBytes) / 1e6, Double(allocAfterUpload) / 1e9, Double(peak1) / 1e9, Double(allocAfter1) / 1e9,
                     Double(gpu.peakAllocatedBytes) / 1e9, rssMB() / 1e3))
        R.say("每次重解结束时 Metal 已分配（GB）：" + allocAfterRuns.map { String(format: "%.2f", Double($0) / 1e9) }.joined(separator: "、"))
        R.json["metal_allocated_after_each_run"] = allocAfterRuns
        R.json["timing"] = runs
        R.json["repeat_identical"] = sameAcross
        R.json["memory"] = ["sdf_bytes": sdfBytes, "bits_bytes": bitBytes, "metal_allocated_after_upload": allocAfterUpload, "metal_peak_allocated_bytes_run1": peak1, "metal_allocated_after_run1": allocAfter1,
                            "metal_peak_allocated_bytes_warm_run": gpu.peakAllocatedBytes,
                            "peak_rss_mb": rssMB()]
        R.json["python_solve_s_cpu"] = nz(tj["solve_sec"])
        let jd = try JSONSerialization.data(withJSONObject: R.json, options: [.prettyPrinted, .sortedKeys])
        try jd.write(to: outDir.appendingPathComponent("replay_check.json"))
        try R.lines.joined(separator: "\n").write(to: outDir.appendingPathComponent("replay_check.txt"), atomically: true, encoding: .utf8)
        R.say("写出：\(outDir.path)/sections.csv、replay_check.json、replay_check.txt")
    }

    /// 全部输入视角的 GPU 数据（已有的复用，筛掉的那些新建），供复用位图的重复运行。
    static func allGPUViews(inputs: [ReconViewInput], keep: [Int: ReconGPUView], gpu: ReconGPU) throws -> [Int: ReconGPUView] {
        var out = keep
        for inp in inputs where out[inp.key] == nil {
            out[inp.key] = try inp.maskBits.withUnsafeBytes { mb in
                try inp.unkBits.withUnsafeBytes { ub in
                    try gpu.makeView(id: inp.key, rect: (inp.rect.x0, inp.rect.y0, inp.rect.w, inp.rect.h), maskBits: mb, unkBits: ub)
                }
            }
        }
        return out
    }
}
