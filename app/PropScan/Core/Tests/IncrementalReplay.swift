import CoreImage
import Foundation

// 增量重建器的命令行整段回放（2026-09-25，第二阶段第三批 D）。
// 按时间顺序把会话里的全部帧（只读）喂给 Core/Sources/Live/IncrementalReconstructor：帧头、深度、置信度、灰度图（默认 cv::imread，
// 与 Python 原型同一段解码；--gray imageio 改用 App 在积压时的解码），彩色图由重建器自己从 frames/ 的 JPEG 读回。
// 每 10 s 采集时间输出一次，结束时做严格收尾。结果（每次输出的 sections、compare、timeline.jsonl、timing.json）写到 --out。
// 给了 --python-timeline（原型的 timeline.jsonl）时逐次对照：阶段、各缓存新算与重算的帧数、桨高、保持、偏差、支撑物半径、视角数与汇总数；
// 最后按 Andy 9-25 定的线验收容差模式最终值与严格收尾：c/R 差 ≤ 0.15 个百分点、β 差 ≤ 0.15°、直径差 ≤ 0.2%、可信站差 ≤ 1。
// 另按"帧在它的采集时刻到达、重建一次只做一件事"推算每次输出算完的时刻（不跳过输出），与采集结束时刻比较。
// 用法见 run_incremental_replay.sh。

@main
struct IncrementalReplay {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        func flag(_ name: String) -> Bool {
            guard let i = args.firstIndex(of: name) else { return false }
            args.remove(at: i); return true
        }
        let outPath = opt("--out")
        let metallib = opt("--metallib")
        let model = opt("--prop-model")
        let refUIUC = opt("--ref-uiuc"), refPE0 = opt("--ref-pe0")
        let uiucRoot = opt("--uiuc-root"), pe0Root = opt("--pe0-root")
        let pyTimeline = opt("--python-timeline")
        let limit = opt("--limit").flatMap { Int($0) }
        let cvThreads = opt("--threads").flatMap { Int32($0) }
        let searchThreads = opt("--search-threads").flatMap { Int($0) }
        let grayMode = opt("--gray") ?? "opencv"
        let colourMode = opt("--colour") ?? "imageio"
        let pixels = flag("--pixels")
        let resolveTwice = flag("--resolve-twice")
        let noStrict = flag("--no-strict")
        let label = opt("--label") ?? ""
        let coverage = opt("--coverage")
        guard let sessionPath = args.first, let outPath, let metallib else {
            print("用法：IncrementalReplay <会话目录> --out <目录> --metallib <路径> [--prop-model 型号] [--ref-uiuc 文件] [--ref-pe0 文件] "
                  + "[--uiuc-root 目录] [--pe0-root 目录] [--python-timeline timeline.jsonl] [--limit 帧数] [--threads N] [--search-threads N] "
                  + "[--gray opencv|imageio] [--colour imageio|opencv] [--pixels] [--no-strict] [--resolve-twice] [--label 名字] [--coverage 文件]")
            exit(2)
        }
        if let t = cvThreads { ps_opencv_set_num_threads(t) }
        let r = try Replay(session: URL(fileURLWithPath: sessionPath), out: URL(fileURLWithPath: outPath), metallib: URL(fileURLWithPath: metallib),
                           model: model, refUIUC: refUIUC, refPE0: refPE0, uiucRoot: uiucRoot, pe0Root: pe0Root, limit: limit,
                           searchThreads: searchThreads, grayMode: grayMode, colourMode: colourMode, pixels: pixels, noStrict: noStrict, label: label,
                           resolveTwice: resolveTwice, coverage: coverage)
        try r.run()
        if let p = pyTimeline { r.compare(pythonTimeline: URL(fileURLWithPath: p)) }
        r.write()
    }
}

func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func secs(_ t0: UInt64) -> Double { Double(now() - t0) / 1e9 }
func fmt(_ x: Double?, _ f: String = "%.4g") -> String { x.map { String(format: f, $0) } ?? "—" }
func loadAvg() -> String {
    var l = [Double](repeating: 0, count: 3)
    getloadavg(&l, 3)
    return String(format: "%.1f %.1f %.1f", l[0], l[1], l[2])
}

final class Replay {
    let dir: URL, out: URL
    let recon: IncrementalReconstructor
    let session: [(meta: FrameMeta, stem: URL)]
    let raw: [Int: RawFrameInfo]
    let grayMode: String
    var lines = [String]()
    var result = [String: Any]()
    // 推算的实时时间线
    var busyUntil = 0.0
    var outputFinish = [(tCap: Double, done: Double, strict: Bool)]()
    var ingestSeconds = [Double]()
    var readSeconds = [Double]()

    init(session dir: URL, out: URL, metallib: URL, model: String?, refUIUC: String?, refPE0: String?, uiucRoot: String?, pe0Root: String?,
         limit: Int?, searchThreads: Int?, grayMode: String, colourMode: String, pixels: Bool, noStrict: Bool, label: String,
         resolveTwice: Bool, coverage: String? = nil) throws {
        self.dir = dir
        self.out = out
        self.grayMode = grayMode
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json"))) as! [String: Any]
        let board = meta["board"] as! [String: Any]
        let mdl = model ?? (meta["prop_model"] as? String ?? "")
        var s = try FrameMeta.loadSession(dir)
        if let l = limit { s = Array(s.prefix(l)) }
        session = s
        raw = RawFrameInfo.load(sessionDir: dir)
        var p = IncrementalReconstructor.Params()
        p.library = .metallib(metallib)
        p.visionViaJPEG = !pixels
        p.strictFinal = !noStrict
        p.checkResolveRepeat = resolveTwice
        if let t = searchThreads { p.heightSearchThreads = t }
        let guess = ReferenceFiles.guess(model: mdl, pe0Root: pe0Root.map { URL(fileURLWithPath: $0) }, uiucRoot: uiucRoot.map { URL(fileURLWithPath: $0) })
        let uu = refUIUC.map { URL(fileURLWithPath: $0) } ?? guess.uiuc
        let pu = refPE0.map { URL(fileURLWithPath: $0) } ?? guess.pe0
        let t0 = now()
        recon = try IncrementalReconstructor(boardJSON: board, model: mdl, pe0: pu.flatMap { ReferenceFiles.loadPE0($0) },
                                             uiuc: uu.flatMap { ReferenceFiles.loadUIUC($0) }, outDir: out, params: p)
        let tInit = secs(t0)
        recon.pe0Path = pu?.path
        recon.uiucPath = uu?.path
        if colourMode == "opencv" {
            // 诊断：彩色图改用 cv::imread（与 Python 相同的解码）；Vision 仍用 ImageIO 解出的 CIImage
            recon.images.decoder = { u in
                var bgr: UnsafeMutablePointer<UInt8>? = nil
                var w: Int32 = 0, h: Int32 = 0
                guard ps_bm_imread_color(u.path, &bgr, &w, &h) == 1, let b = bgr else { return nil }
                let n = Int(w) * Int(h) * 3
                let p = UnsafeMutablePointer<UInt8>.allocate(capacity: n)
                p.update(from: b, count: n)
                free(b)
                guard let ci = CIImage(contentsOf: u) else { p.deallocate(); return nil }
                return ReconColourImage(width: Int(w), height: Int(h), rowBytes: Int(w) * 3, channels: 3, bgra: p, ci: ci)
            }
        }
        // 手机端桨高：与原型相同，读 coverage.json 的 board 一节，定下的时刻之后才用。
        // --coverage 另指文件（2026-10-11 加：Mac 收到的会话文件夹只有 coverage_mac.json，手机端的 coverage.json 在同名手机文件夹里）
        let covURL = coverage.map { URL(fileURLWithPath: $0) } ?? dir.appendingPathComponent("coverage.json")
        if let d = try? Data(contentsOf: covURL),
           let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any], let b = j["board"] as? [String: Any],
           let h = (b["prop_above_board_used_m"] as? NSNumber)?.doubleValue {
            recon.hPhoneMM = 1000.0 * h
            recon.hPhoneAtS = (b["settled_at_s"] as? NSNumber)?.doubleValue ?? 0.0
        }
        recon.log = { [weak self] s in self?.say(s) }
        say("增量重建器整段回放 \(label)：\(dir.path)")
        say("  型号 \(mdl)，标称半径 \(fmt(recon.RNominal)) mm；UIUC \(uu?.lastPathComponent ?? "无")，PE0 \(pu?.lastPathComponent ?? "无")")
        say("  帧 \(session.count)；手机端桨高 \(fmt(recon.hPhoneMM)) mm（\(fmt(recon.hPhoneAtS)) s 起）；灰度 \(grayMode)，彩色 \(colourMode)，Vision \(pixels ? "直接交像素" : "内存 JPEG")，"
            + "桨高搜索 \(p.heightSearchThreads) 线程，OpenCV \(ps_opencv_get_num_threads()) 线程")
        say("  建对象 \(String(format: "%.2f", tInit)) s（板判据 GPU 缓冲 \(recon.masker.gpuAllocatedBytes / 1_000_000) MB）；机器负载 \(loadAvg())")
        result["label"] = label
        result["session"] = dir.path
        result["n_frames"] = session.count
        result["init_s"] = tInit
    }

    func say(_ s: String) { print(s); lines.append(s) }

    func run() throws {
        let tStart = now()
        var t0Cap: Double? = nil
        for (k, (m, stem)) in session.enumerated() {
            let tr = now()
            let dData = try Data(contentsOf: stem.appendingPathExtension("depth"))
            let depth: [Float] = dData.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
            let cu = stem.appendingPathExtension("conf")
            let conf: [UInt8]? = FileManager.default.fileExists(atPath: cu.path) ? [UInt8](try Data(contentsOf: cu)) : nil
            let rk = raw[m.index]
            var gray: ReconGrayImage? = nil
            if grayMode == "opencv" && PerFrame.isTracked(m.poseArkit, rk?.tracking) {
                var g: UnsafeMutablePointer<UInt8>? = nil
                var w: Int32 = 0, h: Int32 = 0
                guard ps_imread_gray(stem.appendingPathExtension("jpg").path, &g, &w, &h) == 1, let gp = g else { fatalError("读不了 \(stem).jpg") }
                gray = ReconGrayImage(copying: gp, width: Int(w), height: Int(h), rowBytes: Int(w))
                free(gp)
            }
            readSeconds.append(secs(tr))
            if t0Cap == nil { t0Cap = m.tSec }
            let tCap = m.tSec - t0Cap!
            let ti = now()
            let before = recon.summaries.count
            // 与 App 的重建队列（autoreleaseFrequency: .workItem）相同：每帧一个自动释放池
            autoreleasepool { _ = recon.ingest(.init(meta: m, raw: rk, depth: depth, conf: conf, gray: gray, jpegURL: stem.appendingPathExtension("jpg"))) }
            let dt = secs(ti)
            ingestSeconds.append(dt)
            // 推算：帧在采集时刻 tCap 到达，重建一次只做一件事
            let start = max(tCap, busyUntil)
            busyUntil = start + dt
            if recon.summaries.count > before { outputFinish.append((tCap, busyUntil, false)) }
            if k % 500 == 0 { print("  帧 \(k)/\(session.count)，已用 \(String(format: "%.0f", secs(tStart))) s，负载 \(loadAvg())") }
        }
        let tEnd = session.isEmpty ? 0 : session[session.count - 1].meta.tSec - t0Cap!
        let n0 = recon.summaries.count
        let tf = now()
        let (fin, st) = autoreleasepool { recon.finish() }
        let dFin = secs(tf)
        let start = max(tEnd, busyUntil)
        // finish 里先做最后一次输出（可能没有），再严格收尾：按各自用时拆开
        var clock = start
        for s in recon.summaries[n0...] {
            clock += s.seconds
            outputFinish.append((s.tCaptureS, clock, s.strict))
        }
        let total = secs(tStart)
        say(String(format: "全部完成：墙钟 %.1f s（其中 finish %.1f s）；负载 %@", total, dFin, loadAvg()))
        result["wall_s"] = total
        result["t_capture_end_s"] = tEnd
        func sj(_ s: IncrementalReconstructor.OutputSummary?) -> Any {
            guard let s else { return NSNull() }
            return ["t": s.tCaptureS, "stage": s.stage, "strict": s.strict, "diameter_in": jv(s.diameterIn), "cR_uiuc": jv(s.cRUIUC),
                    "beta_uiuc": jv(s.betaUIUC), "cR_pe0": jv(s.cRPE0), "beta_pe0": jv(s.betaPE0),
                    "n_reliable": jv(s.nReliable), "n_band": jv(s.nBand), "height_mm": jv(s.heightMM),
                    "support_radius_mm": jv(s.supportRadiusMM), "n_views": jv(s.nViews), "seconds": s.seconds] as [String: Any]
        }
        result["final"] = sj(fin)
        result["strict"] = sj(st)
        // 推算的实时时间线
        let lags = outputFinish.filter { !$0.strict }.map { $0.done - $0.tCap }
        let lastDone = outputFinish.last?.done ?? busyUntil
        say(String(format: "推算（帧按采集时刻到达、不跳过输出）：采集结束 %.1f s；最后一次容差输出算完 %.1f s，严格收尾算完 %.1f s（比采集结束晚 %.1f s）；"
                   + "输出算完比对应采集时刻晚：中位 %.1f s，最大 %.1f s",
                   tEnd, outputFinish.filter { !$0.strict }.last?.done ?? .nan, lastDone, lastDone - tEnd, lags.isEmpty ? .nan : NP.median(lags), lags.max() ?? .nan))
        result["simulated"] = ["capture_end_s": tEnd, "last_tolerance_output_done_s": jv(outputFinish.filter { !$0.strict }.last?.done),
                               "strict_done_s": lastDone, "strict_done_after_capture_end_s": lastDone - tEnd,
                               "lag_median_s": lags.isEmpty ? NSNull() : NP.median(lags) as Any, "lag_max_s": jv(lags.max()),
                               "outputs": outputFinish.map { ["t": $0.tCap, "done": $0.done, "strict": $0.strict] }]
        let tm = recon.timerSummary()
        result["timers"] = tm
        result["counts"] = recon.counts
        result["peak_resident_mb"] = Double(recon.peakResidentBytes) / 1e6
        result["peak_metal_mb"] = Double(recon.peakMetalBytes) / 1e6
        result["image_decode"] = ["n": recon.images.nDecoded, "decode_s": recon.images.decodeSeconds, "wait_s": recon.images.waitSeconds,
                                  "prefetch_hits": recon.images.nPrefetchHits]
        say(String(format: "读画面：解码 %d 次，解码本身合计 %.1f s（含后台预取），重建等解码合计 %.1f s，预取命中 %d 次",
                   recon.images.nDecoded, recon.images.decodeSeconds, recon.images.waitSeconds, recon.images.nPrefetchHits))
        let ing = ingestSeconds.sorted()
        func q(_ a: [Double], _ p: Double) -> Double { a.isEmpty ? .nan : a[min(a.count - 1, Int((p * Double(a.count - 1)).rounded()))] }
        say(String(format: "内存：进程常驻峰值 %.0f MB，Metal 已分配峰值 %.0f MB，板判据 GPU 缓冲 %.0f MB，毂顶小块 %.0f MB",
                   Double(recon.peakResidentBytes) / 1e6, Double(recon.peakMetalBytes) / 1e6, Double(recon.masker.gpuAllocatedBytes) / 1e6,
                   Double(recon.geometry.hubStore.stats.bytes) / 1e6))
        say(String(format: "每帧 ingest（含到期的输出）：中位 %.1f ms，p95 %.1f ms；回放读文件（深度、置信度、cv::imread 灰度）中位 %.1f ms",
                   1000 * q(ing, 0.5), 1000 * q(ing, 0.95), 1000 * q(readSeconds.sorted(), 0.5)))
        for key in tm.keys.sorted() {
            let v = tm[key]!
            say(String(format: "  用时 %-44@ n=%5.0f 中位 %8.2f ms  p95 %8.2f ms  最大 %8.1f ms  合计 %7.1f s", key as NSString, v["n"]!, v["median_ms"]!,
                       v["p95_ms"]!, v["max_ms"]!, v["total_s"]!))
        }
        say("计数：" + recon.counts.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: "，"))
    }

    // ------------------------------------------------------------ 与 Python 原型每 10 s 输出的对照
    func compare(pythonTimeline url: URL) {
        guard let text = try? String(contentsOf: url, encoding: .utf8) else { say("读不了 \(url.path)"); return }
        let py = text.split(separator: "\n").compactMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any] }
        let sw = recon.timeline.filter { ($0["stage"] as? String) != "skipped_backlog" }
        say("")
        say("与 Python 原型逐次对照（\(url.lastPathComponent)：\(py.count) 次输出；Swift \(sw.count) 次）")
        let keys = ["picks_computed", "picks_recomputed", "height_masks_computed", "height_masks_recomputed", "vision_computed", "vision_recomputed",
                    "views_computed", "views_recomputed", "inset_changes"]
        say("  t(s)    严格 阶段(Py/Sw)              找桨帧 新算/重算    求桨高帧 新算/重算   Vision 新算/重算    视角 新算/重算   偏差变  桨高 Py/Sw(估计)            保持 Py/Sw   支撑物半径 Py/Sw  c/R% Py/Sw     β° Py/Sw      直径 Py/Sw        可信 Py/Sw")
        var rows = [[String: Any]]()
        var nSameStage = 0, nSameCounts = 0, nBoth = 0
        for (i, s) in sw.enumerated() {
            let st = s["strict"] as? Bool ?? false
            let n = s["n_frames"] as? Int ?? -1
            guard let p = py.first(where: { ($0["n_frames"] as? Int) == n && (($0["strict"] as? Bool) ?? false) == st }) else {
                say("  第 \(i) 次（帧 \(n)）Python 里没有对应的输出"); continue
            }
            nBoth += 1
            let cp = p["counts_delta"] as? [String: Any] ?? [:], cs = s["counts_delta"] as? [String: Any] ?? [:]
            func c(_ d: [String: Any], _ k: String) -> Int { (d[k] as? NSNumber)?.intValue ?? 0 }
            var countsSame = true
            var cells = [String]()
            for pair in [("picks_computed", "picks_recomputed"), ("height_masks_computed", "height_masks_recomputed"),
                         ("vision_computed", "vision_recomputed"), ("views_computed", "views_recomputed")] {
                let a = "\(c(cp, pair.0))/\(c(cp, pair.1))", b = "\(c(cs, pair.0))/\(c(cs, pair.1))"
                if a != b { countsSame = false }
                cells.append(a == b ? a : "\(a)≠\(b)")
            }
            let ia = c(cp, "inset_changes"), ib = c(cs, "inset_changes")
            if ia != ib { countsSame = false }
            if countsSame { nSameCounts += 1 }
            let sp = p["stage"] as? String ?? "", ss = s["stage"] as? String ?? ""
            if sp == ss { nSameStage += 1 }
            func d(_ x: Any?) -> Double? { (x as? NSNumber)?.doubleValue }
            let hp = p["height"] as? [String: Any], hs = s["height"] as? [String: Any]
            let op = p["hold"] as? [String: Any], os = s["hold"] as? [String: Any]
            func holdText(_ h: [String: Any]?) -> String {
                guard let h else { return "—" }
                if (h["changed"] as? Bool) == true { return "换" }
                return (h["held"] as? Bool) == true ? "保持" : "不保持"
            }
            let smp = p["summary"] as? [String: Any], sms = s["summary"] as? [String: Any]
            say(String(format: "  %6.1f  %@  %-28@ %-18@ %-18@ %-18@ %-16@ %d/%d   %@/%@ (%@/%@)   %@/%@   %@/%@   %@/%@   %@/%@   %@/%@   %@/%@",
                       d(s["t_capture_s"]) ?? .nan, st ? "是" : "否", "\(sp)/\(ss)" as NSString, cells[0] as NSString, cells[1] as NSString,
                       cells[2] as NSString, cells[3] as NSString, ia, ib,
                       fmt(d(hp?["used"]), "%.1f"), fmt(d(hs?["used"]), "%.1f"), fmt(d(op?["h_raw"]), "%.1f"), fmt(d(os?["h_raw"]), "%.1f"),
                       holdText(op), holdText(os), fmt(d(p["support_radius_mm"]), "%.1f"), fmt(d(s["support_radius_mm"]), "%.1f"),
                       fmt(d(smp?["cR_uiuc"]).map { 100 * $0 }, "%.3f"), fmt(d(sms?["cR_uiuc"]).map { 100 * $0 }, "%.3f"),
                       fmt(d(smp?["beta_uiuc"]), "%.3f"), fmt(d(sms?["beta_uiuc"]), "%.3f"),
                       fmt(d(smp?["diameter_in"]), "%.4f"), fmt(d(sms?["diameter_in"]), "%.4f"),
                       fmt(d(smp?["n_reliable"]), "%.0f"), fmt(d(sms?["n_reliable"]), "%.0f")))
            var row: [String: Any] = ["t": d(s["t_capture_s"]) ?? -1, "strict": st, "stage_py": sp, "stage_sw": ss, "counts_same": countsSame]
            for k in keys { row["py_" + k] = c(cp, k); row["sw_" + k] = c(cs, k) }
            row["h_used_py"] = jv(d(hp?["used"])); row["h_used_sw"] = jv(d(hs?["used"]))
            row["h_raw_py"] = jv(d(op?["h_raw"])); row["h_raw_sw"] = jv(d(os?["h_raw"]))
            row["inset_py"] = jv(d(p["inset_mm"])); row["inset_sw"] = jv(d(s["inset_mm"]))
            row["support_py"] = jv(d(p["support_radius_mm"])); row["support_sw"] = jv(d(s["support_radius_mm"]))
            row["summary_py"] = jv(smp); row["summary_sw"] = jv(sms)
            rows.append(row)
        }
        say("  阶段相同 \(nSameStage)/\(nBoth) 次；各缓存新算、重算帧数与偏差重解次数全同 \(nSameCounts)/\(nBoth) 次")
        result["per_output"] = rows
        result["same_stage"] = nSameStage
        result["same_counts"] = nSameCounts
        result["n_compared"] = nBoth
        // 验收：容差模式最终值、严格收尾
        func accept(_ name: String, _ p: [String: Any]?, _ s: IncrementalReconstructor.OutputSummary?) {
            guard let p, let sm = p["summary"] as? [String: Any], let s, let dS = s.diameterIn, let cS = s.cRUIUC, let bS = s.betaUIUC else {
                say("  \(name)：缺结果，无法验收"); result["accept_" + name] = ["ok": false, "reason": "missing"]; return
            }
            let cP = (sm["cR_uiuc"] as! NSNumber).doubleValue, bP = (sm["beta_uiuc"] as! NSNumber).doubleValue
            let dP = (sm["diameter_in"] as! NSNumber).doubleValue, rP = (sm["n_reliable"] as! NSNumber).intValue
            let dc = 100 * abs(cS - cP), db = abs(bS - bP), dd = 100 * abs(dS - dP) / dP, dr = abs((s.nReliable ?? 0) - rP)
            let ok = dc <= 0.15 && db <= 0.15 && dd <= 0.2 && dr <= 1
            say(String(format: "  验收 %@：c/R 对 UIUC Python %.4f%% / Swift %.4f%%（差 %.4f 个百分点）；β Python %.4f° / Swift %.4f°（差 %.4f°）；"
                       + "直径 %.4f / %.4f in（差 %.3f%%）；可信站 %d / %d（差 %d）→ %@",
                       name, 100 * cP, 100 * cS, dc, bP, bS, db, dP, dS, dd, rP, s.nReliable ?? -1, dr, ok ? "通过" : "不通过"))
            result["accept_" + name] = ["ok": ok, "dcR_pp": dc, "dbeta_deg": db, "ddiam_pct": dd, "dreliable": dr,
                                        "py": ["cR": cP, "beta": bP, "diameter_in": dP, "n_reliable": rP],
                                        "sw": ["cR": cS, "beta": bS, "diameter_in": dS, "n_reliable": s.nReliable ?? -1]]
        }
        let pyFinal = py.last(where: { ($0["strict"] as? Bool) != true && ($0["final"] as? Bool) == true })
        let pyStrict = py.last(where: { ($0["strict"] as? Bool) == true })
        let swFinal = recon.summaries.last(where: { !$0.strict && $0.final })
        let swStrict = recon.summaries.last(where: { $0.strict })
        accept("final", pyFinal, swFinal)
        accept("strict", pyStrict, swStrict)
    }

    func write() {
        try? (lines.joined(separator: "\n") + "\n").write(to: out.appendingPathComponent("replay_check.txt"), atomically: true, encoding: .utf8)
        let safe = IncrementalReconstructor.jsonSafe(result)
        if JSONSerialization.isValidJSONObject(safe), let d = try? JSONSerialization.data(withJSONObject: safe, options: [.prettyPrinted, .sortedKeys]) {
            try? d.write(to: out.appendingPathComponent("replay_check.json"))
        } else {
            print("replay_check.json 写不出（有不能写成 JSON 的值）")
        }
    }
}
