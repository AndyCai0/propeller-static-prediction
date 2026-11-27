import Compression
import CryptoKit
import Foundation

// 板判据掩码的回放核对（2026-09-25，第二阶段第三批 B：移植清单第 10、13、14 项）。
// 读 tools/export_boardmask.py 导出的每次调用（输入：帧的 JPEG、位姿、内参、缩放、rect、角点、roi、table_roi、Vision 掩码；
// 输出：掩码、"不知道"区域、区域图、记录），用 Core/Sources/BoardMask 的 Swift 版重算，逐像素比较。
// 输入与 Python 相同（同一张 JPEG 由同一个 OpenCV 版本解码，位姿与角点取 Python 的 float64 位模式），所以期望逐像素相同；
// 不同的地方列出像素数、是否都在 Python 掩码的边界上（3×3 邻域里两种值都有）与外接矩形。
// 用法：见 run_boardmask_replay.sh。输出 <out>/boardmask_check.json 与 boardmask_check.txt。

@main
struct BoardMaskReplay {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        let metal = opt("--metal")
        let outDir = opt("--out")
        let limit = opt("--limit").flatMap { Int($0) }
        let usages = opt("--usage")?.split(separator: ",").map(String.init)
        let threads = opt("--threads").flatMap { Int32($0) }
        let undist = opt("--undistort-check")          // "k1,k2" 与 Python 算的 SHA-256 一起：见 run_boardmask_replay.sh
        let undistSha = opt("--undistort-sha")
        let metallib = opt("--metallib")                // 用 Xcode 离线编好的 default.metallib 代替运行时编译
        guard let exportDir = args.first, let metal, let outDir else {
            print("用法：BoardMaskReplay <导出目录> --metal <kernels_boardmask.metal> --out <目录> [--limit N] [--usage pick,height,view] [--threads N]")
            exit(2)
        }
        if let t = threads { ps_opencv_set_num_threads(t) }
        let r = try Replay(export: URL(fileURLWithPath: exportDir), metal: URL(fileURLWithPath: metal), metallib: metallib.map { URL(fileURLWithPath: $0) },
                           limit: limit, usages: usages)
        if let u = undist, let s = undistSha { try r.undistortCheck(u, expectSha: s) }
        try r.run()
        try r.write(to: URL(fileURLWithPath: outDir))
    }
}

func hexD(_ s: Any?) -> Double? {
    guard let s = s as? String, let u = UInt64(s, radix: 16) else { return nil }
    return Double(bitPattern: u)
}
func hexA(_ a: Any?) -> [Double]? { (a as? [Any])?.map { hexD($0)! } }
func nowNs() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

/// .bin：若干块，每块 8 字节名字、8 字节原始长度、8 字节压缩后长度（小端）、原始 deflate 数据
func readBlocks(_ url: URL) throws -> [String: [UInt8]] {
    let d = try Data(contentsOf: url)
    var out: [String: [UInt8]] = [:]
    var o = 0
    while o + 24 <= d.count {
        let name = String(decoding: d[o..<(o + 8)], as: UTF8.self).trimmingCharacters(in: .whitespaces)
        let raw = d[(o + 8)..<(o + 16)].withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let comp = d[(o + 16)..<(o + 24)].withUnsafeBytes { $0.loadUnaligned(as: UInt64.self) }
        let src = [UInt8](d[(o + 24)..<(o + 24 + Int(comp))])
        var dst = [UInt8](repeating: 0, count: max(Int(raw), 1))
        let got = compression_decode_buffer(&dst, Int(raw), src, src.count, nil, COMPRESSION_ZLIB)
        guard got == Int(raw) else { throw BoardMaskError("解压 \(name) 得到 \(got) 字节，应为 \(raw)") }
        out[name] = Array(dst.prefix(Int(raw)))
        o += 24 + Int(comp)
    }
    return out
}

func unpackBits(_ b: [UInt8], _ n: Int) -> [UInt8] {
    var out = [UInt8](repeating: 0, count: n)
    for i in 0..<n { out[i] = (b[i >> 3] >> (7 - UInt8(i & 7))) & 1 }
    return out
}

/// 两张 0/1 图（w × h）的不同：个数、都在 ref 的边界上（3×3 邻域里 ref 两种值都有）的个数、外接矩形
func diffStats(_ a: [UInt8], _ ref: [UInt8], w: Int, h: Int) -> [String: Any] {
    var n = 0, onEdge = 0
    var bx0 = Int.max, by0 = Int.max, bx1 = -1, by1 = -1
    for y in 0..<h {
        for x in 0..<w {
            let i = y * w + x
            if (a[i] != 0) == (ref[i] != 0) { continue }
            n += 1
            bx0 = min(bx0, x); by0 = min(by0, y); bx1 = max(bx1, x); by1 = max(by1, y)
            var has0 = false, has1 = false
            for dy in -1...1 { for dx in -1...1 {
                let xx = x + dx, yy = y + dy
                if xx < 0 || yy < 0 || xx >= w || yy >= h { continue }
                if ref[yy * w + xx] != 0 { has1 = true } else { has0 = true }
            } }
            if has0 && has1 { onEdge += 1 }
        }
    }
    var r: [String: Any] = ["n": n]
    if n > 0 { r["on_ref_edge"] = onEdge; r["bbox"] = [bx0, by0, bx1, by1] }
    return r
}

final class Replay {
    let export: URL
    let calls: [[String: Any]]
    let root: [String: Any]
    let masker: BoardMasker
    let metalURL: URL
    var rows: [[String: Any]] = []
    var imgCache: (String, UnsafeMutablePointer<UInt8>, Int, Int)?
    var timings: [String: [String: [Double]]] = [:]       // 用法 → 分项 → 每次（毫秒）
    var pyTimings: [String: [String: [Double]]] = [:]
    var readMs: [String: [Double]] = [:]
    var loadInfo: [String: Any] = [:]

    init(export: URL, metal: URL, metallib: URL?, limit: Int?, usages: [String]?) throws {
        self.export = export
        metalURL = metal
        let js = try JSONSerialization.jsonObject(with: Data(contentsOf: export.appendingPathComponent("boardmask/calls.json"))) as! [String: Any]
        root = js
        var cs = (js["calls"] as! [[String: Any]])
        if let u = usages { cs = cs.filter { u.contains($0["usage"] as! String) } }
        if let l = limit { cs = Array(cs.prefix(l)) }
        calls = cs
        let board = js["board"] as! [String: Any]
        let sceneInfo = js["scene"] as! [String: Any]
        let t0 = nowNs()
        let scene = try BoardMaskScene(boardJSON: board, backgroundGray: (sceneInfo["background_gray_setting"] as? NSNumber)?.doubleValue)
        let tScene = Double(nowNs() - t0) / 1e6
        let src = try String(contentsOf: metal, encoding: .utf8)
        masker = try BoardMasker(scene: scene, library: metallib.map { .metallib($0) } ?? .source(src))
        loadInfo = ["scene_build_ms": tScene, "metal_compile_s": masker.libraryCompileSeconds, "gpu_blur_matches_opencv": masker.gpuBlurMatchesOpenCV, "library": metallib?.path ?? "runtime_source",
                    "opencv": String(cString: ps_opencv_version()), "opencv_threads": Int(ps_opencv_get_num_threads())]
        print("场景 \(scene.labelsW)×\(scene.labelsH)（\(String(format: "%.1f", tScene)) ms），着色器编译 \(String(format: "%.2f", masker.libraryCompileSeconds)) s，"
              + "GPU 高斯模糊与 OpenCV 相同：\(masker.gpuBlurMatchesOpenCV)；调用 \(calls.count) 次")
    }

    func image(_ path: String) throws -> (UnsafeMutablePointer<UInt8>, Int, Int, Double) {
        if let c = imgCache, c.0 == path { return (c.1, c.2, c.3, 0) }
        if let c = imgCache { free(c.1) }
        var p: UnsafeMutablePointer<UInt8>? = nil
        var w: Int32 = 0, h: Int32 = 0
        let t = nowNs()
        guard ps_bm_imread_color(path, &p, &w, &h) == 1, let pp = p else { throw BoardMaskError("读不了 \(path)") }
        imgCache = (path, pp, Int(w), Int(h))
        return (pp, Int(w), Int(h), Double(nowNs() - t) / 1e6)
    }

    func run() throws {
        // 先按最大的一次分配好 GPU 缓冲，用时不含分配
        let maxN = calls.map { c -> Int in let s = c["shape"] as! [Int]; return s[0] * s[1] }.max() ?? 0
        let tR = nowNs()
        try masker.reserve(pixels: maxN)
        loadInfo["reserve_ms"] = Double(nowNs() - tR) / 1e6
        loadInfo["gpu_allocated_mb"] = Double(masker.gpuAllocatedBytes) / 1e6
        loadInfo["max_pixels"] = maxN
        var first = true
        for c in calls {
            let seq = c["seq"] as! Int
            let usage = c["usage"] as! String
            let shape = c["shape"] as! [Int]
            let h = shape[0], w = shape[1], n = h * w
            let blocks = try readBlocks(export.appendingPathComponent(String(format: "boardmask/calls/%05d.bin", seq)))
            let roi = unpackBits(blocks["roi"]!, n)
            let troi = blocks["troi"].map { unpackBits($0, n) }
            let ext = blocks["ext"].map { unpackBits($0, n) }
            let pyM = unpackBits(blocks["m"]!, n), pyU = unpackBits(blocks["unk"]!, n)
            let pyLab = blocks["lab"]!
            let (img, iw, ih, tRead) = try image(c["jpg"] as! String)
            if tRead > 0 { readMs[usage, default: []].append(tRead) }
            let T = hexA(c["T_cb"])!, K = hexA(c["K"])!
            let scale = hexD(c["scale"])!
            let rc = c["rect"] as! [Int]
            masker.setInset(hexD(c["inset_mm"])!)
            var det: BoardDetection? = nil
            if let d = c["detect"] as? [String: Any] {
                det = BoardDetection(ids: (d["ids"] as! [NSNumber]).map { $0.intValue }, corners: hexA(d["corners"])!)
            }
            let pattern = BoardMaskPattern(rawValue: c["pattern"] as! String)!
            let im = BoardMaskImage(base: UnsafePointer(img), width: iw, height: ih, rowBytes: iw * 3, channels: 3)
            let r = try autoreleasepool {
                try masker.mask(image: im, T_cb: T, K: K, scale: scale, detect: det, roi: roi, rect: (rc[0], rc[1], rc[2], rc[3]),
                                tableROI: troi, outsideMask: ext, pattern: pattern, wantLabels: true)
            }
            // 比较
            var row: [String: Any] = ["seq": seq, "usage": usage, "index": c["index"] ?? NSNull(), "shape": shape]
            let dm = diffStats(r.mask, pyM, w: w, h: h), du = diffStats(r.unknown, pyU, w: w, h: h)
            var labDiff = 0
            for i in 0..<n where r.labels![i] != pyLab[i] { labDiff += 1 }
            row["mask_diff"] = dm; row["unknown_diff"] = du; row["lab_diff_px"] = labDiff
            row["m_sum"] = [r.maskSum, c["m_sum"] as! Int]
            let infoDiff = compareInfo(r.info, c["info"] as! [String: Any])
            row["info_diff"] = infoDiff
            row["timing_swift"] = r.timing
            row["timing_python"] = ["wall_ms": c["wall_ms"] as! Double, "total_ms": (c["timing"] as! [String: Any])["total_ms"] as? Double ?? 0]
            row["first_call"] = first
            rows.append(row)
            if !first {
                for (k, v) in r.timing { timings[usage, default: [:]][k, default: []].append(v) }
                pyTimings[usage, default: [:]]["wall_ms", default: []].append(c["wall_ms"] as! Double)
                if let tt = c["timing"] as? [String: Any] {
                    for (k, v) in tt { if let d = v as? Double { pyTimings[usage, default: [:]][k, default: []].append(d) } }
                }
            }
            first = false
            let ok = (dm["n"] as! Int) == 0 && (du["n"] as! Int) == 0 && labDiff == 0 && infoDiff.isEmpty
            print(String(format: "  %@ %4d 帧 %5d  %4d×%4d  Swift %6.1f ms  Python %6.1f ms  ", usage.padding(toLength: 6, withPad: " ", startingAt: 0), seq,
                         (c["index"] as? Int) ?? -1, w, h, r.timing["total"] ?? 0, c["wall_ms"] as! Double)
                  + (ok ? "相同" : "掩码不同 \(dm["n"]!)，不知道不同 \(du["n"]!)，区域图不同 \(labDiff)，记录不同 \(infoDiff)"))
        }
        if let c = imgCache { free(c.1); imgCache = nil }
    }

    func compareInfo(_ s: BoardMaskInfo, _ p: [String: Any]) -> [String] {
        var bad: [String] = []
        func num(_ v: Any?) -> Double? { (v as? NSNumber)?.doubleValue }
        func close(_ a: Double?, _ b: Double?, _ tol: Double) -> Bool {
            if a == nil && b == nil { return true }
            guard let a = a, let b = b else { return false }
            return abs(a - b) <= tol
        }
        // 改正场
        let pc = p["correction"] as? [String: Any]
        if (pc == nil) != (s.correction == nil) { bad.append("correction") }
        else if let pc = pc, let c = s.correction {
            if num(pc["n_corners"]).map({ Int($0) }) != c.nCorners { bad.append("correction.n_corners") }
            if !close(num(pc["rms_after_px"]), c.rmsAfterPx, 1e-9 * max(1, c.rmsAfterPx)) { bad.append("correction.rms_after") }
            if !close(num(pc["rms_before_px"]), c.rmsBeforePx, 1e-9 * max(1, c.rmsBeforePx)) { bad.append("correction.rms_before") }
            if !close(num(pc["k_radial"]), c.kRadial, 1e-9 * max(1e-3, abs(c.kRadial))) { bad.append("correction.k_radial") }
        }
        if let pr = p["reach_px"] as? [NSNumber], pr.map({ $0.doubleValue }) != s.reachPx { bad.append("reach_px") }
        let names = [0: "bezel", 1: "screen_background", 2: "board_white", 3: "marker_black"]
        let pcol = p["colours_bgr"] as? [String: [NSNumber]] ?? [:]
        for ci in 0..<4 {
            let pv = pcol[names[ci]!], sv = s.colours[ci]
            if (pv == nil) != (sv == nil) { bad.append("colour.\(names[ci]!)"); continue }
            if let pv = pv, let sv = sv { for j in 0..<3 where abs(pv[j].doubleValue - Double(sv[j])) > 0.0501 { bad.append("colour.\(names[ci]!)"); break } }
        }
        let pdp = p["dark_profile_gray"] as? [String: [NSNumber]] ?? [:]
        for ci in [0, 3] {
            let pv = pdp[names[ci]!], sv = s.darkProfileGray[ci]
            if (pv == nil) != (sv == nil) { bad.append("dark_profile.\(names[ci]!)"); continue }
            if let pv = pv, let sv = sv { for j in 0..<12 where abs(pv[j].doubleValue - Double(sv[j])) > 0.0501 { bad.append("dark_profile.\(names[ci]!)"); break } }
        }
        if num(p["screen_background_from_setting"]) != s.screenBackgroundFromSetting { bad.append("screen_background_from_setting") }
        if num(p["threshold"]) != s.threshold { bad.append("threshold") }
        let pt = p["table"] as? [String: Any] ?? [:]
        if (pt["method"] as? String) != s.tableMethod { bad.append("table.method") }
        if (pt["skipped"] as? String) != s.tableSkipped { bad.append("table.skipped") }
        if ((pt["unknown"] as? Bool) ?? false) != s.tableUnknown { bad.append("table.unknown") }
        if num(pt["s_table"]) != s.tableSTable { bad.append("table.s_table") }
        if num(pt["s_obj"]) != s.tableSObj { bad.append("table.s_obj") }
        if !close(num(pt["threshold"]), s.tableThreshold, 0) { bad.append("table.threshold") }
        if (pt["saturation_failed"] as? String) != s.tableSaturationFailed || (pt.keys.contains("saturation_failed") != s.tableSaturationFailedSet) {
            bad.append("table.saturation_failed")
        }
        if let rg = pt["table_rg"] as? [NSNumber], let srg = s.tableRG {
            if abs(rg[0].doubleValue - srg[0]) > 0 || abs(rg[1].doubleValue - srg[1]) > 0 { bad.append("table.table_rg") }
        } else if (pt["table_rg"] == nil) != (s.tableRG == nil) { bad.append("table.table_rg") }
        if let pp = p["pattern"] as? [String: Any] {
            if let cp = s.patternCellPx, abs(num(pp["cell_px"])! - (cp * 100).rounded(.toNearestOrEven) / 100) > 1e-9 { bad.append("pattern.cell_px") }
            if num(pp["window_px"]).map({ Int($0) }) != s.patternWindowPx { bad.append("pattern.window_px") }
            if num(pp["n_hidden"]).map({ Int($0) }) != s.nHidden { bad.append("pattern.n_hidden") }
            if num(pp["n_colour"]).map({ Int($0) }) != s.nColour { bad.append("pattern.n_colour") }
        } else if s.patternCellPx != nil { bad.append("pattern") }
        return bad
    }

    func undistortCheck(_ spec: String, expectSha: String) throws {
        // 第一个调用的帧：用给定的 k1、k2 去畸变，SHA-256 与 Python（cv2.initUndistortRectifyMap + cv2.remap）比较
        let D = spec.split(separator: ",").map { Double($0)! }
        let c = calls[0]
        let (img, w, h, _) = try image(c["jpg"] as! String)
        let K = hexA(c["K"])!
        guard let m = ps_bm_undistort_create(K, D, Int32(D.count), Int32(w), Int32(h)) else { throw BoardMaskError("去畸变建表失败") }
        var out = [UInt8](repeating: 0, count: w * h * 3)
        let t = nowNs()
        guard ps_bm_undistort_apply(m, img, w * 3, 3, &out, w * 3) == 0 else { throw BoardMaskError("去畸变失败") }
        let ms = Double(nowNs() - t) / 1e6
        ps_bm_undistort_destroy(m)
        let sha = SHA256.hash(data: Data(out)).map { String(format: "%02x", $0) }.joined()
        loadInfo["undistort_check"] = ["D": D, "sha_swift": sha, "sha_python": expectSha, "same": sha == expectSha, "remap_ms": ms]
        print("去畸变核对：\(sha == expectSha ? "与 Python 相同" : "不同")（remap \(String(format: "%.1f", ms)) ms）")
    }

    func write(to out: URL) throws {
        try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
        func med(_ v: [Double]) -> Double {
            let s = v.sorted(); if s.isEmpty { return -1 }
            return s.count % 2 == 1 ? s[s.count / 2] : 0.5 * (s[s.count / 2 - 1] + s[s.count / 2])
        }
        func p95(_ v: [Double]) -> Double { let s = v.sorted(); return s.isEmpty ? -1 : s[min(s.count - 1, Int((0.95 * Double(s.count - 1)).rounded()))] }
        var summary: [String: Any] = [:]
        var lines: [String] = []
        lines.append("板判据掩码回放核对：\(export.path)")
        lines.append("  " + loadInfo.map { "\($0.key)=\($0.value)" }.sorted().joined(separator: "  "))
        var order = ["pick", "height", "view"]
        for r in rows { let u = r["usage"] as! String; if !order.contains(u) { order.append(u) } }
        for u in order {
            let rs = rows.filter { ($0["usage"] as! String) == u }
            if rs.isEmpty { continue }
            let mSame = rs.filter { (($0["mask_diff"] as! [String: Any])["n"] as! Int) == 0 }.count
            let uSame = rs.filter { (($0["unknown_diff"] as! [String: Any])["n"] as! Int) == 0 }.count
            let lSame = rs.filter { ($0["lab_diff_px"] as! Int) == 0 }.count
            let iSame = rs.filter { ($0["info_diff"] as! [String]).isEmpty }.count
            let mTot = rs.reduce(0) { $0 + (($1["mask_diff"] as! [String: Any])["n"] as! Int) }
            let uTot = rs.reduce(0) { $0 + (($1["unknown_diff"] as! [String: Any])["n"] as! Int) }
            let lTot = rs.reduce(0) { $0 + ($1["lab_diff_px"] as! Int) }
            let px = rs.map { r -> Double in let s = r["shape"] as! [Int]; return Double(s[0] * s[1]) }
            var infoKeys: [String: Int] = [:]
            for r in rs { for k in r["info_diff"] as! [String] { infoKeys[k, default: 0] += 1 } }
            let tS = timings[u] ?? [:], tP = pyTimings[u] ?? [:]
            var tmed: [String: Double] = [:]
            for (k, v) in tS { tmed[k] = med(v) }
            var pmed: [String: Double] = [:]
            for (k, v) in tP { pmed[k] = med(v) }
            summary[u] = ["n": rs.count, "mask_same": mSame, "unknown_same": uSame, "labels_same": lSame, "info_same": iSame,
                          "mask_diff_px_total": mTot, "unknown_diff_px_total": uTot, "labels_diff_px_total": lTot,
                          "pixels_median": med(px), "swift_ms_median": tmed, "swift_total_ms_p95": p95(tS["total"] ?? []),
                          "python_ms_median": pmed, "jpeg_read_ms_median": med(readMs[u] ?? []), "info_diff_keys": infoKeys]
            lines.append(String(format: "%@ %3d 次（中位 %.2f MPx）：掩码相同 %d，不知道相同 %d，区域图相同 %d，记录相同 %d；不同像素合计 掩码 %d、不知道 %d、区域图 %d",
                                u, rs.count, med(px) / 1e6, mSame, uSame, lSame, iSame, mTot, uTot, lTot))
            if !infoKeys.isEmpty { lines.append("    记录不同：\(infoKeys)") }
            let keys = ["render", "crop", "inputs", "gpu_A", "logic", "gpu_A2", "gpu_B", "table_split", "gpu_C", "read", "total", "gpu_ms"]
            lines.append("    Swift 中位（ms，不含第一次调用）：" + keys.map { String(format: "%@ %.1f", $0, tmed[$0] ?? .nan) }.joined(separator: "  ")
                         + String(format: "  总用时 p95 %.1f", p95(tS["total"] ?? [])))
            lines.append(String(format: "    Python 中位（ms）：调用 %.1f  其中 GPU %.1f  区域图 %.1f  桌面判据 %.1f；读 JPEG %.1f",
                                pmed["wall_ms"] ?? .nan, pmed["gpu_ms"] ?? .nan, pmed["py_render"] ?? .nan, pmed["py_table_split"] ?? .nan, med(readMs[u] ?? [])))
        }
        let res: [String: Any] = ["export": export.path, "load": loadInfo, "summary": summary, "rows": rows]
        let data = try JSONSerialization.data(withJSONObject: res, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: out.appendingPathComponent("boardmask_check.json"))
        try (lines.joined(separator: "\n") + "\n").write(to: out.appendingPathComponent("boardmask_check.txt"), atomically: true, encoding: .utf8)
        print(lines.joined(separator: "\n"))
    }
}
