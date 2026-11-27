import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Metal

// 逐帧掩码（Core/Sources/Mask）的回放核对（2026-09-25，第二阶段第三批 A）。
//
// 输入：pipeline/tools/export_masks.py 导出的目录（export/masks/ 与 export/replay/）。
// 做的事：
// 1. Vision（第 9 项）：每个裁剪框由 Swift 自己算，与 Python 的比较；
//    (a) 读流水线写给 Vision 小程序的同一张 JPEG 裁剪图（与小程序相同的输入路径），软掩码与 Python 比较；
//    (b) 整帧像素缓冲加裁剪框（实时接收的做法），软掩码与 Python 比较，并与导出时 Swift 服务端的结果比较（是否每次相同）。
// 2. colour_views 其余部分（第 11、12 项）：范围与外接矩形、交给板判据的 Vision 掩码与 Python 比较；
//    V1：Python 的 Vision 掩码与 Python 板判据的输出 → Swift 其余部分 → 缓存条目，与 Python 的逐位比较；
//    V2：Swift 版 Vision（像素缓冲路径）的掩码 → 导出时用它重调的 Python 板判据 → Swift 其余部分 → 缓存条目，与 Python 逐像素比较。
// 3. 三种缓存条目（Python、V1、V2）各交给 Recon/Resolver 重解一次，截面结果对 UIUC 的汇总误差按简报的线比较。
// 4. 用时：每视角分项。
// 用法见 run_mask_replay.sh。

final class MReport {
    var lines = [String]()
    var json = [String: Any]()
    func say(_ s: String) { print(s); fflush(stdout); lines.append(s) }
}

func nzA(_ x: Any?) -> Any { x ?? NSNull() }
/// JSON 不能写 NaN 与无穷：换成 null
func jsonSafe(_ o: Any) -> Any {
    if let d = o as? [String: Any] { return d.mapValues { jsonSafe($0) } }
    if let a = o as? [Any] { return a.map { jsonSafe($0) } }
    if let x = o as? Double, !x.isFinite { return NSNull() }
    return o
}
func f4(_ x: Double?) -> String { x.map { String(format: "%.4f", $0) } ?? "—" }

/// 分项用时的汇总：中位数、90% 分位、最大值（毫秒）
final class TimeTable {
    var d = [String: [Double]]()
    var order = [String]()
    func add(_ k: String, _ s: Double) { if d[k] == nil { order.append(k) }; d[k, default: []].append(s * 1000) }
    func add(_ list: [(String, Double)], prefix: String = "") { for (k, v) in list { add(prefix + k, v) } }
    func stats(_ k: String) -> (Double, Double, Double, Int) {
        let a = d[k]!.sorted()
        let p90 = a[min(a.count - 1, Int((Double(a.count - 1) * 0.9).rounded()))]
        return (NP.median(a), p90, a.last!, a.count)
    }
    var json: [String: Any] {
        Dictionary(uniqueKeysWithValues: order.map { k -> (String, Any) in
            let s = stats(k); return (k, ["median_ms": s.0, "p90_ms": s.1, "max_ms": s.2, "n": s.3])
        })
    }
    func lines(_ title: String) -> [String] {
        [title] + order.map { k in let s = stats(k); return String(format: "  %-28@ 中位 %7.2f ms，90%% %7.2f ms，最大 %7.2f ms（%d 次）", k as NSString, s.0, s.1, s.2, s.3) }
    }
}

@main
struct MaskReplay {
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
        func flag(_ name: String) -> Bool {
            guard let i = args.firstIndex(of: name) else { return false }
            args.remove(at: i); return true
        }
        let metallib = opt("--metallib")
        let outArg = opt("--out")
        let limit = Int(opt("--limit") ?? "0") ?? 0
        let noVision = flag("--no-vision")
        let noResolve = flag("--no-resolve")
        let refsArg = opt("--refs")
        guard let expArg = args.first else { throw MaskFail(description: "用法：MaskReplay <导出目录> --metallib x.metallib [--out 目录] [--limit N] [--no-vision] [--no-resolve]") }
        let exp = URL(fileURLWithPath: expArg)
        let mdir = exp.appendingPathComponent("export/masks"), rdir = exp.appendingPathComponent("export/replay")
        let outDir = URL(fileURLWithPath: outArg ?? exp.appendingPathComponent("swift_masks").path)
        try FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let R = MReport()
        let mj = try JSONSerialization.jsonObject(with: Data(contentsOf: mdir.appendingPathComponent("masks.json"))) as! [String: Any]
        let blob = try Data(contentsOf: mdir.appendingPathComponent("masks.bin"), options: .alwaysMapped)
        func bytes(_ o: Any?) -> [UInt8] { let a = o as! [Int]; return [UInt8](blob.subdata(in: a[0]..<(a[0] + a[1]))) }
        /// masks.bin 里的 0/1 图（[偏移, 长度, 高, 宽]）解压
        func img(_ o: Any?) -> (bits: [UInt8], h: Int, w: Int)? {
            guard let a = o as? [Int] else { return nil }
            return (MaskBits.unpack([UInt8](blob.subdata(in: a[0]..<(a[0] + a[1]))), count: a[2] * a[3]), a[2], a[3])
        }
        R.say("会话 \(mj["session"] as? String ?? "")；导出用时 \(String(format: "%.0f", mj["elapsed_s"] as? Double ?? 0)) s；原型这次输出：\(mj["stage"] as? String ?? "?")")
        R.json["session"] = mj["session"]
        let tt = TimeTable()

        // ------------------------------------------------------------ 1. Vision
        let visCalls = mj["vision_calls"] as! [[String: Any]]
        var segs = [String: [String: Any]]()
        for s in mj["segments"] as! [[String: Any]] { segs["\(s["kind"]!)_\(s["name"]!)"] = s }
        var swResp = [String: [String: Any]]()
        for s in mj["swift_vision"] as? [[String: Any]] ?? [] { swResp[s["id"] as! String] = s }
        var pyVision = [Int: VisionEntry]()          // band 的 Python 缓存条目
        var swVision = [Int: VisionEntry]()          // band 的 Swift 服务端结果（导出时用它重调板判据）
        let seg = VisionSegmenter()
        var visJSON = [[String: Any]]()
        var frameCache: (String, CVPixelBuffer)? = nil
        var agg = [String: [String: Int]]()          // kind → 计数
        var worst = [String: (Double, Int, Int)]()   // 路径 → (最小相同比例, 最大差, 最多不同像素)
        func bump(_ kind: String, _ key: String, _ by: Int = 1) { agg[kind, default: [:]][key, default: 0] += by }
        func worstUpd(_ key: String, _ d: SoftDiff) {
            var w = worst[key] ?? (1.0, 0, 0)
            w.0 = min(w.0, d.sameFrac); w.1 = max(w.1, d.maxAbs); w.2 = max(w.2, d.binDiff); worst[key] = w
        }
        var nVis = 0
        for c in visCalls {
            let kind = c["kind"] as! String
            let ring = mhexP3(c["ring_hex"]), hubA = mhexArr(c["hub_hex"])
            let margin = c["margin"] as! Int
            for f in c["frames"] as! [[String: Any]] {
                let k = f["k"] as! Int, name = f["name"] as! String
                let size = f["size"] as! [Int]
                let fr = ViewFrame(key: k, K: mhexArr(f["K_hex"]), Tcw: Mat4(mhexArr(f["T_hex"])), width: size[0], height: size[1])
                var rec: [String: Any] = ["kind": kind, "k": k]
                let t0 = nowNS()
                let crop = ViewMaskGeometry.visionCrop(ring: ring, hub: (hubA[0], hubA[1], hubA[2]), frame: fr, margin: margin)
                tt.add("vision_crop_box", secs(t0))
                let sg = segs["\(kind)_\(name)"]
                bump(kind, "frames")
                // 裁剪框与毂：与 Python 比较（Python 跳过的帧没有裁剪图）
                if let sg = sg {
                    let ph = mhexArr(sg["hub_hex"])
                    if let cr = crop {
                        let same = cr.width == sg["w"] as! Int && cr.height == sg["h"] as! Int && cr.hubX == ph[0] && cr.hubY == ph[1]
                            && (f["ok"] as? Bool != true || (cr.x0 == f["x0"] as! Int && cr.y0 == f["y0"] as! Int))
                        bump(kind, same ? "crop_same" : "crop_diff")
                        rec["crop_same"] = same
                    } else { bump(kind, "crop_swift_none"); rec["crop_same"] = false }
                } else {
                    bump(kind, crop == nil ? "crop_both_none" : "crop_python_none")
                }
                if f["ok"] as? Bool == true, kind == "band" {
                    pyVision[k] = VisionEntry(x0: f["x0"] as! Int, y0: f["y0"] as! Int, width: (f["shape"] as! [Int])[1],
                                              height: (f["shape"] as! [Int])[0], bits: bytes(f["bits"]))
                }
                if let r = swResp["\(kind)_\(name)"], r["ok"] as? Bool == true, kind == "band" {
                    let cr = r["crop"] as! [Int]
                    let w = cr[2] - cr[0], h = cr[3] - cr[1]
                    let soft = [UInt8]((try? Data(contentsOf: mdir.appendingPathComponent("vision/\(kind)_\(name).sw.u8"))) ?? Data())
                    if soft.count == w * h {
                        swVision[k] = VisionEntry(x0: cr[0], y0: cr[1], width: w, height: h, bits: MaskBits.pack(soft, above: 127))
                    }
                }
                if noVision || sg == nil || (limit > 0 && nVis >= limit) { visJSON.append(rec); continue }
                nVis += 1
                let sgv = sg!
                let pw = sgv["w"] as! Int, ph = sgv["h"] as! Int
                let hub = mhexArr(sgv["hub_hex"])
                let pySoft: [UInt8]? = (sgv["ok"] as? Bool == true)
                    ? [UInt8](try Data(contentsOf: mdir.appendingPathComponent(sgv["soft"] as! String))) : nil
                // (a) 同一张 JPEG
                let ra = seg.segment(url: mdir.appendingPathComponent(sgv["jpg"] as! String), width: pw, height: ph, hubX: hub[0], hubY: hub[1])
                tt.add(ra.seconds, prefix: "vision_jpeg:")
                if ra.voteTie { bump(kind, "jpeg_vote_tie") }
                if let ps = pySoft, ra.ok {
                    let d = SoftDiff.compare(ra.soft, ps, width: pw)
                    bump(kind, d.same == d.n ? "jpeg_identical" : "jpeg_not_identical")
                    worstUpd("\(kind):jpeg", d)
                    rec["jpeg"] = d.json
                } else {
                    let agree = (pySoft == nil) == !ra.ok
                    bump(kind, agree ? "jpeg_both_failed" : "jpeg_ok_mismatch")
                    rec["jpeg"] = ["swift_ok": ra.ok, "swift_reason": ra.reason, "python_ok": pySoft != nil, "python_reason": nzA(sgv["reason"])]
                }
                // (c) 诊断：同一张 JPEG 裁剪图先用 cv::imread 解成像素缓冲，再走像素缓冲路径（分开"输入路径不同"与"JPEG 重新压缩"两种差别）
                if let ps = pySoft {
                    let cb = try loadFrameBGRA(mdir.appendingPathComponent(sgv["jpg"] as! String).path)
                    let rc = seg.segment(pixelBuffer: cb, crop: VisionCrop(x0: 0, y0: 0, x1: pw, y1: ph, hubX: hub[0], hubY: hub[1]))
                    if rc.ok {
                        let d = SoftDiff.compare(rc.soft, ps, width: pw)
                        worstUpd("\(kind):jpeg_as_buffer", d)
                        bump(kind, d.same == d.n ? "jpeg_as_buffer_identical" : "jpeg_as_buffer_not_identical")
                        bump(kind, "jpeg_as_buffer_bin_diff_px", d.binDiff)
                        rec["jpeg_as_buffer"] = d.json
                    } else { bump(kind, "jpeg_as_buffer_failed") }
                }
                // (d)(e) 诊断：同一张 JPEG 用 ImageIO 解码（与 Vision 读文件相同的解码器），经 CGImage、经 CIImage 裁剪路径各交一次
                if let ps = pySoft, let src = CGImageSourceCreateWithURL(mdir.appendingPathComponent(sgv["jpg"] as! String) as CFURL, nil),
                   let cg = CGImageSourceCreateImageAtIndex(src, 0, nil) {
                    let jdata = try Data(contentsOf: mdir.appendingPathComponent(sgv["jpg"] as! String))
                    for (name, rr) in [("jpeg_data", seg.segment(imageData: jdata, width: pw, height: ph, hubX: hub[0], hubY: hub[1])),
                                       ("imageio_cgimage", seg.segment(cgImage: cg, hubX: hub[0], hubY: hub[1])),
                                       ("imageio_ciimage", seg.segment(ciImage: CIImage(cgImage: cg), crop: VisionCrop(x0: 0, y0: 0, x1: pw, y1: ph, hubX: hub[0], hubY: hub[1])))] {
                        guard rr.ok else { bump(kind, "\(name)_failed"); continue }
                        let d = SoftDiff.compare(rr.soft, ps, width: pw)
                        worstUpd("\(kind):\(name)", d)
                        bump(kind, d.same == d.n ? "\(name)_identical" : "\(name)_not_identical")
                        bump(kind, "\(name)_bin_diff_px", d.binDiff)
                    }
                }
                // (b) 整帧像素缓冲 + 裁剪框
                if let cr = crop {
                    let path = f["jpg_frame"] as! String
                    let tr = nowNS()
                    if frameCache?.0 != path { frameCache = (path, try loadFrameBGRA(path)) }
                    let tRead = secs(tr)
                    let rb = seg.segment(pixelBuffer: frameCache!.1, crop: cr)
                    tt.add(rb.seconds, prefix: "vision_buffer:")
                    tt.add("vision_buffer:total", rb.seconds.reduce(0) { $0 + $1.1 })
                    rec["read_frame_s"] = tRead
                    if let ps = pySoft, rb.ok, rb.soft.count == ps.count {
                        let d = SoftDiff.compare(rb.soft, ps, width: cr.width)
                        worstUpd("\(kind):buffer_vs_python", d)
                        bump(kind, "buffer_compared")
                        bump(kind, "buffer_bin_diff_px", d.binDiff)
                        bump(kind, "buffer_px", d.n)
                        rec["buffer"] = d.json
                    } else {
                        bump(kind, (pySoft == nil) == !rb.ok ? "buffer_both_failed" : "buffer_ok_mismatch")
                        rec["buffer"] = ["swift_ok": rb.ok, "swift_reason": rb.reason, "python_ok": pySoft != nil]
                    }
                    // 同一像素缓冲，裁剪图先编成内存 JPEG 再交 Vision（与流水线的做法一致）
                    let rj = seg.segment(pixelBuffer: frameCache!.1, crop: cr, viaJPEG: true)
                    tt.add(rj.seconds, prefix: "vision_buffer_jpeg:")
                    tt.add("vision_buffer_jpeg:total", rj.seconds.reduce(0) { $0 + $1.1 })
                    if let ps = pySoft, rj.ok, rj.soft.count == ps.count {
                        let d = SoftDiff.compare(rj.soft, ps, width: cr.width)
                        worstUpd("\(kind):buffer_jpeg_vs_python", d)
                        bump(kind, "buffer_jpeg_bin_diff_px", d.binDiff)
                        bump(kind, d.same == d.n ? "buffer_jpeg_identical" : "buffer_jpeg_not_identical")
                        rec["buffer_jpeg"] = d.json
                    } else { bump(kind, "buffer_jpeg_ok_mismatch_or_failed") }
                    // 与导出时 Swift 服务端的结果（另一个进程、同一输入）比较
                    if rb.ok, let sw = try? Data(contentsOf: mdir.appendingPathComponent("vision/\(kind)_\(name).sw.u8")) {
                        let same = [UInt8](sw) == rb.soft
                        bump(kind, same ? "buffer_repeat_identical" : "buffer_repeat_differs")
                    }
                }
                visJSON.append(rec)
            }
        }
        R.json["vision_frames"] = visJSON
        R.json["vision_counts"] = agg
        R.json["vision_worst"] = worst.mapValues { ["min_same_frac": $0.0, "max_abs": $0.1, "max_bin_diff_px": $0.2] }
        R.say("Vision（第 9 项）：")
        for (kind, a) in agg.sorted(by: { $0.key > $1.key }) {
            R.say("  \(kind)：\(a.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: "，"))")
        }
        for (k, w) in worst.sorted(by: { $0.key < $1.key }) {
            R.say(String(format: "  %@：最小相同像素比例 %.6f，最大差 %d，按 >127 不同的像素最多 %d 个", k, w.0, w.1, w.2))
        }

        // ------------------------------------------------------------ 2. colour_views 其余部分
        let cvCalls = mj["colour_views_calls"] as! [[String: Any]]
        var geoms = [Int: ViewMaskGeometry]()
        func geometry(_ n: Int) -> ViewMaskGeometry {
            if let g = geoms[n] { return g }
            let c = cvCalls[n]
            var sup: SupportCylinder? = nil
            if let s = (c["support_after_hex"] ?? c["support_hex"]) as? [String: Any] {
                sup = SupportCylinder(radiusMM: mhexD(s["radius_mm"])!, zTopMM: mhexD(s["z_top_mm"])!, zBottomMM: mhexD(s["z_bottom_mm"])!)
            }
            let g = ViewMaskGeometry(Twt: Mat4(mhexArr(c["T_wt_hex"])), roiPoly: mhexP2(c["roi_poly_hex"]), roiHeightMM: mhexD(c["roi_height_mm_hex"])!,
                                     coreRadiusMM: mhexD(c["core_radius_mm_hex"])!, support: sup, visionPoly: mhexP2(c["vision_poly_hex"]),
                                     visionZLo: mhexD(c["vision_zlo_hex"])!, visionZHi: mhexD(c["vision_zhi_hex"])!)
            geoms[n] = g
            return g
        }
        // capsule_polygon 与导出的多边形比较（全局规则给的半长、半宽要从 C 那里来；这里只核对函数本身：用多边形反推的参数重算）
        if let c0 = cvCalls.first {
            let poly = mhexP2(c0["roi_poly_hex"])
            let hw = -poly[0].1                                      // a[0] = -π/2：y = hw·sin(-π/2) = -hw
            let hl = poly[poly.count / 2 - 1].0 + hw - hw * cos(Double.pi / 2)   // a[-1] = π/2：x = hl - hw + hw·cos(π/2)
            let mine = ViewMaskGeometry.capsulePolygon(halfLength: hl, halfWidth: hw, nArc: poly.count / 2)
            let md = zip(mine, poly).map { max(abs($0.0 - $1.0), abs($0.1 - $1.1)) }.max() ?? 0
            R.say("范围多边形 capsule_polygon：用导出多边形反推的半长、半宽重算，最大差 \(String(format: "%.3g", md)) mm（只核对函数写法）")
            R.json["capsule_max_abs_diff_mm"] = md
        }
        let ents = mj["entries"] as! [String: [String: Any]]
        let frames = mj["frames"] as! [[String: Any]]
        var cnt = [String: Int]()
        func c(_ k: String, _ by: Int = 1) { cnt[k, default: 0] += by }
        var v1Inputs = [Int: ReconViewInput](), v2Inputs = [Int: ReconViewInput]()
        var frameJSON = [[String: Any]]()
        var v2PixDiff = 0, v2PixN = 0, v2MaxFrameDiff = 0, v2AreaRel = [Double]()
        var nFr = 0
        for fr in frames {
            if limit > 0 && nFr >= limit { break }
            nFr += 1
            let k = fr["k"] as! Int
            let g = geometry(fr["call"] as! Int)
            let size = fr["size"] as! [Int]
            let K = mhexArr(fr["K_hex"]), Tcw = Mat4(mhexArr(fr["T_hex"]))
            let f = ViewFrame(key: k, K: K, Tcw: Tcw, width: size[0], height: size[1])
            var rec: [String: Any] = ["k": k]
            // 范围
            var t0 = nowNS()
            let roiS = g.roi(frame: f)
            tt.add("roi", secs(t0))
            let pyRoi = img(fr["roi_s"])!
            let off = fr["offset"] as! [Int]
            var roi: ViewROI
            if let r = roiS, r.x0 == off[0], r.y0 == off[1], r.bw == pyRoi.w, r.bh == pyRoi.h, r.roiS == pyRoi.bits {
                c("roi_same"); roi = r
            } else {
                c("roi_diff"); rec["roi_same"] = false
                roi = ViewROI(x0: off[0], y0: off[1], bw: pyRoi.w, bh: pyRoi.h, roiS: pyRoi.bits)     // 用 Python 的范围继续，单看后面几步
            }
            // 交给板判据的 Vision 掩码
            t0 = nowNS()
            let vm = pyVision[k].map { g.visionOutside($0, roi: roi) }
            tt.add("vision_outside", secs(t0))
            let pyVm = img(fr["vm"])
            if (vm == nil) == (pyVm == nil) && (vm == nil || vm! == pyVm!.bits) { c("vm_same") } else { c("vm_diff"); rec["vm_same"] = false }
            // V1：Python 的板判据输出
            let first = fr["first"] as! [String: Any]
            let m1 = img(first["m"])?.bits, u1 = img(first["unk"])?.bits
            let reason1 = ((first["rec"] as? [String: Any])?["skipped"] as? String) ?? "board_mask_failed"
            var T = [(String, Double)]()
            let o1 = withUnsafeMutablePointer(to: &T) { g.finish(frame: f, roi: roi, m: m1, unk: u1, skipReason: reason1, timings: $0) }
            tt.add(T, prefix: "finish:")
            tt.add("finish:total", T.reduce(0) { $0 + $1.1 })
            let pe = ents[String(k)] ?? [:]
            switch o1 {
            case .entry(let e):
                v1Inputs[k] = e.reconInput(K: K, Tcw: Tcw)
                if let prect = pe["rect"] as? [Int] {
                    let rs = prect == [e.rect.x0, e.rect.y0, e.rect.w, e.rect.h]
                    let ms = rs && bytes(pe["mask"]) == e.maskBits
                    let us = rs && bytes(pe["unk"]) == e.unkBits
                    let hs = (pe["had_sup"] as! Bool) == e.hadSupport
                    let ai = (pe["info"] as? [String: Any])?["area_px"] as? Int
                    let asame = ai == e.areaPx
                    let ts = ((pe["info"] as? [String: Any])?["touches_roi"] as? Bool) == e.touchesROI
                    if rs && ms && us && hs && asame { c("v1_entry_identical") } else {
                        c("v1_entry_differs")
                        rec["v1"] = ["rect_same": rs, "mask_same": ms, "unk_same": us, "had_sup_same": hs, "area_same": asame, "swift_area": e.areaPx, "python_area": nzA(ai)]
                    }
                    if !ts { c("v1_touches_differs") }
                } else { c("v1_swift_entry_python_skipped"); rec["v1"] = ["python_skipped": nzA(pe["skipped"])] }
            case .skipped(let why):
                if pe["rect"] == nil { c("v1_both_skipped") } else { c("v1_swift_skipped_python_entry"); rec["v1"] = ["swift_skipped": why] }
            }
            // V2：Swift 版 Vision → 导出时重调的板判据 → Swift 其余部分
            if let sw = fr["swift"] as? [String: Any] {
                let vm2 = swVision[k].map { g.visionOutside($0, roi: roi) }
                let pyVm2 = img(fr["vm_swift"])
                if (vm2 == nil) == (pyVm2 == nil) && (vm2 == nil || vm2! == pyVm2!.bits) { c("v2_vm_same_as_export") } else { c("v2_vm_differs_from_export") }
                if let a = vm, let b = vm2 {
                    var dn = 0
                    for i in 0..<a.count where a[i] != b[i] { dn += 1 }
                    c("v2_vm_px_diff", dn); c("v2_vm_px", a.count)
                }
                let m2 = img(sw["m"])?.bits, u2 = img(sw["unk"])?.bits
                let reason2 = ((sw["rec"] as? [String: Any])?["skipped"] as? String) ?? "board_mask_failed"
                let o2 = g.finish(frame: f, roi: roi, m: m2, unk: u2, skipReason: reason2)
                switch o2 {
                case .entry(let e):
                    v2Inputs[k] = e.reconInput(K: K, Tcw: Tcw)
                    if let prect = pe["rect"] as? [Int] {
                        // 两个缓存条目画成整幅图后比较掩码（与"不知道"区域）
                        let pm = MaskBits.unpack(bytes(pe["mask"]), count: prect[2] * prect[3])
                        let pu = MaskBits.unpack(bytes(pe["unk"]), count: prect[2] * prect[3])
                        let sm = MaskBits.unpack(e.maskBits, count: e.rect.w * e.rect.h)
                        let su = MaskBits.unpack(e.unkBits, count: e.rect.w * e.rect.h)
                        let X0 = min(prect[0], e.rect.x0), Y0 = min(prect[1], e.rect.y0)
                        func at(_ a: [UInt8], _ r: (Int, Int, Int, Int), _ x: Int, _ y: Int, _ dflt: UInt8) -> UInt8 {
                            let xx = x - r.0, yy = y - r.1
                            return (xx < 0 || yy < 0 || xx >= r.2 || yy >= r.3) ? dflt : a[yy * r.2 + xx]
                        }
                        let rp = (prect[0], prect[1], prect[2], prect[3]), rsw = (e.rect.x0, e.rect.y0, e.rect.w, e.rect.h)
                        let XE = max(prect[0] + prect[2], e.rect.x0 + e.rect.w), YE = max(prect[1] + prect[3], e.rect.y0 + e.rect.h)
                        var dm = 0, du = 0, pa = 0
                        for y in Y0..<YE {
                            for x in X0..<XE {
                                let a = at(pm, rp, x, y, 0), b = at(sm, rsw, x, y, 0)
                                if a != b { dm += 1 }
                                if at(pu, rp, x, y, 1) != at(su, rsw, x, y, 1) { du += 1 }
                                pa += Int(a)
                            }
                        }
                        c(dm == 0 && du == 0 ? "v2_entry_identical" : "v2_entry_differs")
                        v2PixDiff += dm; v2PixN += pa; v2MaxFrameDiff = max(v2MaxFrameDiff, dm)
                        if pa > 0 { v2AreaRel.append(Double(dm) / Double(pa)) }
                        rec["v2"] = ["mask_px_diff": dm, "unk_px_diff": du, "python_mask_px": pa]
                    } else { c("v2_swift_entry_python_skipped") }
                case .skipped(let why):
                    if pe["rect"] == nil { c("v2_both_skipped") } else { c("v2_swift_skipped_python_entry"); rec["v2"] = ["swift_skipped": why] }
                }
            }
            frameJSON.append(rec)
        }
        R.json["frames"] = frameJSON
        R.json["mask_counts"] = cnt
        R.say("colour_views 其余部分（第 11、12 项），\(nFr) 帧：")
        R.say("  " + cnt.sorted { $0.key < $1.key }.map { "\($0.key) \($0.value)" }.joined(separator: "，"))
        if !v2AreaRel.isEmpty {
            let s = v2AreaRel.sorted()
            R.say(String(format: "  V2 掩码与 Python 不同的像素：合计 %d（Python 掩码共 %d 像素，%.4f%%），单帧最多 %d；按帧占掩码面积的中位 %.4f%%、最大 %.4f%%",
                         v2PixDiff, v2PixN, 100 * Double(v2PixDiff) / Double(max(1, v2PixN)), v2MaxFrameDiff, 100 * NP.median(s), 100 * s.last!))
            R.json["v2_pixels"] = ["diff": v2PixDiff, "python_mask": v2PixN, "max_frame": v2MaxFrameDiff, "median_frac": NP.median(s), "max_frac": s.last!]
        }

        // ------------------------------------------------------------ 3. 重解
        if !noResolve, let lib = metallib {
            let rj = try JSONSerialization.jsonObject(with: Data(contentsOf: rdir.appendingPathComponent("replay.json"))) as! [String: Any]
            let tj = try JSONSerialization.jsonObject(with: Data(contentsOf: rdir.appendingPathComponent("trace.json"))) as! [String: Any]
            let rbits = try Data(contentsOf: rdir.appendingPathComponent("bits.bin"), options: .alwaysMapped)
            func sub(_ d: Data, _ o: Any?) -> Data { let a = o as! [Int]; return d.subdata(in: a[0]..<(a[0] + a[1])) }
            var pyInputs = [ReconViewInput]()
            var order = [Int]()
            var tSame = 0
            for v in rj["views"] as! [[String: Any]] {
                let k = v["k"] as! Int
                let rect = v["rect"] as! [Int]
                let ei = v["entry_info"] as? [String: Any] ?? [:]
                let inp = ReconViewInput(key: k, rect: (rect[0], rect[1], rect[2], rect[3]), maskBits: [UInt8](sub(rbits, v["mask"])),
                                         unkBits: [UInt8](sub(rbits, v["unk"])), K: mhexArr(v["K_hex"]), Tcw: Mat4(mhexArr(v["T_hex"])),
                                         hadSupport: v["had_sup"] as! Bool, entryAreaPx: ei["area_px"] as? Int)
                pyInputs.append(inp)
                order.append(k)
                if let s = v1Inputs[k], s.K == inp.K, s.Tcw == inp.Tcw { tSame += 1 }
            }
            R.say("重解输入：Python 的视角 \(pyInputs.count) 个；V1 视角的 K、T 与 replay.json 相同 \(tSame)/\(pyInputs.count)")
            // Swift 位图按 Python 的选帧顺序排（colour_views 各次调用的 idx 顺序）；Python 跳过而 Swift 有条目的帧按选帧顺序插入
            var allIdx = [Int]()
            for cc in cvCalls { allIdx += (cc["idx"] as! [Int]) }
            func ordered(_ m: [Int: ReconViewInput]) -> [ReconViewInput] { allIdx.compactMap { m[$0] } }
            let Ttw = Mat4(mhexArr(rj["T_tw2_hex"]))
            var support: SupportCylinder? = nil
            if let sh = rj["support_hex"] as? [String: Any] {
                support = SupportCylinder(radiusMM: mhexD(sh["radius_mm"])!, zTopMM: mhexD(sh["z_top_mm"])!, zBottomMM: mhexD(sh["z_bottom_mm"])!)
            }
            let geo = ResolveGeometry(Ttw: Ttw, Rcov: mhexD(rj["R_cov_hex"])!, zMid: mhexD(rj["z_mid_hex"])!, halfLen: mhexD(rj["half_len_hex"])!,
                                      halfWid: mhexD(rj["half_wid_hex"])!, hHull: mhexD(rj["h_hull_hex"])!, support: support, Rnom: mhexD(rj["R_nom_hex"]))
            var params = ResolveParams()
            params.silStepMM = rj["sil_step_mm"] as! Double
            params.silOutlierFrac = rj["sil_outlier_frac"] as! Double
            params.silTolPx = rj["sil_tol_px"] as! Double
            params.measuredRadius = rj["measured_radius"] as! Bool
            // 参照表：replay.json 里没有时（工作副本里没有 notes/datasets）用 --refs 给的同格式文件
            var refsObj = rj["refs"] as? [String: Any] ?? [:]
            if let rp = refsArg {
                let rr = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: rp))) as! [String: Any]
                for (k, v) in rr["refs"] as! [String: Any] where !(refsObj[k] is [String: Any]) { refsObj[k] = v }
                R.say("参照表从 \(rp) 读（\((rr["ref_paths"] as? [String: Any])?.values.map { "\($0)" }.joined(separator: "、") ?? "")）")
            }
            func ref(_ name: String) -> ReferenceTable? {
                guard let r = refsObj[name] as? [String: Any] else { return nil }
                let rows = (r["rows_hex"] as! [[Any]]).map { a -> (Double, Double, Double) in let x = a.map { mhexD($0)! }; return (x[0], x[1], x[2]) }
                return ReferenceTable(name: name, rows: rows)
            }
            let pe0 = ref("pe0"), uiuc = ref("uiuc")
            let gpu = try ReconGPU(library: .metallib(URL(fileURLWithPath: lib)))
            let psum = (tj["result"] as! [String: Any])["summary"] as! [String: Any]
            let pU = psum["vs_uiuc"] as! [String: Any], pAB = psum["ab_quality"] as! [String: Any]
            let pyDia = (tj["rec_frame"] as! [String: Any])["diameter_in"] as! Double
            let pyCR = (pU["cR_median_abs_relerr"] as? Double ?? .nan) * 100, pyB = pU["beta_median_abs_diff_deg"] as? Double ?? .nan
            R.say(String(format: "Python 原型这一次：c/R 对 UIUC %.4f%%，β %.4f°，直径 %.4f in，可信站 %d/%d", pyCR, pyB, pyDia,
                         pAB["n_reliable_stations"] as? Int ?? -1, pAB["n_stations"] as? Int ?? -1))
            var results = [String: [String: Any]]()
            var base: (Double, Double, Double, Int)? = nil
            for (label, inputs) in [("python_bitmaps", pyInputs), ("swift_v1", ordered(v1Inputs)), ("swift_v2", ordered(v2Inputs))] {
                let resolver = Resolver(gpu: gpu)
                resolver.params = params
                let t0 = nowNS()
                let (res, _, summary) = try resolver.solve(inputs, geometry: geo, pe0: pe0, uiuc: uiuc)
                let sec = secs(t0)
                let csv = ReconReport.sectionsCSV(res.rows)
                try csv.write(to: outDir.appendingPathComponent("sections_\(label).csv"), atomically: true, encoding: .utf8)
                guard let s = summary, let dia = res.diameterIn else {
                    R.say("  \(label)：\(inputs.count) 个视角，阶段 \(res.stage.rawValue)，没有截面结果")
                    results[label] = ["n_views": inputs.count, "stage": res.stage.rawValue]
                    continue
                }
                let cur = ((s.cRUIUC ?? .nan) * 100, s.betaUIUC ?? .nan, dia, s.nReliable)
                if label == "python_bitmaps" {
                    base = cur
                    // Python 原型这一次写的 final/sections.csv 与 Swift 用 Python 位图重解的是否逐字节相同
                    if let pyCSV = try? String(contentsOf: exp.appendingPathComponent("final/sections.csv"), encoding: .utf8) {
                        let same = pyCSV == csv
                        R.say("  Swift 用 Python 位图重解的 sections.csv 与原型 final/sections.csv 逐字节相同：\(same)")
                        R.json["python_bitmaps_sections_csv_identical_to_prototype"] = same
                    }
                }
                var line = String(format: "  %@：%d 个视角，c/R 对 UIUC %.4f%%，β %.4f°，直径 %.4f in，可信站 %d/%d，重解 %.2f s", label, inputs.count, cur.0, cur.1, cur.2, cur.3, s.nBand, sec)
                var r: [String: Any] = ["n_views": inputs.count, "cR_uiuc_pct": cur.0, "beta_uiuc_deg": cur.1, "diameter_in": cur.2, "n_reliable": cur.3,
                                        "n_band": s.nBand, "solve_s": sec, "views_after_area": res.viewsAfterArea.count, "views_after_span": res.viewsAfterSpan.count]
                if let b = base, label != "python_bitmaps" {
                    let dCR = abs(cur.0 - b.0), dB = abs(cur.1 - b.1), dD = abs(cur.2 - b.2) / b.2 * 100, dR = abs(cur.3 - b.3)
                    let pass = dCR <= 0.15 && dB <= 0.15 && dD <= 0.2 && dR <= 1
                    line += String(format: "；对 Python 位图的差：c/R %.4f 个百分点，β %.4f°，直径 %.4f%%，可信站 %d → %@", dCR, dB, dD, dR, pass ? "通过" : "不通过")
                    r["diff_vs_python_bitmaps"] = ["cR_uiuc_pp": dCR, "beta_uiuc_deg": dB, "diameter_pct": dD, "n_reliable": dR, "pass": pass]
                    r["sections_csv_identical_to_python_bitmaps"] = (try? String(contentsOf: outDir.appendingPathComponent("sections_python_bitmaps.csv"), encoding: .utf8)) == csv
                } else {
                    let dCR = abs(cur.0 - pyCR), dB = abs(cur.1 - pyB)
                    line += String(format: "；对 Python 原型：c/R 差 %.2g 个百分点，β 差 %.2g°，直径差 %.2g in", dCR, dB, abs(cur.2 - pyDia))
                }
                R.say(line)
                results[label] = r
            }
            R.json["resolve"] = results
        }

        R.lines += tt.lines("用时（每视角分项；Vision 在 M1 Max 上、同时有别的程序在运行）：")
        for l in tt.lines("").dropFirst() { print(l) }
        R.json["timing"] = tt.json
        let jd = try JSONSerialization.data(withJSONObject: jsonSafe(R.json), options: [.prettyPrinted, .sortedKeys])
        try jd.write(to: outDir.appendingPathComponent("mask_check.json"))
        try R.lines.joined(separator: "\n").write(to: outDir.appendingPathComponent("mask_check.txt"), atomically: true, encoding: .utf8)
        R.say("写出：\(outDir.path)/mask_check.json、mask_check.txt、sections_*.csv")
    }
}
