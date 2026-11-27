// "假手机"：把一个已录好的会话的帧，按实时采集的协议和速率发给正在运行的 PropScanMac，用来在没有手机的情况下检验 Mac 端的
// 实时接收、存盘、找桨与覆盖统计。最后一个参数选发法：hevc（默认，与手机相同的 LiveHEVCEncoder 压好再发）或 raw（未压缩画面）。
// 运行：app/PropScan/Core/Tests/run_live_replay.sh <会话目录> [载入帧数=60] [发送帧率=30] [总共发送帧数] [hevc|raw] [zdepth|rawdepth]
// 第 6 个参数选深度的发法（2026-10-03）：zdepth（默认，与新版手机相同：深度与置信度用 DepthPacket 压一次，帧信息带 depth_codec 等，
// 每帧信息的主体用 SharedJSONObject 只序列化一次）或 rawdepth（旧版手机：未压缩深度，不带 depth_codec）。
// zdepth 时第 5 帧另带一份假的 timing（手机回调计时的简要），检验 Mac 实时接收页能显示、video_frames.jsonl 里不留这个键。
// hevc 发法与新版手机相同，只编一遍（SharedVideoEncoder，2026-10-03）：第 7 个参数给一个 .mov 路径时，同一次编码的样本另外
// 原样写进这个文件（EncodedVideoFileWriter，与手机本地 raw/video.mov 的写法相同），用来核对本地文件与 Mac 收到的帧数一致。
// 推流收不下的帧之后等关键帧（KeyGate），与手机相同。
// 帧来自 frames/ 里的 JPEG（解码后换成与 ARKit 相同的双平面 YCbCr），位姿、内参、深度、置信度用原来的；
// 时间戳按发送帧率重新排（相邻 1/30 秒），这样 Mac 端每秒存 10 帧 JPEG、其余只进视频，负载与真实采集相同；
// 代价是位姿变化被压到三分之一的时间里，Mac 端估计的运动模糊偏大三倍，多数帧不会计入覆盖。找桨与定位不受影响。
// 帧数超过载入的帧数时循环重发。
import Foundation
import Network
import CoreGraphics
import CoreVideo
import ImageIO

/// 把 Y 与 CbCr 两个平面装进与 ARKit 相同格式的像素缓冲（双平面 YCbCr，全量程，BT.601）。
/// 像素值是从 sRGB 的 JPEG 换算来的，所以传递函数标 sRGB、基色标 709。
/// 注意：Mac 端存出来的 JPEG 与原来的 JPEG 在中间亮度上差约 10 级（暗部和亮部不差），Core Image 没有按 sRGB 这个标注处理；
/// 压缩视频本身与原图只差约 1 级。所以"Mac 存的 JPEG 与手机存的是否一致"用假手机检验不了，要用真机采集的同一帧比较。
func makePixelBuffer(y: Data, cbcr: Data, width w: Int, height h: Int) -> CVPixelBuffer? {
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
    guard CVPixelBufferCreate(nil, w, h, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, attrs as CFDictionary, &pb) == kCVReturnSuccess, let pb else { return nil }
    CVBufferSetAttachment(pb, kCVImageBufferYCbCrMatrixKey, kCVImageBufferYCbCrMatrix_ITU_R_601_4, .shouldPropagate)
    CVBufferSetAttachment(pb, kCVImageBufferColorPrimariesKey, kCVImageBufferColorPrimaries_ITU_R_709_2, .shouldPropagate)
    CVBufferSetAttachment(pb, kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_sRGB, .shouldPropagate)
    CVPixelBufferLockBaseAddress(pb, [])
    defer { CVPixelBufferUnlockBaseAddress(pb, []) }
    y.withUnsafeBytes { src in
        let dst = CVPixelBufferGetBaseAddressOfPlane(pb, 0)!, stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        for r in 0..<h { memcpy(dst + r * stride, src.baseAddress! + r * w, w) }
    }
    cbcr.withUnsafeBytes { src in
        let dst = CVPixelBufferGetBaseAddressOfPlane(pb, 1)!, stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 1)
        for r in 0..<(h / 2) { memcpy(dst + r * stride, src.baseAddress! + r * w, w) }
    }
    return pb
}

struct Loaded {
    var info: [String: Any]
    var planes: [Data]
}

func loadFrame(_ stem: URL, tBase: Double) -> Loaded? {
    guard let head = (try? JSONSerialization.jsonObject(with: Data(contentsOf: stem.appendingPathExtension("json")))) as? [String: Any],
          let src = CGImageSourceCreateWithURL(stem.appendingPathExtension("jpg") as CFURL, nil),
          let img = CGImageSourceCreateImageAtIndex(src, 0, nil),
          let depth = try? Data(contentsOf: stem.appendingPathExtension("depth")) else { return nil }
    let conf = try? Data(contentsOf: stem.appendingPathExtension("conf"))
    let w = img.width, h = img.height
    var rgba = [UInt8](repeating: 0, count: w * h * 4)
    guard let ctx = CGContext(data: &rgba, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w * 4,
                              space: CGColorSpace(name: CGColorSpace.sRGB)!, bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue) else { return nil }
    ctx.draw(img, in: CGRect(x: 0, y: 0, width: w, height: h))
    var yPlane = Data(count: w * h), cPlane = Data(count: w * h / 2)
    yPlane.withUnsafeMutableBytes { yr in
        cPlane.withUnsafeMutableBytes { cr in
            let Y = yr.bindMemory(to: UInt8.self), C = cr.bindMemory(to: UInt8.self)
            for j in stride(from: 0, to: h, by: 2) {
                for i in stride(from: 0, to: w, by: 2) {
                    var sb: Float = 0, sr: Float = 0
                    for (dj, di) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let o = ((j + dj) * w + i + di) * 4
                        let r = Float(rgba[o]), g = Float(rgba[o + 1]), b = Float(rgba[o + 2])
                        let y = 0.299 * r + 0.587 * g + 0.114 * b
                        Y[(j + dj) * w + i + di] = UInt8(max(0, min(255, y.rounded())))
                        sb += (b - y) / 1.772; sr += (r - y) / 1.402
                    }
                    let co = (j / 2) * w + i
                    C[co] = UInt8(max(0, min(255, (128 + sb / 4).rounded())))
                    C[co + 1] = UInt8(max(0, min(255, (128 + sr / 4).rounded())))
                }
            }
        }
    }
    let ds = (head["depth_size"] as? [NSNumber])?.map { $0.intValue } ?? [0, 0]
    let info: [String: Any] = [
        "w": w, "h": h, "K": head["intrinsics"] ?? [], "pose": head["pose_arkit"] ?? [], "tracking": "追踪正常",
        "exposure_s": 0.01, "t": tBase + ((head["t_sec"] as? NSNumber)?.doubleValue ?? 0),
        "y_len": yPlane.count, "cbcr_len": cPlane.count, "depth_len": depth.count, "conf_len": conf?.count ?? 0,
        "depth_w": ds[0], "depth_h": ds[1]]
    return Loaded(info: info, planes: [yPlane, cPlane, depth] + (conf.map { [$0] } ?? []))
}

@main
struct LiveReplay {
    static func main() throws {
        let a = CommandLine.arguments
        guard a.count >= 2 else { print("用法：LiveReplay <会话目录> [载入帧数=60] [发送帧率=30] [总共发送帧数=载入帧数]"); exit(2) }
        let dir = URL(fileURLWithPath: a[1])
        let nFrames = a.count > 2 ? Int(a[2]) ?? 60 : 60
        let fps = a.count > 3 ? Double(a[3]) ?? 30 : 30
        var meta = (try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json")))) as! [String: Any]
        let name = "live_selftest_" + String(Int(Date().timeIntervalSince1970))
        meta["session_id"] = name
        meta["notes"] = "实时接收自测：由 LiveReplaySender 把 \(dir.lastPathComponent) 的帧重发，可删"
        let metaJSON = String(data: try JSONSerialization.data(withJSONObject: meta, options: [.sortedKeys]), encoding: .utf8)!

        let stems = try FileManager.default.contentsOfDirectory(at: dir.appendingPathComponent("frames"), includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "json" }.map { $0.deletingPathExtension() }.sorted { $0.lastPathComponent < $1.lastPathComponent }
        // 跳过开头追踪还没就绪的一段：取中间连续的一段
        let start = min(max(0, stems.count / 4), max(0, stems.count - nFrames))
        print("载入 \(min(nFrames, stems.count - start)) 帧（从第 \(start) 帧起），解码并换成 YCbCr……")
        var frames: [Loaded] = []
        for s in stems[start..<min(stems.count, start + nFrames)] { if let f = autoreleasepool(invoking: { loadFrame(s, tBase: 1000) }) { frames.append(f) } }
        guard let first = frames.first, let w = first.info["w"] as? Int, let h = first.info["h"] as? Int else { print("没有可用的帧"); exit(1) }
        let perFrame = first.planes.reduce(0) { $0 + $1.count }
        print("每帧 \(perFrame) 字节，按 \(fps) 帧/秒发送需要 \(String(format: "%.0f", Double(perFrame) * fps / 1e6)) MB/s")

        let browser = NWBrowser(for: .bonjour(type: PropScanStream.serviceType, domain: nil), using: .tcp)
        let found = DispatchSemaphore(value: 0)
        var endpoint: NWEndpoint?
        browser.browseResultsChangedHandler = { results, _ in if endpoint == nil, let e = results.first?.endpoint { endpoint = e; found.signal() } }
        browser.start(queue: .global())
        guard found.wait(timeout: .now() + 8) == .success, let ep = endpoint else { print("没有找到 PropScanMac（先把它打开）"); exit(1) }
        browser.cancel()

        let hevc = (a.count > 5 ? a[5] : "hevc") != "raw"
        let zdepth = (a.count > 6 ? a[6] : "zdepth") != "rawdepth"
        print("深度发法：" + (zdepth ? "压缩（新版手机）" : "未压缩（旧版手机）"))
        var encoder: SharedVideoEncoder?
        var buffers: [CVPixelBuffer] = []
        var local: EncodedVideoFileWriter?
        var gate = KeyGate()
        if hevc {
            guard let e = SharedVideoEncoder(width: w, height: h, fps: fps) else { print("无法建立 HEVC 编码"); exit(1) }
            encoder = e
            if a.count > 7 {
                let lw = EncodedVideoFileWriter(url: URL(fileURLWithPath: a[7]))
                lw.onNeedKey = { [weak e] in e?.requestKeyFrame() }
                local = lw
                print("同一次编码另写本地文件：\(a[7])")
            }
            buffers = frames.compactMap { makePixelBuffer(y: $0.planes[0], cbcr: $0.planes[1], width: w, height: h) }
            guard buffers.count == frames.count else { print("无法建立像素缓冲"); exit(1) }
            print("发法：HEVC，码率 \(e.bitrate / 1_000_000) Mbps")
        } else {
            print("发法：未压缩画面")
        }
        let sender = LiveSender(endpoint: ep, requiredInterface: nil, maxInFlight: hevc ? 90 : 6)
        sender.start(LiveBegin(name: name, width: w, height: h, fps: fps, pixel_format: hevc ? "hevc" : "420f", meta_json: metaJSON,
                               live_protocol: zdepth ? 2 : nil))
        var waited = 0
        while !sender.current.connected, waited < 100 { usleep(50_000); waited += 1 }
        guard sender.current.connected else { print("连接失败：\(sender.current.failure ?? "超时")"); exit(1) }
        print("已连接，经 \(sender.current.interface)。开始发送")
        let total = a.count > 4 ? Int(a[4]) ?? frames.count : frames.count
        let t0 = Date()
        for i in 0..<total {
            var f = frames[i % frames.count]
            // 第 3 帧故意用与第 2 帧相同的时间戳：ARKit 启动时出现过（2026-09-21 23:17），Mac 端的视频写入不能因此失败。
            f.info["t"] = 1000.0 + Double(i == 3 ? 2 : i) / fps
            let due = t0.addingTimeInterval(Double(i) / fps)
            let wait = due.timeIntervalSinceNow
            if wait > 0 { usleep(UInt32(wait * 1e6)) }
            let wanted = sender.canAccept
            if !wanted { sender.noteDropped() }
            if !wanted, encoder == nil { continue }
            if i == 5 {
                // 手机端会随帧带上自己的覆盖状态，Mac 直接显示它。这里发一份假的，检验 Mac 端能解出来（看 PropScanMac.log）。
                var st = GuideStatus()
                st.located = true; st.summary = "假手机发来的覆盖状态"; st.hint = "假手机"; st.counts[1][3] = 2
                // 会话里有手机端写的 coverage.json 时，把它记的桨的位置一起发过去，Mac 端会按这个位置在画面上画框线
                if let cd = try? Data(contentsOf: dir.appendingPathComponent("coverage.json")),
                   let cov = try? JSONSerialization.jsonObject(with: cd) as? [String: Any],
                   let loc = cov["location"] as? [String: Any],
                   let c = (loc["centre_world_m"] as? [NSNumber])?.map({ $0.floatValue }), let a = (loc["axis_world"] as? [NSNumber])?.map({ $0.floatValue }) {
                    st.centre = c; st.axis = a
                    st.radius = ((cov["nominal_radius_m"] as? NSNumber) ?? (loc["radius_est_m"] as? NSNumber))?.floatValue
                    st.raised = ((cov["prop_raise_m"] as? NSNumber)?.floatValue ?? 0) > 0
                    st.qualifies = true
                }
                if let d = try? JSONEncoder().encode(st), let obj = try? JSONSerialization.jsonObject(with: d) { f.info["guide"] = obj }
            }
            if i == 0 {
                f.info["colour"] = ["matrix": kCVImageBufferYCbCrMatrix_ITU_R_601_4 as String, "primaries": kCVImageBufferColorPrimaries_ITU_R_709_2 as String,
                                    "transfer": kCVImageBufferTransferFunction_sRGB as String]
            }
            if zdepth, i == 5 {
                f.info["timing"] = ["frames": 30, "over_33ms": 2, "cb_median_ms": 12.5, "cb_max_ms": 41.0, "backlog_median_ms": 48.0]
            }
            // 新版手机：深度压一次（DepthPacket），帧信息主体与各段长度分开（SharedJSONObject + extra）
            var depthExtra: [String: Any] = [:]
            var rest = Array(f.planes.dropFirst(2))
            if zdepth, rest.count >= 1 {
                let dw = (f.info["depth_w"] as? Int) ?? 0, dh = (f.info["depth_h"] as? Int) ?? 0
                let p = DepthPacket(depth: rest[0], conf: rest.count > 1 ? rest[1] : nil, width: dw, height: dh).packed
                depthExtra = ["depth_len": p.depth.count, "depth_codec": p.depthCodec, "depth_raw_len": p.depthRawLength,
                              "conf_len": p.conf?.count ?? 0]
                if let cc = p.confCodec { depthExtra["conf_codec"] = cc; depthExtra["conf_raw_len"] = p.confRawLength }
                rest = [p.depth] + (p.conf.map { [$0] } ?? [])
            }
            let lenKeys = ["y_len", "cbcr_len", "depth_len", "conf_len", "depth_w", "depth_h"]
            var base = f.info
            for k in lenKeys { base[k] = nil }
            let common = SharedJSONObject(base)
            guard let encoder else {
                if zdepth {
                    var e = depthExtra
                    for k in ["y_len", "cbcr_len", "depth_w", "depth_h"] { e[k] = f.info[k] }
                    sender.send(common: common, extra: e, planes: Array(f.planes.prefix(2)) + rest)
                } else {
                    sender.send(info: f.info, planes: f.planes)
                }
                continue
            }
            // 与手机端 LiveStreamer.deliver 相同的打包；同一次编码的样本另写本地文件
            var line = f.info
            for k in ["y_len", "cbcr_len"] { line[k] = nil }
            let accepted = encoder.submit(buffers[i % frames.count], pts: Double(i) / fps) { frame in
                _ = frame.flatMap { local?.append($0) }
                guard let frame else { if wanted { sender.noteDropped() }; return }
                let (pass, req) = gate.admit(isKey: frame.isKey, wanted: wanted)
                if req { encoder.requestKeyFrame() }
                guard pass else { if wanted { sender.noteDropped() }; return }
                line["video_len"] = frame.data.count
                line["key"] = frame.isKey
                line["nal_len"] = frame.nalLength
                if frame.isKey { line["params"] = frame.parameterSets.map { $0.base64EncodedString() } }
                if zdepth {
                    var e = depthExtra
                    for k in ["video_len", "key", "nal_len", "params", "depth_w", "depth_h"] { e[k] = line[k] }
                    sender.send(common: common, extra: e, planes: [frame.data] + rest)
                } else {
                    sender.send(info: line, planes: [frame.data] + rest)
                }
            }
            if !accepted, wanted { sender.noteDropped() }
        }
        encoder?.finish()
        if let local, let e = encoder {
            let fin = DispatchSemaphore(value: 0)
            var err: String?
            local.finish { err = $0; fin.signal() }
            fin.wait()
            print("本地文件写入 \(local.written) 帧" + (err.map { "，错误：\($0)" } ?? "") + "；提前出的关键帧 \(e.forcedKeys) 个，编码前丢 \(e.droppedBeforeEncode) 帧")
        }
        sender.sendFile(path: "raw/events.jsonl", data: Data("{\"event\":\"live_selftest\"}\n".utf8))
        let done = DispatchSemaphore(value: 0)
        var ack: TransferAck?
        sender.finish { ack = $0; done.signal() }
        done.wait()
        let el = Date().timeIntervalSince(t0), st = sender.current
        print(String(format: "发送 %d 帧，丢 %d 帧，用时 %.2f s，平均 %@", st.sent, st.dropped, el, TransferProgress.rateText(Double(st.bytes) / el)))
        print("Mac 端确认：" + (ack.map { "ok=\($0.ok)，\($0.files) 项，错误 \($0.errors)" } ?? "没有收到"))
        print("会话名：\(name)")
    }
}
