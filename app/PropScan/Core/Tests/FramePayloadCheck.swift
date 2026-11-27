// FramePayload.swift（共用 JSON、深度只压一次）与 FrameTiming.swift（回调计时汇总）的自测，纯逻辑，不要相机。
// 运行：app/PropScan/Core/Tests/run_payload_check.sh
import Foundation
import CoreVideo

var failures = 0
var checks = 0
func check(_ ok: Bool, _ what: String) {
    checks += 1
    if ok { print("通过  \(what)") } else { failures += 1; print("失败  \(what)") }
}
func obj(_ d: Data?) -> NSDictionary? { d.flatMap { try? JSONSerialization.jsonObject(with: $0) as? NSDictionary } }

@main
struct FramePayloadCheck {
    static func main() {
        // 1. 共用 JSON：拼接后与整份合并再序列化的内容相同
        let base: [String: Any] = ["t": 1234.5, "K": [1.0, 2.0, 3.0, 4.0], "pose": Array(repeating: 0.5, count: 16), "tracking": "追踪正常",
                                   "exif": ["ExposureTime": 0.01, "LensModel": "x"], "torch_k": NSNull()]
        let shared = SharedJSONObject(base)
        let extraRec: [String: Any] = ["i": 7, "pts": 0.25, "dropped": false, "frames_index": NSNull(), "cb_ms": 12.345]
        let extraLive: [String: Any] = ["video_len": 1000, "key": true, "depth_len": 40000, "depth_codec": "zlib", "dropped_before": 0]
        var mergedRec = base; for (k, v) in extraRec { mergedRec[k] = v }
        var mergedLive = base; for (k, v) in extraLive { mergedLive[k] = v }
        check(obj(shared.data(adding: extraRec)) == (mergedRec as NSDictionary), "本地记录一行 = 主体 + 自己的字段")
        check(obj(shared.data(adding: extraLive)) == (mergedLive as NSDictionary), "推流一帧 = 同一份主体 + 推流的字段")
        check(obj(shared.data(adding: [:])) == (base as NSDictionary), "没有额外字段时就是主体")
        let b1 = shared.baseData, b2 = shared.baseData
        check(b1 != nil && b1 == b2, "主体只序列化一次，两次取到的字节相同")
        // 同名键：以额外字段为准
        let dup = obj(shared.data(adding: ["t": 99.0, "x": 1]))
        check((dup?["t"] as? Double) == 99.0 && (dup?["x"] as? Int) == 1, "额外字段与主体同名时以额外字段为准")
        check(obj(SharedJSONObject([:]).data(adding: ["a": 1])) == (["a": 1] as NSDictionary), "主体为空对象时拼接正确")
        // 多线程同时要：结果一致
        let many = SharedJSONObject(base)
        var outs = [Data?](repeating: nil, count: 16)
        let lock = NSLock()
        DispatchQueue.concurrentPerform(iterations: 16) { i in
            let d = many.data(adding: ["i": i])
            lock.lock(); outs[i] = d; lock.unlock()
        }
        check(outs.enumerated().allSatisfy { (i, d) in (obj(d)?["i"] as? Int) == i && (obj(d)?["t"] as? Double) == 1234.5 },
              "16 个线程同时拼接，各自结果正确")

        // 2. 深度只压一次：解压后与原字节相同；codec 与 raw/depth.bin 的约定一致
        var depth = Data(count: 256 * 192 * 4)
        depth.withUnsafeMutableBytes { raw in
            let f = raw.bindMemory(to: Float.self)
            for y in 0..<192 { for x in 0..<256 { f[y * 256 + x] = (x < 20 ? 0 : 0.25 + Float(y) * 0.001) } }
        }
        var conf = Data(count: 256 * 192)
        conf.withUnsafeMutableBytes { raw in for k in 0..<raw.count { raw[k] = UInt8(k % 3 == 0 ? 2 : 1) } }
        let pk = DepthPacket(depth: depth, conf: conf, width: 256, height: 192)
        var packs = [DepthPacket.Packed?](repeating: nil, count: 8)
        DispatchQueue.concurrentPerform(iterations: 8) { i in
            let p = pk.packed
            lock.lock(); packs[i] = p; lock.unlock()
        }
        let p = packs[0]!
        check(packs.allSatisfy { $0?.depth == p.depth && $0?.conf == p.conf }, "8 个线程同时要压缩结果，拿到同一份字节")
        check(p.depthCodec == "zlib" && p.depth.count < depth.count, "深度压缩：\(depth.count) → \(p.depth.count) 字节")
        check(DepthPacket.unpack(p.depth, codec: p.depthCodec, rawLength: p.depthRawLength) == depth, "深度解压后与原字节逐字节相同")
        check(DepthPacket.unpack(p.conf!, codec: p.confCodec, rawLength: p.confRawLength) == conf, "置信度解压后与原字节逐字节相同")
        check(DepthPacket.unpack(p.depth, codec: "zlib", rawLength: p.depthRawLength + 1) == nil, "解压长度不符时返回 nil")
        // 与 Python 的 zlib.decompress(buf, -15) 相同（不带头的 DEFLATE）：写一份给 run_payload_check.sh 用 Python 核对
        if CommandLine.arguments.count > 1 {
            let dir = URL(fileURLWithPath: CommandLine.arguments[1])
            try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            try? depth.write(to: dir.appendingPathComponent("depth.raw"))
            try? p.depth.write(to: dir.appendingPathComponent("depth.z"))
        }
        // 压不小的数据保留原字节
        var noise = Data(count: 4096)
        noise.withUnsafeMutableBytes { raw in var s: UInt32 = 12345; for k in 0..<raw.count { s = s &* 1664525 &+ 1013904223; raw[k] = UInt8(s >> 24) } }
        let np = DepthPacket(depth: noise, conf: nil, width: 32, height: 32).packed
        check(np.depthCodec == "none" && np.depth == noise && np.conf == nil, "压不小的数据记 none、保留原字节")

        // 3. 计时汇总
        let ft = FrameTiming(window: 1.0)
        var summary: [String: Any]?
        for k in 0..<30 {
            ft.add(.depth, ms: Double(k))                 // 0..29：中位 14.5，九成分位 26.1，最大 29
            let cb = k < 3 ? 40.0 : 10.0                  // 3 帧超过 33 ms
            let s = ft.endFrame(callbackMs: cb, backlogMs: 50 + Double(k), now: 100.0 + Double(k) / 30.0)
            if s != nil { summary = s }
        }
        check(summary == nil, "不满 1 秒不出汇总")
        summary = ft.endFrame(callbackMs: 10, backlogMs: 80, now: 101.0)
        let st = summary?["stages"] as? [String: Any]
        let dep = st?["depth"] as? [String: Any], cbs = st?["callback"] as? [String: Any]
        check((summary?["frames"] as? Int) == 31 && (summary?["over_33ms"] as? Int) == 3, "满 1 秒出汇总：31 帧，超过 33 ms 的 3 帧")
        check((dep?["median"] as? Double) == 14.5 && (dep?["p90"] as? Double) == 26.1 && (dep?["max"] as? Double) == 29 && (dep?["n"] as? Int) == 30,
              "阶段的中位数、九成分位、最大值、次数（14.5、26.1、29、30）")
        check((cbs?["median"] as? Double) == 10 && (cbs?["max"] as? Double) == 40, "回调总时长的中位数与最大值（10、40）")
        let bl = summary?["backlog_ms"] as? [String: Any]
        check((bl?["median"] as? Double) == 65, "积压中位数（65）")
        check(ft.endFrame(callbackMs: 5, backlogMs: 1, now: 101.5) == nil, "汇总后重新计窗")
        let fl = ft.flush(now: 101.6)
        check((fl?["frames"] as? Int) == 1, "结束时把不足一秒的部分也汇总")
        let br = FrameTiming.brief(summary!)
        check((br["cb_median_ms"] as? Double) == 10 && (br["over_33ms"] as? Int) == 3 && (br["backlog_median_ms"] as? Double) == 65,
              "给 Mac 的简要：\(FrameTiming.briefText(br))")
        check(JSONSerialization.isValidJSONObject(summary!), "汇总能写进 events.jsonl（是合法的 JSON 对象）")

        // 4. 只编一遍（SharedVideoEncode.swift）：等关键帧的门
        var g = KeyGate()
        let seq: [(Bool, Bool)] = [(false, true), (true, true), (false, true), (false, false), (false, true), (false, true), (true, true), (false, true)]
        let got = seq.map { g.admit(isKey: $0.0, wanted: $0.1) }
        check(got.map { $0.pass } == [false, true, true, false, false, false, true, true] && got.map { $0.requestKey } == [true, false, false, false, true, false, false, false],
              "等关键帧的门：开始与缺一帧之后都等关键帧，每段缺口只请一次关键帧")

        // 5. 一个编码会话、两路接收：本地文件收全部帧；推流在第 40–44 帧收不下，之后等（提前出的）关键帧
        let W = 640, H = 480, N = 90
        guard let enc = SharedVideoEncoder(width: W, height: H, fps: 30) else { check(false, "建立编码会话"); exit(1) }
        let dir = URL(fileURLWithPath: CommandLine.arguments.count > 1 ? CommandLine.arguments[1] : NSTemporaryDirectory())
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let local = EncodedVideoFileWriter(url: dir.appendingPathComponent("single_encode.mov"))
        local.onNeedKey = { [weak enc] in enc?.requestKeyFrame() }
        var liveGate = KeyGate()
        var liveSent: [Int] = [], liveKeys: [Int] = [], localIdx: [Int] = [], order: [Int] = []
        for i in 0..<N {
            var pb: CVPixelBuffer?
            CVPixelBufferCreate(nil, W, H, kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                                [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary] as CFDictionary, &pb)
            CVPixelBufferLockBaseAddress(pb!, [])
            let yb = CVPixelBufferGetBaseAddressOfPlane(pb!, 0)!.assumingMemoryBound(to: UInt8.self)
            let ys = CVPixelBufferGetBytesPerRowOfPlane(pb!, 0)
            for r in 0..<H { for c in 0..<W { yb[r * ys + c] = UInt8((c + r + i * 7) & 255) } }
            let cb = CVPixelBufferGetBaseAddressOfPlane(pb!, 1)!.assumingMemoryBound(to: UInt8.self)
            memset(cb, 128, CVPixelBufferGetBytesPerRowOfPlane(pb!, 1) * H / 2)
            CVPixelBufferUnlockBaseAddress(pb!, [])
            let wanted = !(40...44).contains(i)
            var ok = false
            for _ in 0..<200 {   // 合成数据不怕等：在途满了就稍等再交
                ok = enc.submit(pb!, pts: Double(i) / 30) { f in
                    order.append(i)
                    guard let f else { return }
                    if let k = local.append(f) { localIdx.append(k) }
                    let (pass, req) = liveGate.admit(isKey: f.isKey, wanted: wanted)
                    if req { enc.requestKeyFrame() }
                    if pass { liveSent.append(i); if f.isKey { liveKeys.append(i) } }
                }
                if ok { break }
                usleep(2000)
            }
            if !ok { check(false, "第 \(i) 帧交不进编码器") }
        }
        enc.finish()
        let fin = DispatchSemaphore(value: 0); var ferr: String?
        local.finish { ferr = $0; fin.signal() }; fin.wait()
        check(order == Array(0..<N), "压好的帧按提交顺序交回（\(order.count) 帧）")
        check(ferr == nil && local.written == N && localIdx == Array(0..<N), "本地文件写入全部 \(local.written) 帧，帧号连续" + (ferr.map { "（\($0)）" } ?? ""))
        let resumed = liveSent.first { $0 > 44 }
        check(!liveSent.contains(where: { (40...44).contains($0) }) && resumed != nil && liveKeys.contains(resumed!) && resumed! < 60
              && liveSent.filter { $0 > resumed! }.count == N - 1 - resumed!,
              "推流第 40–44 帧收不下，从第 \(resumed.map(String.init) ?? "—") 帧（提前出的关键帧，正常要等到第 60 帧）接着收、之后不缺；提前出关键帧 \(enc.forcedKeys) 次")

        print("共 \(checks) 项，失败 \(failures) 项")
        exit(failures == 0 ? 0 : 1)
    }
}
