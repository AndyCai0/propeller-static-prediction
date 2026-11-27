// 流帧格式往返自测：只依赖 Foundation。
// 运行：app/PropScan/Core/Tests/run_roundtrip.sh
// 检查项：
//   1. 编码 → 解析 → 得到的包与原始包相等（header 字段、三段负载逐字节相同）
//   2. 解析出的包再编码 → 与原始字节逐字节相同
//   3. 任意切分喂入解析器结果不变；前面混入垃圾字节能重新同步
//   4. pose_arkit 为 nil 时写成 JSON null；session_start/session_end 三个长度为 0；端口 47015
//   5. 其它来源（例如 tools/send_session.py）发来的、只带 type 的 session_end 也能解析
import Foundation

var failures = 0
func check(_ cond: Bool, _ what: String) {
    print((cond ? "PASS  " : "FAIL  ") + what)
    if !cond { failures += 1 }
}

func randomData(_ n: Int, seed: UInt64) -> Data {
    var x = seed
    var d = Data(count: n)
    d.withUnsafeMutableBytes { raw in
        for i in 0..<n {
            x = x &* 6364136223846793005 &+ 1442695040888963407
            raw[i] = UInt8(truncatingIfNeeded: x >> 33)
        }
    }
    return d
}

@main
struct StreamRoundTrip {
  static func main() {
    // ---- 样本
    let meta = SessionMeta.make(propModel: "APC 10x4.7SF", route: .rear, notes: "往返自测 / 斜杠 \"引号\" 中文",
                                device: "iPhone18,2", osVersion: "iOS 26.0",
                                date: Date(timeIntervalSince1970: 1_789_000_000.25))
    let pose: [Float] = (0..<16).map { Float($0) * 0.1 - 0.3 }
    let h0 = FrameHeader(index: 0, t_sec: 0.0, intrinsics: [1523.7, 1523.7, 959.5, 719.5],
                         rgb_size: [1920, 1440], depth_size: [256, 192], pose_arkit: pose, has_conf: true)
    let h1 = FrameHeader(index: 1, t_sec: 0.1, intrinsics: [1523.7, 1523.7, 959.5, 719.5],
                         rgb_size: [1920, 1440], depth_size: [256, 192], pose_arkit: nil, has_conf: false)
    let f0 = CapturedFrame(header: h0, jpg: randomData(5000, seed: 1), depth: randomData(256 * 192 * 4, seed: 2), conf: randomData(256 * 192, seed: 3))
    let f1 = CapturedFrame(header: h1, jpg: randomData(777, seed: 4), depth: randomData(256 * 192 * 4, seed: 5), conf: nil)
    let originals: [StreamPacket] = [.sessionStart(meta), .frame(f0), .frame(f1), .sessionEnd(meta)]

    // ---- 1 + 2：编码、解析、比较、再编码
    var encoded: [Data] = []
    do {
        encoded = try originals.map { try StreamEncoder.encode($0) }
    } catch {
        check(false, "编码抛错：\(error)")
        exit(1)
    }
    let stream = encoded.reduce(Data()) { $0 + $1 }
    check(stream.count == encoded.reduce(0) { $0 + $1.count }, "总字节数 \(stream.count)")

    let parser = StreamParser()
    let decoded = parser.append(stream)
    check(decoded.count == originals.count, "一次喂入解析出 \(decoded.count) 个包（期望 \(originals.count)）")
    check(parser.bufferedBytes == 0, "解析后缓冲区为空")
    check(parser.resyncCount == 0 && parser.badHeaderCount == 0, "无重新同步、无坏 header")
    for (i, (a, b)) in zip(originals, decoded).enumerated() {
        check(a == b, "包 \(i) \(a.typeName)：解析结果与原始包相等（header 字段与负载逐字节）")
        if case .frame(let fa) = a, case .frame(let fb) = b {
            check(fa.jpg == fb.jpg && fa.depth == fb.depth && fa.conf == fb.conf, "包 \(i) 负载 jpg/depth/conf 逐字节相同")
        }
        let re = (try? StreamEncoder.encode(b)) ?? Data()
        check(re == encoded[i], "包 \(i) 再编码与原始字节逐字节相同（\(encoded[i].count) 字节）")
    }

    // ---- 3：任意切分 + 垃圾前缀
    for chunk in [1, 7, 1000, 65_536] {
        let p = StreamParser()
        var out: [StreamPacket] = []
        var off = 0
        while off < stream.count {
            let end = min(off + chunk, stream.count)
            out += p.append(stream.subdata(in: off..<end))
            off = end
        }
        check(out == originals, "按 \(chunk) 字节切分喂入，结果不变")
    }
    do {
        let p = StreamParser()
        var junk = Data([0x00, 0x50, 0x53, 0x43, 0x41, 0xFF])   // 含一个假 magic 前缀 "PSCA"
        junk.append(stream)
        let out = p.append(junk)
        check(out == originals && p.resyncCount > 0, "垃圾前缀后重新同步（resync=\(p.resyncCount)）")
    }

    // ---- 4：格式细节
    let h1json = String(decoding: try! JSONCoding.frameEncoder.encode(h1), as: UTF8.self)
    check(h1json.contains("\"pose_arkit\":null"), "pose_arkit 为 nil 时写 null：\(h1json)")
    func headerJSON(_ d: Data) -> String {
        let hlen = Int(d.subdata(in: 4..<8).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
        return String(decoding: d.subdata(in: 8..<(8 + hlen)), as: UTF8.self)
    }
    let ssJSON = headerJSON(encoded[0])
    check(ssJSON.contains("\"type\":\"session_start\"") && ssJSON.contains("\"jpg_len\":0") && ssJSON.contains("\"depth_len\":0") && ssJSON.contains("\"conf_len\":0"),
          "session_start header 含 type 且三个长度为 0")
    check(encoded[0].count == 8 + ssJSON.utf8.count, "session_start 包没有负载")
    check(headerJSON(encoded[3]).contains("\"type\":\"session_end\""), "session_end header 含 type")
    let fJSON = headerJSON(encoded[1])
    check(fJSON.contains("\"type\":\"frame\"") && fJSON.contains("\"jpg_len\":5000") && fJSON.contains("\"conf_len\":\(256 * 192)"), "frame header 含 type 与三段长度")
    check(encoded[1].prefix(4).elementsEqual([0x50, 0x53, 0x43, 0x4E]), "magic 为 PSCN")
    check(PropScanStream.port == 47015 && PropScanStream.serviceType == "_propscan._tcp", "端口 47015，服务 _propscan._tcp")
    check(ssJSON.contains("\"session_id\":\"\(meta.session_id)\""), "session_start 含 meta.json 全部字段（session_id=\(meta.session_id)）")

    // ---- 5：外部来源的宽松解析
    func rawPacket(_ json: String, payload: Data = Data()) -> Data {
        var d = Data([0x50, 0x53, 0x43, 0x4E])
        var len = UInt32(json.utf8.count).littleEndian
        withUnsafeBytes(of: &len) { d.append(contentsOf: $0) }
        d.append(contentsOf: Array(json.utf8))
        d.append(payload)
        return d
    }
    do {
        let p = StreamParser()
        let out = p.append(rawPacket("{\"type\": \"session_end\", \"jpg_len\": 0, \"depth_len\": 0, \"conf_len\": 0}"))
        if case .sessionEnd(let m)? = out.first { check(m.session_id == "", "只带 type 的 session_end 可解析（send_session.py 的形式）") }
        else { check(false, "只带 type 的 session_end 可解析") }
        let out2 = p.append(rawPacket("{\"type\":\"frame\",\"index\":3,\"t_sec\":0.3,\"intrinsics\":[1,1,0,0],\"rgb_size\":[4,2],\"depth_size\":[2,1],\"pose_arkit\":null,\"has_conf\":false,\"jpg_len\":2,\"depth_len\":8}",
                                       payload: Data([1, 2, 0, 0, 0, 0, 0, 0, 0, 0])))
        if case .frame(let f)? = out2.first {
            check(f.header.index == 3 && f.jpg == Data([1, 2]) && f.depth.count == 8 && f.conf == nil, "缺 conf_len 的帧按 0 处理")
        } else { check(false, "缺 conf_len 的帧按 0 处理") }
        let out3 = p.append(rawPacket("{\"type\":\"ping\",\"jpg_len\":0,\"depth_len\":0,\"conf_len\":0}"))
        check(out3 == [.unknown(type: "ping")], "未知 type 不使流错位")
    }

    print(failures == 0 ? "ROUNDTRIP PASS" : "ROUNDTRIP FAIL (\(failures))")
    exit(failures == 0 ? 0 : 1)
  }
}
