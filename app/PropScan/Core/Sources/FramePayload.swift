import Foundation

// 一帧的附带信息与深度，在本地原始记录与实时推流之间共用（2026-10-03 Andy 定的改法：深度只转一次、压缩只做一次、
// 每帧信息只序列化一次，且都不在 ARKit 的回调线程上做）。纯逻辑，两端与自测共用。

/// 一帧信息的 JSON，只序列化一次。
///
/// base 是记录与推流都要的那部分（内参、位姿、曝光、EXIF 等，占一行的绝大部分字节）。各方另有少量自己的字段
/// （本地记录的 i、pts、dropped、frames_index、cb_ms；推流的 video_len、depth_len、guide 等），用 data(adding:) 拼上：
/// base 只在第一次被要时序列化，之后各方复用同一份字节，只把自己的字段另外序列化后接在后面。
/// 线程安全：第一个来要的线程负责序列化，同时来的等它做完。调用方应在回调之外的线程上要。
/// 拼出来的仍是一个 JSON 对象，键的顺序是 base 的键（排过序）在前、额外字段（排过序）在后；读的一方按键取值，不受顺序影响。
public final class SharedJSONObject {
    public let base: [String: Any]
    private let lock = NSLock()
    private var cached: Data?
    private var done = false

    public init(_ base: [String: Any]) { self.base = base }

    /// base 的 JSON 字节（不含换行）；不能序列化时为 nil。
    public var baseData: Data? {
        lock.lock(); defer { lock.unlock() }
        if !done {
            done = true
            if JSONSerialization.isValidJSONObject(base) {
                cached = try? JSONSerialization.data(withJSONObject: base, options: [.sortedKeys])
            }
        }
        return cached
    }

    /// base 加上 extra 的 JSON 字节。extra 与 base 有同名键时（不该出现），整份合并后重新序列化，以 extra 为准。
    public func data(adding extra: [String: Any]) -> Data? {
        if extra.isEmpty { return baseData }
        if extra.keys.contains(where: { base[$0] != nil }) {
            var merged = base
            for (k, v) in extra { merged[k] = v }
            guard JSONSerialization.isValidJSONObject(merged) else { return nil }
            return try? JSONSerialization.data(withJSONObject: merged, options: [.sortedKeys])
        }
        guard let b = baseData, JSONSerialization.isValidJSONObject(extra),
              let e = try? JSONSerialization.data(withJSONObject: extra, options: [.sortedKeys]) else { return nil }
        return Self.splice(b, e)
    }

    /// 把两个 JSON 对象的字节拼成一个：去掉前者结尾的 "}" 与后者开头的 "{"，中间加 ","。任一方为空对象时直接用另一方。
    static func splice(_ a: Data, _ b: Data) -> Data {
        let aEmpty = a.count <= 2, bEmpty = b.count <= 2
        if bEmpty { return a }
        if aEmpty { return b }
        var out = Data(capacity: a.count + b.count)
        out.append(a.prefix(a.count - 1))
        out.append(0x2C)                      // ","
        out.append(b.suffix(b.count - 1))
        return out
    }
}

/// 一份深度（float32 小端，米）与置信度（uint8），以及只做一次的 zlib 压缩。
///
/// 压缩用 Apple 的 .zlib（不带头的 DEFLATE，RFC 1951），与 raw/depth.bin 的存法相同，所以压好的字节可以原样写进 depth.bin，
/// 也可以原样推给 Mac，Mac 再原样写进它那份 depth.bin。压缩后不比原来小时保留原字节，codec 记 "none"。
/// 线程安全：第一个来要 packed 的线程负责压缩，之后各方复用。调用方应在回调之外的线程上要。
public final class DepthPacket {
    public struct Packed {
        public var depth: Data
        public var depthCodec: String        // "zlib" 或 "none"
        public var depthRawLength: Int
        public var conf: Data?
        public var confCodec: String?
        public var confRawLength: Int
    }

    public let depth: Data
    public let conf: Data?
    public let width: Int
    public let height: Int
    private let lock = NSLock()
    private var cached: Packed?

    public init(depth: Data, conf: Data?, width: Int, height: Int) {
        self.depth = depth; self.conf = conf; self.width = width; self.height = height
    }

    public var packed: Packed {
        lock.lock(); defer { lock.unlock() }
        if let cached { return cached }
        let (d, dc) = Self.pack(depth)
        var p = Packed(depth: d, depthCodec: dc, depthRawLength: depth.count, conf: nil, confCodec: nil, confRawLength: 0)
        if let conf {
            let (c, cc) = Self.pack(conf)
            p.conf = c; p.confCodec = cc; p.confRawLength = conf.count
        }
        cached = p
        return p
    }

    public static func pack(_ d: Data) -> (Data, String) {
        if let z = try? (d as NSData).compressed(using: .zlib) as Data, z.count < d.count { return (z, "zlib") }
        return (d, "none")
    }

    /// 按 codec 还原。codec 为 "zlib" 时解压并核对长度；其余原样返回。长度不符或解不开时返回 nil。
    public static func unpack(_ d: Data, codec: String?, rawLength: Int) -> Data? {
        guard codec == "zlib" else { return d }
        guard let out = try? (d as NSData).decompressed(using: .zlib) as Data, out.count == rawLength else { return nil }
        return out
    }
}
