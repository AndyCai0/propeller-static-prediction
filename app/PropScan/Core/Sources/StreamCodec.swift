import Foundation

/// 实时流的固定常量（FEATURES.md §3、I5、M1）。
public enum PropScanStream {
    /// Mac 端监听端口；iPhone 端手动地址的默认端口。
    public static let port: UInt16 = 47015
    /// Bonjour 服务类型。
    public static let serviceType = "_propscan._tcp"
    /// 每个包开头的 4 字节 magic。
    public static let magic: [UInt8] = [0x50, 0x53, 0x43, 0x4E]   // "PSCN"
    /// header JSON 的长度上限，超过视为流已错位。
    public static let maxHeaderLength = 4_000_000

    public static let typeFrame = "frame"
    public static let typeSessionStart = "session_start"
    public static let typeSessionEnd = "session_end"
}

/// 解析出来的一个包。
/// 帧格式：magic "PSCN"(4B) | header_len uint32 LE | header JSON | jpg | depth | conf。
/// header 含 "type"：frame 时其余字段与 frames/NNNNNN.json 相同，另加 jpg_len、depth_len、conf_len；
/// session_start / session_end 时其余字段为 meta.json 内容，三个长度均为 0。
public enum StreamPacket: Equatable {
    case sessionStart(SessionMeta)
    case sessionEnd(SessionMeta)
    case frame(CapturedFrame)
    /// 未知 type；payloads 已按三个长度跳过，流不会错位。
    case unknown(type: String)

    public var typeName: String {
        switch self {
        case .sessionStart: return PropScanStream.typeSessionStart
        case .sessionEnd: return PropScanStream.typeSessionEnd
        case .frame: return PropScanStream.typeFrame
        case .unknown(let t): return t
        }
    }
}

// MARK: - header 的 JSON 形状

enum PacketKeys: String, CodingKey { case type, jpg_len, depth_len, conf_len }

/// 帧包 header：FrameHeader 的全部键 + type + 三个长度，平铺在同一层。
struct FramePacketHeader: Codable {
    var header: FrameHeader
    var jpg_len: Int
    var depth_len: Int
    var conf_len: Int

    init(header: FrameHeader, jpg_len: Int, depth_len: Int, conf_len: Int) {
        self.header = header
        self.jpg_len = jpg_len
        self.depth_len = depth_len
        self.conf_len = conf_len
    }

    init(from decoder: Decoder) throws {
        header = try FrameHeader(from: decoder)
        let c = try decoder.container(keyedBy: PacketKeys.self)
        jpg_len = try c.decodeIfPresent(Int.self, forKey: .jpg_len) ?? 0
        depth_len = try c.decodeIfPresent(Int.self, forKey: .depth_len) ?? 0
        conf_len = try c.decodeIfPresent(Int.self, forKey: .conf_len) ?? 0
    }

    func encode(to encoder: Encoder) throws {
        try header.encode(to: encoder)
        var c = encoder.container(keyedBy: PacketKeys.self)
        try c.encode(PropScanStream.typeFrame, forKey: .type)
        try c.encode(jpg_len, forKey: .jpg_len)
        try c.encode(depth_len, forKey: .depth_len)
        try c.encode(conf_len, forKey: .conf_len)
    }
}

/// 会话包 header：SessionMeta 的全部键 + type + 三个长度（均为 0）。
struct SessionPacketHeader: Codable {
    var type: String
    var meta: SessionMeta

    init(type: String, meta: SessionMeta) {
        self.type = type
        self.meta = meta
    }

    init(from decoder: Decoder) throws {
        meta = try SessionMeta(from: decoder)
        let c = try decoder.container(keyedBy: PacketKeys.self)
        type = try c.decodeIfPresent(String.self, forKey: .type) ?? ""
    }

    func encode(to encoder: Encoder) throws {
        try meta.encode(to: encoder)
        var c = encoder.container(keyedBy: PacketKeys.self)
        try c.encode(type, forKey: .type)
        try c.encode(0, forKey: .jpg_len)
        try c.encode(0, forKey: .depth_len)
        try c.encode(0, forKey: .conf_len)
    }
}

/// 只读 type 与三个长度，用来决定怎么解析、怎么跳过。
struct PacketProbe: Decodable {
    var type: String?
    var jpg_len: Int?
    var depth_len: Int?
    var conf_len: Int?
}

// MARK: - 编码

public enum StreamEncoder {
    public static func sessionStart(_ meta: SessionMeta) throws -> Data {
        try packet(headerJSON: JSONCoding.frameEncoder.encode(SessionPacketHeader(type: PropScanStream.typeSessionStart, meta: meta)), payloads: [])
    }

    public static func sessionEnd(_ meta: SessionMeta) throws -> Data {
        try packet(headerJSON: JSONCoding.frameEncoder.encode(SessionPacketHeader(type: PropScanStream.typeSessionEnd, meta: meta)), payloads: [])
    }

    public static func frame(_ f: CapturedFrame) throws -> Data {
        let h = FramePacketHeader(header: f.header, jpg_len: f.jpg.count, depth_len: f.depth.count, conf_len: f.conf?.count ?? 0)
        var payloads = [f.jpg, f.depth]
        if let c = f.conf { payloads.append(c) }
        return packet(headerJSON: try JSONCoding.frameEncoder.encode(h), payloads: payloads)
    }

    public static func encode(_ p: StreamPacket) throws -> Data {
        switch p {
        case .sessionStart(let m): return try sessionStart(m)
        case .sessionEnd(let m): return try sessionEnd(m)
        case .frame(let f): return try frame(f)
        case .unknown(let t):
            struct U: Encodable { var type: String; var jpg_len = 0; var depth_len = 0; var conf_len = 0 }
            return packet(headerJSON: try JSONCoding.frameEncoder.encode(U(type: t)), payloads: [])
        }
    }

    /// magic | header_len uint32 LE | header | payloads...
    static func packet(headerJSON: Data, payloads: [Data]) -> Data {
        var out = Data()
        out.reserveCapacity(8 + headerJSON.count + payloads.reduce(0) { $0 + $1.count })
        out.append(contentsOf: PropScanStream.magic)
        var len = UInt32(headerJSON.count).littleEndian
        withUnsafeBytes(of: &len) { out.append(contentsOf: $0) }
        out.append(headerJSON)
        for p in payloads { out.append(p) }
        return out
    }
}

// MARK: - 解析

/// 增量解析：喂入任意切分的字节块，返回完整的包。magic 不对时向前搜索下一个 magic 重新同步。
public final class StreamParser {
    private var buffer = Data()
    /// 重新同步的次数（收到的字节不是从 magic 开始）。
    public private(set) var resyncCount = 0
    /// header 无法解析而丢弃的包数。
    public private(set) var badHeaderCount = 0

    public init() {}

    public var bufferedBytes: Int { buffer.count }

    public func reset() {
        buffer.removeAll(keepingCapacity: false)
    }

    public func append(_ chunk: Data) -> [StreamPacket] {
        buffer.append(chunk)
        var packets: [StreamPacket] = []
        while true {
            guard buffer.count >= 8 else { break }
            if !buffer.prefix(4).elementsEqual(PropScanStream.magic) {
                resyncCount += 1
                if let r = buffer.range(of: Data(PropScanStream.magic), in: 1..<buffer.count) {
                    buffer.removeSubrange(0..<r.lowerBound)
                } else {
                    let keep = min(3, buffer.count)
                    buffer.removeSubrange(0..<(buffer.count - keep))
                }
                continue
            }
            let hlen = Int(buffer.subdata(in: 4..<8).withUnsafeBytes { UInt32(littleEndian: $0.loadUnaligned(as: UInt32.self)) })
            guard hlen > 0, hlen < PropScanStream.maxHeaderLength else {
                badHeaderCount += 1
                buffer.removeSubrange(0..<4)
                continue
            }
            guard buffer.count >= 8 + hlen else { break }
            let hdata = buffer.subdata(in: 8..<(8 + hlen))
            guard let probe = try? JSONCoding.decoder.decode(PacketProbe.self, from: hdata) else {
                badHeaderCount += 1
                buffer.removeSubrange(0..<4)
                continue
            }
            let jl = max(0, probe.jpg_len ?? 0), dl = max(0, probe.depth_len ?? 0), cl = max(0, probe.conf_len ?? 0)
            let total = 8 + hlen + jl + dl + cl
            guard buffer.count >= total else { break }
            var off = 8 + hlen
            let jpg = buffer.subdata(in: off..<(off + jl)); off += jl
            let depth = buffer.subdata(in: off..<(off + dl)); off += dl
            let conf = buffer.subdata(in: off..<(off + cl)); off += cl
            buffer.removeSubrange(0..<total)

            let type = probe.type ?? PropScanStream.typeFrame
            switch type {
            case PropScanStream.typeSessionStart:
                if let h = try? JSONCoding.decoder.decode(SessionPacketHeader.self, from: hdata) {
                    packets.append(.sessionStart(h.meta))
                } else { badHeaderCount += 1 }
            case PropScanStream.typeSessionEnd:
                if let h = try? JSONCoding.decoder.decode(SessionPacketHeader.self, from: hdata) {
                    packets.append(.sessionEnd(h.meta))
                } else { badHeaderCount += 1 }
            case PropScanStream.typeFrame:
                if let h = try? JSONCoding.decoder.decode(FramePacketHeader.self, from: hdata) {
                    packets.append(.frame(CapturedFrame(header: h.header, jpg: jpg, depth: depth, conf: conf)))
                } else { badHeaderCount += 1 }
            default:
                packets.append(.unknown(type: type))
            }
        }
        return packets
    }
}
