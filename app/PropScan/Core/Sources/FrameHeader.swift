import Foundation

/// FEATURES.md §3 frames/NNNNNN.json。键名逐字对应。
/// pose_arkit 为 nil 时必须写成 JSON null（不能省略键），所以手写 encode。
public struct FrameHeader: Codable, Equatable {
    public var index: Int
    public var t_sec: Double
    public var intrinsics: [Double]     // [fx, fy, cx, cy]，按彩色帧像素
    public var rgb_size: [Int]          // [w, h]
    public var depth_size: [Int]        // [w, h]
    public var pose_arkit: [Float]?     // 16 个数，列主序 4x4；无位姿时 null
    public var has_conf: Bool

    enum CodingKeys: String, CodingKey {
        case index, t_sec, intrinsics, rgb_size, depth_size, pose_arkit, has_conf
    }

    public init(index: Int, t_sec: Double, intrinsics: [Double], rgb_size: [Int],
                depth_size: [Int], pose_arkit: [Float]?, has_conf: Bool) {
        self.index = index
        self.t_sec = t_sec
        self.intrinsics = intrinsics
        self.rgb_size = rgb_size
        self.depth_size = depth_size
        self.pose_arkit = pose_arkit
        self.has_conf = has_conf
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        index = try c.decode(Int.self, forKey: .index)
        t_sec = try c.decode(Double.self, forKey: .t_sec)
        intrinsics = try c.decode([Double].self, forKey: .intrinsics)
        rgb_size = try c.decode([Int].self, forKey: .rgb_size)
        depth_size = try c.decode([Int].self, forKey: .depth_size)
        pose_arkit = try c.decodeIfPresent([Float].self, forKey: .pose_arkit)
        has_conf = try c.decode(Bool.self, forKey: .has_conf)
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(index, forKey: .index)
        try c.encode(t_sec, forKey: .t_sec)
        try c.encode(intrinsics, forKey: .intrinsics)
        try c.encode(rgb_size, forKey: .rgb_size)
        try c.encode(depth_size, forKey: .depth_size)
        try c.encode(pose_arkit, forKey: .pose_arkit)   // Optional 编码：nil 写成 null
        try c.encode(has_conf, forKey: .has_conf)
    }

    /// 文件名主体，六位补零。
    public var fileStem: String { String(format: "%06d", index) }

    public var depthWidth: Int { depth_size.count == 2 ? depth_size[0] : 0 }
    public var depthHeight: Int { depth_size.count == 2 ? depth_size[1] : 0 }
    public var hasPose: Bool { pose_arkit != nil }
}

/// 一帧：header 加三段二进制。iPhone 端写盘、发送、预览和 Mac 端接收、写盘、显示共用同一份。
public struct CapturedFrame: Equatable {
    public var header: FrameHeader
    public var jpg: Data
    public var depth: Data          // float32 小端，depth_w*depth_h，单位米，0 表示无效
    public var conf: Data?          // uint8，0/1/2，仅后置路且设置允许时有；空 Data 视同没有

    public init(header: FrameHeader, jpg: Data, depth: Data, conf: Data?) {
        self.header = header
        self.jpg = jpg
        self.depth = depth
        self.conf = (conf?.isEmpty ?? true) ? nil : conf
    }
}

/// 两端共用的 JSON 编解码器。header JSON 只走 JSONEncoder（键排序、不转义斜杠），
/// 不经 JSONSerialization 转手，这样编码→解码→再编码逐字节相同。
public enum JSONCoding {
    public static let frameEncoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.sortedKeys, .withoutEscapingSlashes]
        return e
    }()
    public static let metaEncoder: JSONEncoder = {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
        return e
    }()
    public static let decoder = JSONDecoder()
}
