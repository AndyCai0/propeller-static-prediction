import Foundation

/// 会话文件夹（FEATURES.md §3）的读取：
/// <session_id>/meta.json，frames/NNNNNN.json / .jpg / .depth / .conf。
public struct SessionFolder: Identifiable {
    public static let metaFileName = "meta.json"
    public static let framesDirName = "frames"

    public let url: URL
    /// meta.json 解析结果；文件缺失或无法解析时为 nil。
    public let meta: SessionMeta?
    /// frames/ 里 .json 的数量。
    public let frameCount: Int
    /// 文件夹修改时间。
    public let modified: Date

    public var id: String { url.lastPathComponent }
    public var name: String { url.lastPathComponent }
    public var framesURL: URL { url.appendingPathComponent(SessionFolder.framesDirName, isDirectory: true) }
    public var metaURL: URL { url.appendingPathComponent(SessionFolder.metaFileName) }

    public init(url: URL) {
        self.url = url
        self.meta = SessionFolder.readMeta(at: url)
        self.frameCount = SessionFolder.frameCount(at: url)
        self.modified = (try? url.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
    }

    public static func readMeta(at url: URL) -> SessionMeta? {
        guard let data = try? Data(contentsOf: url.appendingPathComponent(metaFileName)) else { return nil }
        return try? JSONCoding.decoder.decode(SessionMeta.self, from: data)
    }

    public static func hasMeta(at url: URL) -> Bool {
        FileManager.default.fileExists(atPath: url.appendingPathComponent(metaFileName).path)
    }

    public static func frameCount(at url: URL) -> Int {
        let frames = (try? FileManager.default.contentsOfDirectory(atPath: url.appendingPathComponent(framesDirName).path)) ?? []
        return frames.filter { $0.hasSuffix(".json") }.count
    }

    /// 列出 root 下的会话文件夹。requireMeta 为 true 时只列含 meta.json 的子文件夹。
    public static func scan(root: URL, requireMeta: Bool) -> [SessionFolder] {
        let fm = FileManager.default
        guard let dirs = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: [.isDirectoryKey, .contentModificationDateKey]) else { return [] }
        return dirs.compactMap { url -> SessionFolder? in
            guard (try? url.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true else { return nil }
            if requireMeta, !hasMeta(at: url) { return nil }
            return SessionFolder(url: url)
        }
    }

    /// 文件夹总字节数（递归）。
    public static func folderSize(_ url: URL) -> Int64 {
        guard let e = FileManager.default.enumerator(at: url, includingPropertiesForKeys: [.fileSizeKey]) else { return 0 }
        var total: Int64 = 0
        for case let f as URL in e {
            total += Int64((try? f.resourceValues(forKeys: [.fileSizeKey]).fileSize) ?? 0)
        }
        return total
    }

    /// 读一帧（header 与三段二进制）。给测试和离线工具用。
    public static func readFrame(index: Int, in url: URL) throws -> CapturedFrame {
        let stem = url.appendingPathComponent(framesDirName).appendingPathComponent(String(format: "%06d", index))
        let header = try JSONCoding.decoder.decode(FrameHeader.self, from: Data(contentsOf: stem.appendingPathExtension("json")))
        let jpg = try Data(contentsOf: stem.appendingPathExtension("jpg"))
        let depth = try Data(contentsOf: stem.appendingPathExtension("depth"))
        let conf = try? Data(contentsOf: stem.appendingPathExtension("conf"))
        return CapturedFrame(header: header, jpg: jpg, depth: depth, conf: conf)
    }
}

/// 会话文件夹的写入。同步、可抛错；调用方自己决定放在哪个队列。
/// iPhone 端录制与 Mac 端接收写出的文件逐字节相同。
public final class SessionFolderWriter {
    public let meta: SessionMeta
    public let folderURL: URL
    public let framesURL: URL
    public private(set) var framesWritten = 0
    public private(set) var bytesWritten: Int64 = 0

    /// 在 root 下建 <session_id>/frames/ 并写 meta.json。
    /// session_id 为空时用 SessionMeta.autoName()；名字里的 "/" 换成 "_"。
    /// root 下已有同名文件夹时不写进去，改名为 <session_id>_2、_3……，meta.json 里的 session_id 随之改
    /// （2026-09-24：给 Mac 端重放旧会话时按同一 session_id 把帧写回了原会话文件夹）。
    public init(root: URL, meta: SessionMeta) throws {
        var m = meta
        if m.session_id.isEmpty { m.session_id = SessionMeta.autoName() }
        m.session_id = m.session_id.replacingOccurrences(of: "/", with: "_")
        let base = m.session_id
        var n = 2
        while FileManager.default.fileExists(atPath: root.appendingPathComponent(m.session_id, isDirectory: true).path) {
            m.session_id = "\(base)_\(n)"
            n += 1
        }
        self.meta = m
        folderURL = root.appendingPathComponent(m.session_id, isDirectory: true)
        framesURL = folderURL.appendingPathComponent(SessionFolder.framesDirName, isDirectory: true)
        try FileManager.default.createDirectory(at: framesURL, withIntermediateDirectories: true)
        let metaData = try JSONCoding.metaEncoder.encode(m)
        try metaData.write(to: folderURL.appendingPathComponent(SessionFolder.metaFileName))
    }

    /// 写 frames/NNNNNN.json / .jpg / .depth，有置信度时再写 .conf。返回本帧写入的字节数。
    @discardableResult
    public func write(_ frame: CapturedFrame) throws -> Int {
        let stem = framesURL.appendingPathComponent(frame.header.fileStem)
        let json = try JSONCoding.frameEncoder.encode(frame.header)
        try json.write(to: stem.appendingPathExtension("json"))
        try frame.jpg.write(to: stem.appendingPathExtension("jpg"))
        try frame.depth.write(to: stem.appendingPathExtension("depth"))
        var total = json.count + frame.jpg.count + frame.depth.count
        if let conf = frame.conf, !conf.isEmpty {
            try conf.write(to: stem.appendingPathExtension("conf"))
            total += conf.count
        }
        framesWritten += 1
        bytesWritten += Int64(total)
        return total
    }
}
