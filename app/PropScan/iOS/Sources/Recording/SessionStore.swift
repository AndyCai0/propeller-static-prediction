import Foundation
import PropScanCore

/// 会话文件夹的列表、统计、删除、打包导出。目录扫描与 meta.json 读取在 PropScanCore.SessionFolder。
enum SessionStore {
    static var sessionsRoot: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        let root = docs.appendingPathComponent("Sessions", isDirectory: true)
        try? FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        return root
    }

    struct Entry: Identifiable {
        var id: String { url.lastPathComponent }
        var url: URL
        var meta: SessionMeta?
        var frameCount: Int
        var bytes: Int64
    }

    static func list() -> [Entry] {
        SessionFolder.scan(root: sessionsRoot, requireMeta: false)
            .map { Entry(url: $0.url, meta: $0.meta, frameCount: $0.frameCount, bytes: SessionFolder.folderSize($0.url)) }
            .sorted { $0.id > $1.id }
    }

    static func delete(_ entry: Entry) {
        try? FileManager.default.removeItem(at: entry.url)
    }

    /// 用 NSFileCoordinator 的 forUploading 选项把文件夹压成 zip（系统自带，不引第三方库）。
    static func makeZip(of folder: URL) throws -> URL {
        let dest = FileManager.default.temporaryDirectory
            .appendingPathComponent("\(folder.lastPathComponent).zip")
        try? FileManager.default.removeItem(at: dest)
        var coordError: NSError?
        var copyError: Error?
        NSFileCoordinator().coordinate(readingItemAt: folder, options: .forUploading, error: &coordError) { zipURL in
            do { try FileManager.default.copyItem(at: zipURL, to: dest) } catch { copyError = error }
        }
        if let e = coordError { throw e }
        if let e = copyError { throw e }
        return dest
    }

    static func formatBytes(_ b: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: b, countStyle: .file)
    }
}
