import Foundation

/// 诊断日志：写到 App 的 Documents/Logs/app.log。开发时可以从 Mac 上用 devicectl 直接取回，
/// 也能在「文件」App 的「我的 iPhone › PropScan › Logs」里看到。超过 1 MB 时把旧的改名为 app.old.log 重新开始。
/// 只记网络查找、连接和传输的状态变化，不记画面和位姿。
enum DiagnosticsLog {
    private static let queue = DispatchQueue(label: "propscan.diag")
    private static let formatter: DateFormatter = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSS"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f
    }()

    static var fileURL: URL {
        let docs = FileManager.default.urls(for: .documentDirectory, in: .userDomainMask)[0]
        return docs.appendingPathComponent("Logs/app.log")
    }

    static func write(_ category: String, _ message: String) {
        let line = "\(formatter.string(from: Date())) [\(category)] \(message)\n"
        queue.async {
            let url = fileURL
            let fm = FileManager.default
            try? fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? Int, size > 1_000_000 {
                let old = url.deletingLastPathComponent().appendingPathComponent("app.old.log")
                try? fm.removeItem(at: old)
                try? fm.moveItem(at: url, to: old)
            }
            if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
            if let h = try? FileHandle(forWritingTo: url) {
                _ = try? h.seekToEnd()
                try? h.write(contentsOf: Data(line.utf8))
                try? h.close()
            }
        }
    }
}
