import Foundation
import PropScanCore

/// I6 本地录制：用 PropScanCore.SessionFolderWriter 按 FEATURES.md §3 写会话文件夹。
/// 写盘在独立串行队列，不丢帧；这里只管队列与错误，文件格式在 Core。
final class SessionRecorder {
    let meta: SessionMeta
    let folderURL: URL
    let framesURL: URL
    private let writer: SessionFolderWriter
    private let ioQueue = DispatchQueue(label: "propscan.recorder.io", qos: .utility)
    private var lastError: String?

    init(meta: SessionMeta) throws {
        writer = try SessionFolderWriter(root: SessionStore.sessionsRoot, meta: meta)
        self.meta = writer.meta
        folderURL = writer.folderURL
        framesURL = writer.framesURL
    }

    func write(_ frame: CapturedFrame, completion: ((Int64, Int, String?) -> Void)? = nil) {
        ioQueue.async { [self] in
            do {
                try writer.write(frame)
            } catch {
                lastError = "写盘失败：\(error.localizedDescription)"
            }
            completion?(writer.bytesWritten, writer.framesWritten, lastError)
        }
    }

    /// 等待所有排队的写入完成。
    func finish(_ done: @escaping (String?) -> Void) {
        ioQueue.async { [self] in done(lastError) }
    }
}
