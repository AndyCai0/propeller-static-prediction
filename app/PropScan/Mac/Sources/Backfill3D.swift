import Foundation
import PropScanCore

/// 给旧会话补算三维点（2026-10-11 加）。
///
/// 2026-10-11 以前的会话，live_recon/final/ 里没有 sections_3d.json。补算就是把会话里的全部帧按时间顺序重新交给增量重建器
/// （与采集时边收边算、与命令行回放 Core/Tests/run_incremental_replay.sh 同一套计算），每 10 s 采集时间输出一次，最后严格收尾。
/// 结果写到 <补算根文件夹>/<会话文件夹名>/（final/、strict/ 各有 sections.csv、compare.json、sections_3d.json），
/// 不写回会话文件夹，所以会话里原有的 live_recon/ 不变。三维预览按 SessionSections.locate 的顺序找到它。
///
/// 与采集时的结果可能不完全相同：采集时积压会跳过个别输出，补算不跳；灰度图在这里从 JPEG 用 ImageIO 解码（采集时多数帧直接用画面缓冲）。
/// 手机端定的桨高按 propscan/phone_coverage.py 的顺序找：会话文件夹的 coverage.json → 同名手机文件夹（去掉末尾 _2 等）的 coverage.json
/// → 会话文件夹的 coverage_mac.json。
/// 计算在实时建模的同一个串行队列上（LiveRecon.queue），GPU 缓冲不会同时占两份；补算时采集的新会话要排在它后面，所以补算时不要采集。
@MainActor
final class Backfill3D: ObservableObject {
    @Published var running = false
    @Published var sessionName = ""
    @Published var done = 0
    @Published var total = 0
    @Published var status = ""
    @Published var finishedOK: Bool?

    /// 停止标志（重建队列上读、界面上写）
    final class CancelToken: @unchecked Sendable {
        private let lock = NSLock()
        private var flag = false
        func set(_ v: Bool) { lock.lock(); flag = v; lock.unlock() }
        var isSet: Bool { lock.lock(); defer { lock.unlock() }; return flag }
    }
    private let token = CancelToken()

    var progress: Double { total > 0 ? Double(done) / Double(total) : 0 }

    func cancel() { token.set(true); status = "正在停止…" }

    /// 手机端桨高（毫米）与定下的时刻（秒）
    nonisolated static func phoneHeight(sessionDir dir: URL) -> (mm: Double, atS: Double, source: String)? {
        var files = [dir.appendingPathComponent("coverage.json")]
        let name = dir.lastPathComponent
        if let r = name.range(of: #"_\d+$"#, options: .regularExpression) {
            files.append(dir.deletingLastPathComponent().appendingPathComponent(String(name[..<r.lowerBound])).appendingPathComponent("coverage.json"))
        }
        files.append(dir.appendingPathComponent("coverage_mac.json"))
        for f in files {
            guard let d = try? Data(contentsOf: f), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
                  let b = j["board"] as? [String: Any], let h = (b["prop_above_board_used_m"] as? NSNumber)?.doubleValue else { continue }
            return (1000 * h, (b["settled_at_s"] as? NSNumber)?.doubleValue ?? 0, f.path)
        }
        return nil
    }

    /// 开始补算。model：型号（空串用 meta.json 的；会话里型号写错时在这里改，例如 10-04 那份写 11x8E、实物是 11x9）。
    func start(session: SessionInfo, model modelOverride: String, pe0Root: String, uiucRoot: String, onDone: @escaping () -> Void) {
        guard !running else { return }
        running = true
        finishedOK = nil
        done = 0
        sessionName = session.name
        token.set(false)
        let token = self.token
        status = "读帧列表…"
        let dir = session.dir
        let out = SessionSections.backfillDir(session)
        let model = modelOverride.trimmingCharacters(in: .whitespaces).isEmpty ? session.meta.prop_model : modelOverride
        LiveRecon.queue.async { [weak self] in
            let result = Self.run(dir: dir, out: out, model: model, pe0Root: pe0Root, uiucRoot: uiucRoot,
                                  progress: { k, n, text in Task { @MainActor in self?.done = k; self?.total = n; if let t = text { self?.status = t } } },
                                  cancelled: { token.isSet })
            Task { @MainActor in
                guard let self else { return }
                self.running = false
                self.finishedOK = result.ok
                self.status = result.text
                onDone()
            }
        }
    }

    nonisolated static func run(dir: URL, out: URL, model: String, pe0Root: String, uiucRoot: String,
                                progress: @escaping (Int, Int, String?) -> Void, cancelled: @escaping () -> Bool) -> (ok: Bool, text: String) {
        do {
            let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("meta.json"))) as? [String: Any] ?? [:]
            guard (meta["pose_source"] as? String) == "board", let board = meta["board"] as? [String: Any] else {
                return (false, "这个会话不是板模式（meta.json 的 pose_source 不是 board），Swift 重建器不处理")
            }
            let frames = try FrameMeta.loadSession(dir)
            let raw = RawFrameInfo.load(sessionDir: dir)
            try FileManager.default.createDirectory(at: out, withIntermediateDirectories: true)
            let refs = ReferenceFiles.guess(model: model, pe0Root: URL(fileURLWithPath: pe0Root), uiucRoot: URL(fileURLWithPath: uiucRoot))
            let r = try IncrementalReconstructor(boardJSON: board, model: model, pe0: refs.pe0.flatMap { ReferenceFiles.loadPE0($0) },
                                                 uiuc: refs.uiuc.flatMap { ReferenceFiles.loadUIUC($0) }, outDir: out, params: .init())
            r.pe0Path = refs.pe0?.path
            r.uiucPath = refs.uiuc?.path
            var logText = ""
            let t0 = Date()
            r.log = { s in logText += String(format: "[%8.1fs] ", Date().timeIntervalSince(t0)) + s + "\n" }
            r.log("补算三维点：\(dir.path) → \(out.path)；型号 \(model)，UIUC \(refs.uiuc?.lastPathComponent ?? "没有找到")，PE0 \(refs.pe0?.lastPathComponent ?? "没有找到")；帧 \(frames.count)")
            if let h = phoneHeight(sessionDir: dir) {
                r.hPhoneMM = h.mm
                r.hPhoneAtS = h.atS
                r.log(String(format: "手机端桨高 %.1f mm（%.1f s 起），读自 %@", h.mm, h.atS, h.source))
            } else {
                r.log("没有找到手机端桨高（coverage.json / coverage_mac.json），按各帧搜")
            }
            for (k, f) in frames.enumerated() {
                if cancelled() {
                    r.writeRecords()
                    try? logText.write(to: out.appendingPathComponent("log.txt"), atomically: true, encoding: .utf8)
                    return (false, "已停止（第 \(k) 帧），没有收尾结果")
                }
                autoreleasepool {
                    let depth: [Float]? = (try? Data(contentsOf: f.stem.appendingPathExtension("depth"))).map { d in d.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) } }
                    let conf: [UInt8]? = (try? Data(contentsOf: f.stem.appendingPathExtension("conf"))).map { [UInt8]($0) }
                    _ = r.ingest(.init(meta: f.meta, raw: raw[f.meta.index], depth: depth, conf: conf, gray: nil,
                                       jpegURL: f.stem.appendingPathExtension("jpg")))
                }
                if k % 20 == 0 || k == frames.count - 1 {
                    progress(k + 1, frames.count, r.summaries.last.map { "第 \(k + 1)/\(frames.count) 帧；最近一次输出：\($0.stageText)" })
                }
            }
            progress(frames.count, frames.count, "最后一次输出与严格收尾…")
            let (fin, st) = autoreleasepool { r.finish() }
            r.writeRecords()
            r.log(String(format: "补算用时 %.1f s", Date().timeIntervalSince(t0)))
            try? logText.write(to: out.appendingPathComponent("log.txt"), atomically: true, encoding: .utf8)
            if fin == nil && st == nil && !FileManager.default.fileExists(atPath: out.appendingPathComponent("final/sections.csv").path) {
                return (false, "补算完成，但没有得到截面（见 \(out.path)/log.txt）")
            }
            return (true, "补算完成：\(out.path)")
        } catch {
            return (false, "补算出错：\(error)")
        }
    }
}
