import Foundation
import PropScanCore

/// M4：用 .venv 的 python 运行 reconstruct.py，解析 "PROGRESS k/n 文字" 行，收集日志。
@MainActor
final class PipelineRunner: ObservableObject {
    @Published var isRunning = false
    @Published var progress: Double = 0
    @Published var progressText = ""
    @Published var log: [String] = []
    @Published var lastExitCode: Int32?
    @Published var currentSession: URL?
    @Published var startedAt: Date?
    @Published var finishedAt: Date?

    private var process: Process?
    private var partial = ""

    struct Config {
        var python: URL
        var script: URL
        var session: URL
        var outDir: URL
        var refPE0: String?
        var refUIUC: String?
        var pe0Root: String?
        var uiucRoot: String?
        var extraArgs: [String] = []
    }

    func run(_ cfg: Config) {
        guard !isRunning else { return }
        var args = [cfg.script.path, cfg.session.path, "--out", cfg.outDir.path]
        if let p = cfg.refPE0, !p.isEmpty { args += ["--ref-pe0", p] }
        if let u = cfg.refUIUC, !u.isEmpty { args += ["--ref-uiuc", u] }
        if let r = cfg.pe0Root, !r.isEmpty { args += ["--pe0-root", r] }
        if let r = cfg.uiucRoot, !r.isEmpty { args += ["--uiuc-root", r] }
        args += cfg.extraArgs
        let p = Process()
        p.executableURL = cfg.python
        p.arguments = args
        p.currentDirectoryURL = cfg.script.deletingLastPathComponent()
        var env = ProcessInfo.processInfo.environment
        env["PYTHONUNBUFFERED"] = "1"
        p.environment = env
        let pipe = Pipe()
        p.standardOutput = pipe
        p.standardError = pipe
        pipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
            let d = fh.availableData
            guard !d.isEmpty, let s = String(data: d, encoding: .utf8) else { return }
            Task { @MainActor in self?.consume(s) }
        }
        p.terminationHandler = { [weak self] proc in
            pipe.fileHandleForReading.readabilityHandler = nil
            let rest = pipe.fileHandleForReading.readDataToEndOfFile()
            let s = String(data: rest, encoding: .utf8) ?? ""
            Task { @MainActor in
                guard let self else { return }
                if !s.isEmpty { self.consume(s) }
                self.flushPartial()
                self.isRunning = false
                self.lastExitCode = proc.terminationStatus
                self.finishedAt = Date()
                self.progressText = proc.terminationStatus == 0 ? "完成" : "退出码 \(proc.terminationStatus)"
                if proc.terminationStatus == 0 { self.progress = 1 }
                self.process = nil
            }
        }
        log = ["$ \(cfg.python.path) \(args.joined(separator: " "))"]
        progress = 0
        progressText = "启动中"
        lastExitCode = nil
        currentSession = cfg.session
        startedAt = Date()
        finishedAt = nil
        do {
            try p.run()
            process = p
            isRunning = true
        } catch {
            log.append("无法启动：\(error.localizedDescription)")
            progressText = "启动失败"
            lastExitCode = -1
        }
    }

    func stop() {
        process?.terminate()
    }

    private func consume(_ s: String) {
        partial += s
        while let r = partial.range(of: "\n") {
            let line = String(partial[partial.startIndex..<r.lowerBound])
            partial = String(partial[r.upperBound...])
            handle(line)
        }
    }

    private func flushPartial() {
        if !partial.isEmpty { handle(partial); partial = "" }
    }

    private func handle(_ line: String) {
        if line.hasPrefix("PROGRESS ") {
            let rest = line.dropFirst("PROGRESS ".count)
            let parts = rest.split(separator: " ", maxSplits: 1)
            if let frac = parts.first {
                let kv = frac.split(separator: "/")
                if kv.count == 2, let k = Double(kv[0]), let n = Double(kv[1]), n > 0 {
                    progress = (k - 1) / n
                    progressText = "步骤 \(kv[0])/\(kv[1])：\(parts.count > 1 ? String(parts[1]) : "")"
                }
            }
            return
        }
        log.append(line)
        if log.count > 3000 { log.removeFirst(log.count - 3000) }
    }
}
