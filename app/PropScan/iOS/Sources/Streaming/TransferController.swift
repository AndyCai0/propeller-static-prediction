import Foundation
import Network
import PropScanCore
import UIKit

/// 采集结束后把会话文件夹传到 Mac 端，顺带量出这条通路的速度。收发协议在 PropScanCore 的 SessionTransfer.swift。
/// 找 Mac 端：与实时流同一个端口、同一个 Bonjour 服务。设置里填了 Mac 地址就直接连，否则用 Bonjour 找 _propscan._tcp。
/// 未经真机验证：数据线上能不能找到 Mac 端、系统把数据线算成哪一类网络接口，见 README §3.7。
final class TransferController: ObservableObject {
    enum Job {
        case session(URL)
        case speedTest(bytes: Int64)
    }

    @Published var progress = TransferProgress()
    @Published var running = false
    @Published var resultText = ""
    @Published var failed = false

    private var browser: NWBrowser?
    private var sender: TransferSender?
    private var timeout: DispatchWorkItem?
    private var waitingReason: String?
    private var lastLoggedState = ""

    /// 把系统的网络错误换成能照着做的说明。-65570 是系统按隐私策略拒绝，也就是没有“本地网络”权限。
    static func explain(_ e: NWError) -> String {
        if case .dns(let code) = e, code == -65570 {
            return "没有“本地网络”权限。请到 设置 › 隐私与安全性 › 本地网络，打开 PropScan，再回来重试"
        }
        return "\(e.localizedDescription)（\(e)）"
    }

    func start(_ job: Job, manualHost: String, manualPort: Int, wiredOnly: Bool) {
        guard !running else { return }
        running = true
        failed = false
        resultText = ""
        waitingReason = nil
        lastLoggedState = ""
        progress = TransferProgress()
        progress.stateText = "正在找 Mac 端"
        UIApplication.shared.isIdleTimerDisabled = true
        DiagnosticsLog.write("transfer", "开始：\(job)，手动地址「\(manualHost)」端口 \(manualPort)，只用数据线 \(wiredOnly)")
        if !manualHost.isEmpty {
            let port = NWEndpoint.Port(rawValue: UInt16(clamping: manualPort)) ?? NWEndpoint.Port(rawValue: SessionTransfer.port)!
            send(job, to: .hostPort(host: NWEndpoint.Host(manualHost), port: port), wiredOnly: wiredOnly)
            return
        }
        let params = NWParameters.tcp
        if wiredOnly { params.prohibitedInterfaceTypes = [.wifi, .cellular] } else { params.includePeerToPeer = true }
        let b = NWBrowser(for: .bonjour(type: SessionTransfer.serviceType, domain: nil), using: params)
        b.browseResultsChangedHandler = { [weak self] results, _ in
            for r in results {
                DiagnosticsLog.write("transfer", "Bonjour 结果：\(r.endpoint)，接口 \(r.interfaces.map { "\($0.name)/\($0.type)" })")
            }
            if results.isEmpty { DiagnosticsLog.write("transfer", "Bonjour 结果为空") }
            guard let self, let first = results.first else { return }
            DispatchQueue.main.async {
                guard self.running, self.sender == nil else { return }
                self.stopBrowsing()
                self.send(job, to: first.endpoint, wiredOnly: wiredOnly, interfaces: first.interfaces)
            }
        }
        b.stateUpdateHandler = { [weak self] st in
            DiagnosticsLog.write("transfer", "查找状态：\(st)")
            switch st {
            case .failed(let e):
                DispatchQueue.main.async { self?.fail("查找 Mac 端失败：\(Self.explain(e))") }
            case .waiting(let e):
                // 系统不让查找时停在这个状态，不会转成失败。最常见的是没有给 App 开“本地网络”权限。
                DispatchQueue.main.async {
                    guard let self, self.running, self.sender == nil else { return }
                    self.waitingReason = Self.explain(e)
                    self.progress.stateText = "查找受阻：\(Self.explain(e))"
                }
            default: break
            }
        }
        b.start(queue: .main)
        browser = b
        let t = DispatchWorkItem { [weak self] in
            guard let self, self.sender == nil, self.running else { return }
            if let why = self.waitingReason {
                self.fail("查找 Mac 端被系统阻止：\(why)")
                return
            }
            self.fail(wiredOnly
                ? "10 秒内没有在有线通路上找到 Mac 端。请确认数据线已连接、Mac 端 PropScanMac 已打开；找不到时打开手机的个人热点再试，或在设置里填 Mac 地址。"
                : "10 秒内没有找到 Mac 端。请确认 PropScanMac 已打开、两台设备在同一网络；或在设置里填 Mac 地址。")
        }
        timeout = t
        DispatchQueue.main.asyncAfter(deadline: .now() + 10, execute: t)
    }

    func cancel() {
        let s = sender
        fail("已取消")
        s?.cancel()
    }

    /// 一次尝试走哪条通路。
    private struct Attempt {
        var label: String
        var wiredOnly: Bool
        var interface: NWInterface?
    }

    /// 按顺序试几条通路：Bonjour 结果里有有线接口时，先逐个指定有线接口（名字以 en 开头的排前面），
    /// 再试"只禁 Wi-Fi 与蜂窝、由系统选"；没有打开"只用数据线"时，最后退回不加限制。
    /// 原因：几条通路都可用时系统会自己选 Wi-Fi（2026-09-21 真机日志），而只禁 Wi-Fi 时连接一直停在"正在连接"。
    private func send(_ job: Job, to endpoint: NWEndpoint, wiredOnly: Bool, interfaces: [NWInterface] = []) {
        var attempts: [Attempt] = []
        let wired = interfaces.filter { $0.type == .wiredEthernet }.sorted { a, b in
            (a.name.hasPrefix("en") ? 0 : 1, a.name) < (b.name.hasPrefix("en") ? 0 : 1, b.name)
        }
        for i in wired { attempts.append(Attempt(label: "指定有线接口 \(i.name)", wiredOnly: true, interface: i)) }
        if wiredOnly || !wired.isEmpty { attempts.append(Attempt(label: "禁用 Wi-Fi 与蜂窝，由系统选", wiredOnly: true, interface: nil)) }
        if !wiredOnly { attempts.append(Attempt(label: "不限制通路", wiredOnly: false, interface: nil)) }
        tryNext(job, endpoint: endpoint, attempts: attempts, forcedWired: wiredOnly)
    }

    private func tryNext(_ job: Job, endpoint: NWEndpoint, attempts: [Attempt], forcedWired: Bool) {
        guard running else { return }
        guard let a = attempts.first else {
            fail(forcedWired
                ? "数据线上的几条通路都没有连上。可以打开手机的个人热点后再试；详细原因在诊断日志里。"
                : "几条通路都没有连上。详细原因在诊断日志里。")
            return
        }
        let source: TransferSender.Source
        let name: String
        switch job {
        case .session(let url): source = .folder(url); name = url.lastPathComponent
        case .speedTest(let n): source = .zeros(n); name = "speedtest"
        }
        DiagnosticsLog.write("transfer", "尝试：\(a.label)，连接到 \(endpoint)")
        progress.stateText = "正在连接（\(a.label)）"
        let s = TransferSender(endpoint: endpoint, wiredOnly: a.wiredOnly, requiredInterface: a.interface,
                               readyTimeout: a.wiredOnly ? 5 : 10, source: source, name: name)
        s.onLog = { DiagnosticsLog.write("transfer", $0) }
        s.onProgress = { [weak self] p in
            DispatchQueue.main.async {
                guard let self else { return }
                var q = p
                if q.stateText == "正在连接" { q.stateText = "正在连接（\(a.label)）" }
                self.progress = q
                if q.stateText != self.lastLoggedState {
                    self.lastLoggedState = q.stateText
                    DiagnosticsLog.write("transfer", "状态：\(q.stateText)，接口 \(q.interface)")
                }
            }
        }
        s.onFinished = { [weak self] result in
            DispatchQueue.main.async {
                guard let self else { return }
                if case .failure(let e) = result, e.neverConnected, self.running, e.message != "已取消" {
                    DiagnosticsLog.write("transfer", "这条通路没有连上：\(e.message)")
                    self.sender = nil
                    self.tryNext(job, endpoint: endpoint, attempts: Array(attempts.dropFirst()), forcedWired: forcedWired)
                    return
                }
                switch result {
                case .success(let ack):
                    let p = self.progress
                    let rate = TransferProgress.rateText(p.averageBytesPerSecond)
                    let size = ByteCountFormatter.string(fromByteCount: ack.bytes, countStyle: .file)
                    self.failed = !ack.ok
                    self.resultText = ack.ok
                        ? "完成：\(size)，\(ack.files) 个文件，用时 \(String(format: "%.1f", p.seconds)) 秒，平均 \(rate)，经 \(p.interface)（\(a.label)）。\(p.discard ? "Mac 端确认字节数相符。" : "Mac 端已逐文件校验。")"
                        : "传完但 Mac 端报告有错误：\(ack.errors.joined(separator: "；"))"
                case .failure(let e):
                    self.failed = true
                    self.resultText = e.message
                }
                DiagnosticsLog.write("transfer", "结束：\(self.resultText)")
                self.finishUp()
            }
        }
        sender = s
        s.start()
    }

    private func fail(_ message: String) {
        DiagnosticsLog.write("transfer", "失败：\(message)")
        failed = true
        resultText = message
        progress.stateText = message
        finishUp()
    }

    private func finishUp() {
        stopBrowsing()
        sender = nil
        running = false
        UIApplication.shared.isIdleTimerDisabled = false
    }

    private func stopBrowsing() {
        timeout?.cancel()
        timeout = nil
        browser?.cancel()
        browser = nil
    }
}
