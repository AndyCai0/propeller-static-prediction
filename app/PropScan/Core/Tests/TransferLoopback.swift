// 会话文件传输的回环自测：在本机起一个接收端，用同一份 Core 代码发送，核对内容并量速度。
// 运行：app/PropScan/Core/Tests/run_transfer_loopback.sh [大文件的 MB 数，默认 1024]
// 检查项：
//   1. 相对路径的安全检查：拒绝绝对路径、".."、空段、反斜杠
//   2. 传一个文件夹（小文件、空文件、中文文件名、多级目录、一个大文件）：接收端确认无误，逐文件内容相同
//   3. 纯测速模式：接收端确认字节数相符，且没有写出任何文件
//   4. 会话名带 ".." 的开始包被拒绝，接收端根目录之外没有被写入
//   5. 内存峰值不随传输量增长
// 回环速度只说明这份代码自己的上限（含两端各算一遍 SHA-256、读盘、写盘），不代表 Wi-Fi 或数据线的速度。
import Foundation
import Network
import CryptoKit

var failures = 0
func check(_ cond: Bool, _ what: String) {
    print((cond ? "PASS  " : "FAIL  ") + what)
    if !cond { failures += 1 }
}

func fillRandom(_ url: URL, bytes: Int, seed: UInt64) throws {
    FileManager.default.createFile(atPath: url.path, contents: nil)
    let h = try FileHandle(forWritingTo: url)
    var x = seed
    var left = bytes
    while left > 0 {
        try autoreleasepool {
            let n = min(left, 8 << 20)
            var d = Data(count: n)
            d.withUnsafeMutableBytes { raw in
                let p = raw.bindMemory(to: UInt64.self)
                for i in 0..<p.count { x = x &* 6364136223846793005 &+ 1442695040888963407; p[i] = x }
            }
            try h.write(contentsOf: d)
            left -= n
        }
    }
    try h.close()
}

func sha(_ url: URL) throws -> String {
    let h = try FileHandle(forReadingFrom: url)
    var hasher = SHA256()
    var more = true
    while more {
        try autoreleasepool {       // 读出来的数据是延迟释放的，不加的话自测自己会占满内存，看不出被测代码的占用
            if let d = try h.read(upToCount: 8 << 20), !d.isEmpty { hasher.update(data: d) } else { more = false }
        }
    }
    return hasher.finalize().map { String(format: "%02x", $0) }.joined()
}

func runSender(port: UInt16, source: TransferSender.Source, name: String) -> (Result<TransferAck, TransferError>, TransferProgress) {
    let sender = TransferSender(endpoint: .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: port)!),
                                wiredOnly: false, source: source, name: name)
    let sem = DispatchSemaphore(value: 0)
    var result: Result<TransferAck, TransferError> = .failure(TransferError("没有结果"))
    var last = TransferProgress()
    sender.onProgress = { last = $0 }
    sender.onFinished = { result = $0; sem.signal() }
    sender.start()
    if sem.wait(timeout: .now() + 600) == .timedOut { result = .failure(TransferError("超时")) }
    return (result, last)
}

@main
struct TransferLoopback {
    static func main() throws {
        let bigMB = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1]) ?? 1024 : 1024

        // 1. 路径安全
        check(SessionTransfer.safeComponents("frames/000001.jpg") == ["frames", "000001.jpg"]
              && SessionTransfer.safeComponents("/etc/passwd") == nil && SessionTransfer.safeComponents("../x") == nil
              && SessionTransfer.safeComponents("a/../../x") == nil && SessionTransfer.safeComponents("a//b") == nil
              && SessionTransfer.safeComponents("a\\b") == nil && SessionTransfer.safeComponents("") == nil
              && SessionTransfer.safeComponents("~/x") == nil, "相对路径的安全检查")

        let fm = FileManager.default
        let tmp = fm.temporaryDirectory.appendingPathComponent("propscan_transfer_\(ProcessInfo.processInfo.processIdentifier)")
        defer { try? fm.removeItem(at: tmp) }
        let src = tmp.appendingPathComponent("src/20260921_000000_rear_test")
        let dstRoot = tmp.appendingPathComponent("dst")
        try fm.createDirectory(at: src.appendingPathComponent("frames"), withIntermediateDirectories: true)
        try fm.createDirectory(at: src.appendingPathComponent("raw/备注 文件夹"), withIntermediateDirectories: true)
        try fm.createDirectory(at: dstRoot, withIntermediateDirectories: true)
        try Data("{\"session_id\":\"test\"}".utf8).write(to: src.appendingPathComponent("meta.json"))
        try fillRandom(src.appendingPathComponent("frames/000000.jpg"), bytes: 1_234_567, seed: 1)
        try fillRandom(src.appendingPathComponent("frames/000000.depth"), bytes: 147_456, seed: 2)
        try Data().write(to: src.appendingPathComponent("frames/empty.conf"))
        try fillRandom(src.appendingPathComponent("raw/备注 文件夹/说明.txt"), bytes: 4 << 20, seed: 3)      // 正好一整块
        try fillRandom(src.appendingPathComponent("raw/video.mov"), bytes: bigMB << 20, seed: 4)

        let receiver = TransferReceiver(root: dstRoot)
        var finished: [(TransferAck, URL?)] = []
        let finishedLock = NSLock()
        receiver.onFinished = { a, u in finishedLock.lock(); finished.append((a, u)); finishedLock.unlock() }
        try receiver.start(port: 0, advertise: false)
        var waited = 0
        while receiver.actualPort == nil, waited < 100 { usleep(50_000); waited += 1 }
        guard let port = receiver.actualPort else { check(false, "接收端没有启动"); exit(1) }

        // 2. 传文件夹
        let (r1, p1) = runSender(port: port, source: .folder(src), name: src.lastPathComponent)
        if case .success(let ack) = r1 {
            check(ack.ok && ack.files == 6 && ack.errors.isEmpty, "接收端确认无误：\(ack.files) 个文件，\(ack.bytes) 字节，错误 \(ack.errors)")
            var same = true
            for f in try TransferSender.listFiles(src) {
                let a = f.url!, b = dstRoot.appendingPathComponent(src.lastPathComponent).appendingPathComponent(f.path)
                let ha = try sha(a)
                let hb = fm.fileExists(atPath: b.path) ? try sha(b) : "缺失"
                if ha != hb { same = false; print("  不一致：\(f.path)") }
            }
            check(same, "逐文件内容相同（SHA-256）")
            print(String(format: "  回环传文件夹：%.0f MB，发送端用时 %.2f s，平均 %@；接收端用时 %.2f s",
                         Double(ack.bytes) / 1e6, p1.seconds, TransferProgress.rateText(p1.averageBytesPerSecond), ack.seconds))
            check(p1.interface.contains("回环") || !p1.interface.isEmpty, "发送端报告了网络接口：\(p1.interface)")
        } else if case .failure(let e) = r1 {
            check(false, "传文件夹失败：\(e.message)")
        }

        // 3. 纯测速
        let before = (try? fm.contentsOfDirectory(atPath: dstRoot.path).count) ?? -1
        let n: Int64 = Int64(bigMB) << 21
        let (r2, p2) = runSender(port: port, source: .zeros(n), name: "speedtest")
        if case .success(let ack) = r2 {
            let after = (try? fm.contentsOfDirectory(atPath: dstRoot.path).count) ?? -2
            check(ack.ok && ack.bytes == n && before == after, "纯测速：字节数相符，接收端没有写出文件")
            print(String(format: "  回环纯测速：%.0f MB，平均 %@", Double(n) / 1e6, TransferProgress.rateText(p2.averageBytesPerSecond)))
        } else if case .failure(let e) = r2 {
            check(false, "纯测速失败：\(e.message)")
        }

        // 4. 不安全的会话名
        let (r3, _) = runSender(port: port, source: .folder(src.appendingPathComponent("frames")), name: "../evil")
        var rejected = false
        if case .success(let ack) = r3 { rejected = !ack.ok }
        if case .failure = r3 { rejected = true }
        check(rejected && !fm.fileExists(atPath: tmp.appendingPathComponent("evil").path), "会话名带 \"..\" 被拒绝，根目录之外没有写入")

        // 5. 内存：发送端读出来的数据如果不及时释放，占用会随已传字节数增长，在手机上传几 GB 就会被系统终止。
        var usage = rusage()
        getrusage(RUSAGE_SELF, &usage)
        let peakMB = Double(usage.ru_maxrss) / 1e6
        check(peakMB < 400, String(format: "整个自测的内存峰值 %.0f MB，不随传输量增长（上限 400 MB）", peakMB))

        usleep(300_000)
        finishedLock.lock()
        check(finished.count == 3 && finished[0].1 != nil && finished[1].1 == nil, "接收端回调三次：传文件夹给出存放位置，纯测速没有")
        finishedLock.unlock()
        receiver.stop()
        print(failures == 0 ? "全部通过" : "有 \(failures) 项未通过")
        exit(failures == 0 ? 0 : 1)
    }
}
