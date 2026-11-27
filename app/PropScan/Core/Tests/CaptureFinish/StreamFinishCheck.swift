import Foundation
import Network
import PropScanCore

enum DiagnosticsLog { static func write(_ category: String, _ message: String) {} }
@main
struct StreamFinishCheck {
    static func check(_ value: @autoclosure () -> Bool, _ label: String) {
        guard value() else { print("FAIL \(label)"); exit(1) }
        print("PASS \(label)")
    }
    static func main() throws {
        let queue = DispatchQueue(label: "finish.check.receive")
        let listener = try NWListener(using: .tcp, on: .any)
        let ready = DispatchSemaphore(value: 0), connected = DispatchSemaphore(value: 0), end = DispatchSemaphore(value: 0)
        let lock = NSLock()
        var packets: [StreamPacket] = []
        listener.stateUpdateHandler = { if case .ready = $0 { ready.signal() } }
        listener.newConnectionHandler = { c in
            let parser = StreamParser()
            func receive() {
                c.receive(minimumIncompleteLength: 1, maximumLength: 65536) { data, _, complete, error in
                    if let data {
                        let got = parser.append(data)
                        lock.lock(); packets.append(contentsOf: got); lock.unlock()
                        for p in got { if case .sessionEnd = p { end.signal() } }
                    }
                    if !complete && error == nil { receive() } else { c.cancel() }
                }
            }
            c.start(queue: queue); receive()
        }
        listener.start(queue: queue)
        check(ready.wait(timeout: .now() + 5) == .success, "本机JPEG接收端启动")
        let client = StreamClient(manualHost: "127.0.0.1", manualPort: Int(listener.port!.rawValue))
        client.onState = { if $0.isConnected { connected.signal() } }
        let meta = SessionMeta.make(propModel: "test 10x5", route: .rear, notes: "", device: "test", osVersion: "test")
        client.sendSessionStart(meta: meta); client.start()
        check(connected.wait(timeout: .now() + 5) == .success, "普通流已连接")
        let header = FrameHeader(index: 0, t_sec: 0, intrinsics: [1,1,0,0], rgb_size: [2,2], depth_size: [2,2], pose_arkit: nil, has_conf: false)
        client.send(CapturedFrame(header: header, jpg: Data(repeating: 3, count: 1_000_000), depth: Data(repeating: 0, count: 16), conf: nil))
        let finished = DispatchGroup()
        var outcomes: [CaptureFinishPipeline.Outcome] = []
        for _ in 0..<2 {
            finished.enter()
            client.finish(meta: meta) { result in lock.lock(); outcomes.append(result); lock.unlock(); finished.leave() }
        }
        check(finished.wait(timeout: .now() + 8) == .success, "发送完成回调和重复finish均返回")
        check(end.wait(timeout: .now() + 5) == .success, "接收端实际收到结束包")
        lock.lock(); let result = outcomes; let received = packets; lock.unlock()
        check(result.count == 2 && result.allSatisfy { if case .completed = $0 { return true }; return false }, "普通流发送收尾成功且结果一致")
        check(received.count == 3 && received.map(\.typeName) == ["session_start", "frame", "session_end"], "最后帧位于结束包之前且未重复结束")
        let offline = StreamClient(manualHost: "127.0.0.1", manualPort: 1)
        let failed = DispatchSemaphore(value: 0)
        var failure: CaptureFinishPipeline.Outcome?
        offline.finish(meta: meta) { failure = $0; failed.signal() }
        check(failed.wait(timeout: .now() + 3) == .success, "未连接收尾没有挂起")
        if case .failed = failure { check(true, "未连接没有报告发送成功") } else { check(false, "未连接没有报告发送成功") }
        listener.cancel()
        print("STREAM FINISH PASS")
    }
}
