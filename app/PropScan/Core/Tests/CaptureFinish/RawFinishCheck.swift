import Foundation
import AVFoundation
import CoreVideo

@main
struct RawFinishCheck {
    static func require(_ condition: @autoclosure () -> Bool, _ label: String) {
        guard condition() else { print("FAIL \(label)"); exit(1) }
        print("PASS \(label)")
    }
    static func wait(_ recorder: RawRecorder, count: Int) -> [String?] {
        let group = DispatchGroup(), lock = NSLock()
        var errors: [String?] = []
        for _ in 0..<count {
            group.enter()
            recorder.finish { error in
                lock.lock(); errors.append(error); lock.unlock()
                group.leave()
            }
        }
        require(group.wait(timeout: .now() + 20) == .success, "收尾回调没有超时")
        return errors
    }
    static func main() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("propscan-raw-finish-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let raw = try RawRecorder(sessionFolder: root, nominalFPS: 30)
        var buffer: CVPixelBuffer?
        let attrs = [kCVPixelBufferCGImageCompatibilityKey: true, kCVPixelBufferCGBitmapContextCompatibilityKey: true] as CFDictionary
        require(CVPixelBufferCreate(kCFAllocatorDefault, 64, 64, kCVPixelFormatType_32BGRA, attrs, &buffer) == kCVReturnSuccess, "创建合成视频画面")
        let pb = buffer!
        CVPixelBufferLockBaseAddress(pb, [])
        memset(CVPixelBufferGetBaseAddress(pb), 128, CVPixelBufferGetBytesPerRow(pb) * 64)
        CVPixelBufferUnlockBaseAddress(pb, [])
        let depth = [Float](repeating: 0.25, count: 16).withUnsafeBytes { Data($0) }
        for i in 0..<30 {
            let t = 10.0 + Double(i) / 30.0
            let vi = raw.appendVideo(pb, timestamp: t, info: ["w": 64, "h": 64])
            raw.appendDepth(depth: depth, conf: nil, width: 4, height: 4, timestamp: t, videoIndex: vi)
        }
        let errors = wait(raw, count: 2)
        require(errors.count == 2 && errors.allSatisfy { $0 == nil }, "重复收尾调用均在成功关闭后回调")
        let rawRoot = root.appendingPathComponent("raw")
        let index = try String(contentsOf: rawRoot.appendingPathComponent("depth_index.jsonl"), encoding: .utf8)
        let lines = index.split(separator: "\n")
        require(lines.count == 30 && raw.stats.depthFrames == 30, "收尾包含全部已排队深度")
        let bytes = try Data(contentsOf: rawRoot.appendingPathComponent("depth.bin")).count
        var validOffsets = true
        for line in lines {
            let row = try JSONSerialization.jsonObject(with: Data(line.utf8)) as! [String: Any]
            validOffsets = validOffsets && (row["off"] as! Int) + (row["len"] as! Int) <= bytes
        }
        require(validOffsets, "所有深度索引均在最终文件范围内")
        let eventLines = try String(contentsOf: rawRoot.appendingPathComponent("events.jsonl"), encoding: .utf8).split(separator: "\n")
        let events = try eventLines.map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        let finished = events.filter { ($0["event"] as? String) == "raw_finish" }
        require(finished.count == 1, "仅记录一次原始收尾事件")
        require((finished[0]["depth_frames"] as? Int) == 30, "收尾事件使用排空后的深度统计")
        let asset = AVURLAsset(url: rawRoot.appendingPathComponent("video.mov"))
        let tracks = asset.tracks(withMediaType: .video)
        require(tracks.count == 1, "视频已封装并存在视频轨")
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: tracks[0], outputSettings: [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA])
        reader.add(output)
        require(reader.startReading(), "最终视频可启动解码")
        var decoded = 0
        while output.copyNextSampleBuffer() != nil { decoded += 1 }
        require(reader.status == .completed && decoded > 0 && decoded == raw.stats.videoFrames, "解码帧数等于实际写入帧数")
        let before = try Data(contentsOf: rawRoot.appendingPathComponent("events.jsonl"))
        raw.logEvent("late_network_status", ["connected": false])
        let late = wait(raw, count: 1)
        require(late.count == 1 && late[0] == nil, "完成后重复finish返回同一结果")
        let after = try Data(contentsOf: rawRoot.appendingPathComponent("events.jsonl"))
        require(before == after && raw.videoError == nil, "重复finish与晚到网络事件未写已关闭文件或改成功状态")
        let empty = try RawRecorder(sessionFolder: root.appendingPathComponent("empty"), nominalFPS: 30)
        let emptyResults = wait(empty, count: 2)
        require(emptyResults.count == 2 && emptyResults.allSatisfy { $0 != nil }, "无视频帧的收尾报告失败且重复回调一致")
        print("RAW FINISH PASS: decoded=\(decoded), depth=30, root=\(root.path)")
    }
}

import Foundation
// Test adapter only: macOS cannot instantiate the iOS motion service.
// The original RawRecorder video, depth, file I/O and finish code is unchanged.
final class TestMotionManager {
    enum ReferenceFrame { case xArbitraryZVertical }
    struct Vector { var x = 0.0, y = 0.0, z = 0.0 }
    struct Quaternion { var w = 1.0, x = 0.0, y = 0.0, z = 0.0 }
    struct Attitude { var quaternion = Quaternion() }
    struct Motion { var timestamp = 0.0; var userAcceleration = Vector(); var gravity = Vector(); var rotationRate = Vector(); var attitude = Attitude() }
    var isDeviceMotionAvailable = false
    var deviceMotionUpdateInterval = 0.0
    func startDeviceMotionUpdates(using: ReferenceFrame, to: OperationQueue, withHandler: @escaping (Motion?, Error?) -> Void) {}
    func stopDeviceMotionUpdates() {}
}
