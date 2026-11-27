import Foundation
import AVFoundation
import CoreMedia
import CoreMotion
import CoreVideo
import PropScanCore

/// 原始记录：把一次采集里传感器给出的全部内容保存下来，供之后在 Mac 上离线重放与调试。
///
/// 与 frames/ 的区别：frames/ 是按 10 或 15 fps 抽稀后的 JPEG 与深度，给实时流和流水线直接用；
/// raw/ 是不抽稀的全部视频帧（HEVC）、全部深度、IMU 与操作事件。Mac 端用 pipeline/tools/extract_raw.py
/// 按任意间隔把 raw/ 重新抽成 frames/ 格式的会话，流水线不用改。
///
/// 会话文件夹里的 raw/：
///   video.mov           HEVC，帧的显示时间 = 传感器时间戳减去第一帧的时间戳；不用 B 帧，1 秒一个关键帧。
///                       后置路 2026-10-03 起只编一遍：与实时推流共用一个 VideoToolbox 编码会话，压好的样本原样写入
///                       （EncodedVideoFileWriter），与 Mac 收到的是同一份码流
///   video_frames.jsonl  每个视频帧一行：帧号、时间戳、内参、位姿、追踪状态、曝光、镜头位置、对应的深度序号等；
///                       编码器来不及而没写进视频的帧也记一行，dropped = true（这些帧不占视频里的帧号）
///   depth.bin           每份深度（float32 小端，米）与置信度（uint8）逐份 zlib 压缩后首尾相接
///   depth_index.jsonl   每份深度一行：时间戳、尺寸、在 depth.bin 里的偏移与长度、对应的视频帧号
///   imu.csv             CoreMotion deviceMotion，100 Hz
///   events.jsonl        操作事件与状态变化（换圈、锁定曝光、追踪状态、流状态）
///   raw_meta.json       编码参数与各文件的说明
/// 时间戳：ARKit 的 ARFrame.timestamp 与 CoreMotion 的时间戳都是开机以来的秒数，可直接对齐；
/// AVFoundation 的样本时间戳用采集会话的时钟，是否与前两者同一原点尚未在真机上核对。
final class RawRecorder {
    struct Stats {
        var videoFrames = 0
        var droppedVideoFrames = 0
        var depthFrames = 0
        var bytesDepth: Int64 = 0
    }

    let folder: URL
    private let ioQueue = DispatchQueue(label: "propscan.raw.io", qos: .utility)
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var adaptor: AVAssetWriterInputPixelBufferAdaptor?
    private var firstVideoTimestamp: Double?
    private var lastVideoPTS = -1.0
    private var videoIndex = 0
    private var depthIndex = 0
    private var depthOffset: Int64 = 0
    private var framesHandle: FileHandle?
    private var depthHandle: FileHandle?
    private var depthIndexHandle: FileHandle?
    private var imuHandle: FileHandle?
    private var eventsHandle: FileHandle?
    private let motion = CMMotionManager()
    private let motionQueue = OperationQueue()
    private let lock = NSLock()
    private var _stats = Stats()
    private var videoFailed: String?
    /// 来源在 start() 里选定视频格式后写入；第一帧到来时用它设定码率。
    var nominalFPS: Double
    private var motionClosed = false
    private var finished = false
    private var finishResult: String?
    private var didFinish = false
    private var finishCallbacks: [(String?) -> Void] = []
    /// 后置路只编一遍（2026-10-03）：与推流共用的编码会话，以及把它压好的样本原样写进 video.mov 的写入器。
    /// sharedEncoder 由来源在第一帧时设好；encodedWriter 在 sharedEncoder 设好时建立，append 只在编码器的输出队列上调用。
    private(set) var sharedEncoder: SharedVideoEncoder?
    private var encodedWriter: EncodedVideoFileWriter?
    /// 按帧的先后提交 video_frames.jsonl 与深度：每一帧的视频（编码回调里才知道帧号）与回调结束（cb_ms）两部分都到齐后，
    /// 按开始的顺序写盘。nextTicket 只在来源的回调线程上用；ready 与 nextCommit 只在 ioQueue 上用。
    private var nextTicket = 0
    private var ready: [Int: FrameTicket] = [:]
    private var nextCommit = 0

    var stats: Stats { lock.lock(); defer { lock.unlock() }; return _stats }
    var videoError: String? { lock.lock(); defer { lock.unlock() }; return videoFailed }

    init(sessionFolder: URL, nominalFPS: Double) throws {
        folder = sessionFolder.appendingPathComponent("raw", isDirectory: true)
        self.nominalFPS = nominalFPS
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        framesHandle = try Self.create(folder.appendingPathComponent("video_frames.jsonl"))
        depthHandle = try Self.create(folder.appendingPathComponent("depth.bin"))
        depthIndexHandle = try Self.create(folder.appendingPathComponent("depth_index.jsonl"))
        imuHandle = try Self.create(folder.appendingPathComponent("imu.csv"))
        eventsHandle = try Self.create(folder.appendingPathComponent("events.jsonl"))
        motionQueue.maxConcurrentOperationCount = 1
    }

    private static func create(_ url: URL) throws -> FileHandle {
        FileManager.default.createFile(atPath: url.path, contents: nil)
        return try FileHandle(forWritingTo: url)
    }

    // MARK: 视频

    /// 在来源自己的回调队列上调用（单线程）。像素缓冲直接交给编码器，不转队列，避免多占 ARKit 的帧缓冲。
    /// info 里放这一帧的全部附带信息；这里补上帧号、时间与是否丢帧后写入 video_frames.jsonl。
    /// 返回写进视频的帧号；没写进去返回 nil。前置两路用这个；后置路见 useSharedEncoder 与 beginFrame（只编一遍，JSON 不在回调线程上做）。
    @discardableResult
    func appendVideo(_ pixelBuffer: CVPixelBuffer, timestamp: Double, info: [String: Any]) -> Int? {
        let (written, pts) = appendVideoFrame(pixelBuffer, timestamp: timestamp)
        var line = info
        line["t"] = timestamp
        line["pts"] = pts
        line["i"] = written.map { $0 as Any } ?? NSNull()
        line["dropped"] = written == nil
        writeJSONLine(line, to: \.framesHandle)
        return written
    }

    /// 只把像素缓冲交给编码器并计数，不写 video_frames.jsonl。后置路只在共用编码会话建不起来时退回用它。在来源的回调队列上调用。
    /// 返回写进视频的帧号（没写进去为 nil）与这一帧的显示时间。
    func appendVideoFrame(_ pixelBuffer: CVPixelBuffer, timestamp: Double) -> (written: Int?, pts: Double) {
        if writer == nil && videoError == nil {
            do { try startWriter(width: CVPixelBufferGetWidth(pixelBuffer), height: CVPixelBufferGetHeight(pixelBuffer)) }
            catch { setVideoError("无法开始写视频：\(error.localizedDescription)") }
            firstVideoTimestamp = timestamp
        }
        let pts = timestamp - (firstVideoTimestamp ?? timestamp)
        var written: Int?
        // 时间戳不递增的帧不能交给写入器：它会整个失败，之后所有帧都写不进去（2026-09-21 23:17 的采集就是这样丢了视频）。
        if pts > lastVideoPTS, let input, let adaptor, let writer, writer.status == .writing, input.isReadyForMoreMediaData {
            let time = CMTime(seconds: pts, preferredTimescale: 1_000_000)
            if adaptor.append(pixelBuffer, withPresentationTime: time) {
                written = videoIndex
                videoIndex += 1
                lastVideoPTS = pts
            } else {
                setVideoError("写视频帧失败：\(writer.error?.localizedDescription ?? "未知错误")")
            }
        }
        lock.lock()
        if written != nil { _stats.videoFrames += 1 } else { _stats.droppedVideoFrames += 1 }
        lock.unlock()
        return (written, pts)
    }

    // MARK: 只编一遍的视频（后置路，2026-10-03）

    /// 来源在第一帧建好共用的编码会话后调用（来源的回调线程）。之后视频由 appendEncoded 原样写入，不再用 appendVideoFrame。
    func useSharedEncoder(_ enc: SharedVideoEncoder) {
        sharedEncoder = enc
        let w = EncodedVideoFileWriter(url: folder.appendingPathComponent("video.mov"))
        w.onNeedKey = { [weak enc] in enc?.requestKeyFrame() }
        w.onStart = { [weak self] fmt in self?.writeRawMeta(format: fmt, bitrate: enc.bitrate, encoder: "VTCompressionSession（与实时推流共用，只编一遍），样本原样写入") }
        encodedWriter = w
    }

    /// 一帧压好的视频（SharedVideoEncoder 的输出队列上，按提交顺序）。返回写进 video.mov 的帧号；没写进为 nil。
    func appendEncoded(_ frame: EncodedVideoFrame?) -> Int? {
        guard let frame, let w = encodedWriter else { return nil }
        let i = w.append(frame)
        if let e = w.error { setVideoError(e) }
        return i
    }

    /// 后置路每一帧开始时调用（来源的回调线程）。common 是与推流共用的 JSON，packet 是这一帧的深度（可以为 nil）。
    /// 之后要各调用一次 ticket.videoDone 与 ticket.callbackDone，两部分都到齐才按顺序写盘。
    func beginFrame(common: SharedJSONObject, depth: DepthPacket?, timestamp: Double) -> FrameTicket {
        let t = FrameTicket(seq: nextTicket, recorder: self, common: common, depth: depth, timestamp: timestamp)
        nextTicket += 1
        return t
    }

    fileprivate func ticketReady(_ t: FrameTicket) {
        if sharedEncoder != nil {         // 退回 appendVideoFrame 时那里已经计过
            lock.lock()
            if t.videoIndex != nil { _stats.videoFrames += 1 } else { _stats.droppedVideoFrames += 1 }
            lock.unlock()
        }
        ioQueue.async { [self] in
            ready[t.seq] = t
            while let n = ready.removeValue(forKey: nextCommit) {
                nextCommit += 1
                if let d = n.depth { writeDepthNow(d, timestamp: n.timestamp, videoIndex: n.videoIndex) }
                if let data = n.common.data(adding: n.extra) { write(data + Data([0x0A]), to: framesHandle) }
            }
        }
    }

    private func writeRawMeta(format: CMFormatDescription, bitrate: Int, encoder: String) {
        let dims = CMVideoFormatDescriptionGetDimensions(format)
        let meta: [String: Any] = [
            "video": ["file": "video.mov", "codec": "hevc", "width": Int(dims.width), "height": Int(dims.height),
                      "nominal_fps": nominalFPS, "bitrate_bps": bitrate, "frame_reordering": false, "max_keyframe_interval_s": 1.0,
                      "encoder": encoder,
                      "pts": "sensor timestamp minus first submitted frame timestamp, seconds"],
            "depth": ["file": "depth.bin", "index": "depth_index.jsonl", "codec": "zlib (raw DEFLATE, RFC 1951)",
                      "depth_format": "float32_le_meters", "conf_format": "uint8"],
            "imu": ["file": "imu.csv", "rate_hz": 100, "source": "CMDeviceMotion, xArbitraryZVertical"],
            "timebase": "seconds since boot for ARKit and CoreMotion; AVFoundation clock origin unverified",
        ]
        if let data = try? JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys]) {
            try? data.write(to: folder.appendingPathComponent("raw_meta.json"), options: .atomic)
        }
    }

    private func startWriter(width: Int, height: Int) throws {
        let url = folder.appendingPathComponent("video.mov")
        try? FileManager.default.removeItem(at: url)
        let w = try AVAssetWriter(outputURL: url, fileType: .mov)
        // 码率按每像素每帧 0.2 bit，上限 160 Mbps：4K 60 fps 约 100 Mbps。外形边缘要清楚，宁可文件大。
        let bitrate = min(160_000_000.0, Double(width * height) * nominalFPS * 0.2)
        let compression: [String: Any] = [
            AVVideoAverageBitRateKey: Int(bitrate),
            AVVideoExpectedSourceFrameRateKey: Int(nominalFPS.rounded()),
            AVVideoMaxKeyFrameIntervalKey: max(1, Int(nominalFPS.rounded())),
            AVVideoAllowFrameReorderingKey: false,
        ]
        let settings: [String: Any] = [
            AVVideoCodecKey: AVVideoCodecType.hevc,
            AVVideoWidthKey: width,
            AVVideoHeightKey: height,
            AVVideoCompressionPropertiesKey: compression,
        ]
        let inp = AVAssetWriterInput(mediaType: .video, outputSettings: settings)
        inp.expectsMediaDataInRealTime = true
        let ad = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: inp, sourcePixelBufferAttributes: nil)
        guard w.canAdd(inp) else { throw NSError(domain: "RawRecorder", code: 1, userInfo: [NSLocalizedDescriptionKey: "编码器不接受这个视频格式"]) }
        w.add(inp)
        guard w.startWriting() else { throw w.error ?? NSError(domain: "RawRecorder", code: 2) }
        w.startSession(atSourceTime: .zero)
        writer = w
        input = inp
        adaptor = ad
        let meta: [String: Any] = [
            "video": ["file": "video.mov", "codec": "hevc", "width": width, "height": height,
                      "nominal_fps": nominalFPS, "bitrate_bps": Int(bitrate), "frame_reordering": false,
                      "pts": "sensor timestamp minus first frame timestamp, seconds"],
            "depth": ["file": "depth.bin", "index": "depth_index.jsonl", "codec": "zlib (raw DEFLATE, RFC 1951)",
                      "depth_format": "float32_le_meters", "conf_format": "uint8"],
            "imu": ["file": "imu.csv", "rate_hz": 100, "source": "CMDeviceMotion, xArbitraryZVertical"],
            "timebase": "seconds since boot for ARKit and CoreMotion; AVFoundation clock origin unverified",
        ]
        let data = try JSONSerialization.data(withJSONObject: meta, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: folder.appendingPathComponent("raw_meta.json"), options: .atomic)
    }

    private func setVideoError(_ s: String) {
        lock.lock(); if videoFailed == nil { videoFailed = s }; lock.unlock()
    }

    // MARK: 深度

    /// depth：float32 小端、米；conf：uint8 或 nil。videoIndex：同一时刻的视频帧号（没写进视频则为 nil）。前置两路用这个。
    func appendDepth(depth: Data, conf: Data?, width: Int, height: Int, timestamp: Double, videoIndex: Int?) {
        appendDepth(DepthPacket(depth: depth, conf: conf, width: width, height: height), timestamp: timestamp, videoIndex: videoIndex)
    }

    /// 同上，深度与压缩结果与推流共用（DepthPacket.packed 只压一次，见 FramePayload.swift）。压缩在 ioQueue 或推流的线程上做，
    /// 谁先要谁做；后置路另外在回调之外的队列上提前做。depth.bin 与 depth_index.jsonl 的格式与之前相同。
    func appendDepth(_ packet: DepthPacket, timestamp: Double, videoIndex: Int?) {
        ioQueue.async { [self] in writeDepthNow(packet, timestamp: timestamp, videoIndex: videoIndex) }
    }

    /// 在 ioQueue 上调用。
    private func writeDepthNow(_ packet: DepthPacket, timestamp: Double, videoIndex: Int?) {
            guard let h = depthHandle else { return }
            let p = packet.packed
            var line: [String: Any] = ["i": depthIndex, "t": timestamp, "w": packet.width, "h": packet.height,
                                       "video_i": videoIndex.map { $0 as Any } ?? NSNull(),
                                       "off": depthOffset, "len": p.depth.count, "raw_len": p.depthRawLength, "codec": p.depthCodec]
            write(p.depth, to: h)
            depthOffset += Int64(p.depth.count)
            if let c = p.conf, let cc = p.confCodec {
                line["conf_off"] = depthOffset
                line["conf_len"] = c.count
                line["conf_raw_len"] = p.confRawLength
                line["conf_codec"] = cc
                write(c, to: h)
                depthOffset += Int64(c.count)
            }
            depthIndex += 1
            lock.lock(); _stats.depthFrames += 1; _stats.bytesDepth = depthOffset; lock.unlock()
            if let data = try? JSONSerialization.data(withJSONObject: line, options: [.sortedKeys]) {
                write(data, to: depthIndexHandle)
                write(Data([0x0A]), to: depthIndexHandle)
            }
    }

    // MARK: IMU 与事件

    func startIMU() {
        guard motion.isDeviceMotionAvailable else {
            logEvent("imu_unavailable")
            return
        }
        ioQueue.async { [self] in
            write("t,ax,ay,az,gx,gy,gz,rx,ry,rz,qw,qx,qy,qz\n".data(using: .utf8)!, to: imuHandle)
        }
        motion.deviceMotionUpdateInterval = 1.0 / 100.0
        motion.startDeviceMotionUpdates(using: .xArbitraryZVertical, to: motionQueue) { [weak self] m, _ in
            guard let self, let m else { return }
            let a = m.userAcceleration, g = m.gravity, r = m.rotationRate, q = m.attitude.quaternion
            let s = String(format: "%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.7f,%.7f,%.7f,%.7f\n",
                           m.timestamp, a.x, a.y, a.z, g.x, g.y, g.z, r.x, r.y, r.z, q.w, q.x, q.y, q.z)
            self.lock.lock()
            if !self.motionClosed {
                self.ioQueue.async { self.write(s.data(using: .utf8)!, to: self.imuHandle) }
            }
            self.lock.unlock()
        }
    }

    func logEvent(_ name: String, _ detail: [String: Any] = [:]) {
        // Serialize admission with finish: later camera/network status must not write closed handles.
        lock.lock(); defer { lock.unlock() }
        guard !finished else { return }
        var line = detail
        line["event"] = name
        line["t"] = ProcessInfo.processInfo.systemUptime
        line["wall_utc"] = ISO8601DateFormatter().string(from: Date())
        writeJSONLine(line, to: \.eventsHandle)
    }

    private func writeJSONLine(_ obj: [String: Any], to key: KeyPath<RawRecorder, FileHandle?>) {
        guard JSONSerialization.isValidJSONObject(obj),
              let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]) else { return }
        ioQueue.async { [self] in
            write(data, to: self[keyPath: key])
            write(Data([0x0A]), to: self[keyPath: key])
        }
    }

    // MARK: 结束

    /// Caller must first drain FrameSource; appendVideo uses that source's serial queue.
    /// All IMU callbacks, queued file writes and AVAssetWriter finalization precede completion.
    func finish(_ done: @escaping (String?) -> Void) {
        lock.lock()
        if didFinish { let result = finishResult; lock.unlock(); done(result); return }
        finishCallbacks.append(done)
        if finished { lock.unlock(); return }
        finished = true
        lock.unlock()
        // 只编一遍时：先等编码器把交进去的帧都压完、写完（之后每一帧的 video_frames.jsonl 与深度都已排进 ioQueue），再收尾
        if let enc = sharedEncoder {
            DispatchQueue.global(qos: .userInitiated).async { [self] in
                enc.finish()
                finishAfterVideo()
            }
        } else {
            finishAfterVideo()
        }
    }

    private func finishAfterVideo() {
        motion.stopDeviceMotionUpdates()
        motionQueue.addBarrierBlock { [self] in
            // Earlier callbacks have submitted their writes; reject any late motion delivery.
            lock.lock(); motionClosed = true; lock.unlock()
            ioQueue.async { [self] in
                let endStats = stats
                var event: [String: Any] = ["event": "raw_finish", "t": ProcessInfo.processInfo.systemUptime,
                    "wall_utc": ISO8601DateFormatter().string(from: Date()),
                    "video_frames": endStats.videoFrames, "dropped_video_frames": endStats.droppedVideoFrames,
                    "depth_frames": endStats.depthFrames]
                if let enc = sharedEncoder {
                    // 只编一遍时：应推流或本地文件请求提前出的关键帧数、在途已满在交给编码器之前丢掉的帧数
                    event["forced_key_frames"] = enc.forcedKeys
                    event["dropped_before_encode"] = enc.droppedBeforeEncode
                }
                if let data = try? JSONSerialization.data(withJSONObject: event, options: [.sortedKeys]) {
                    write(data + Data([0x0A]), to: eventsHandle)
                }
                let closeFiles = { [self] in
                    ioQueue.async { [self] in
                        if encodedWriter != nil {
                            // 只编一遍的写入器：收尾结果已在上面记下
                        } else if let writer, writer.status != .completed {
                            setVideoError("原始视频收尾失败：\(writer.error?.localizedDescription ?? "视频未完成")")
                        } else if writer == nil {
                            setVideoError("没有收到可保存的原始视频帧")
                        }
                        for h in [framesHandle, depthHandle, depthIndexHandle, imuHandle, eventsHandle] {
                            do { try h?.synchronize(); try h?.close() }
                            catch { setVideoError("原始文件关闭失败：\(error.localizedDescription)"); try? h?.close() }
                        }
                        framesHandle = nil; depthHandle = nil; depthIndexHandle = nil; imuHandle = nil; eventsHandle = nil
                        lock.lock()
                        finishResult = videoFailed
                        didFinish = true
                        let callbacks = finishCallbacks; finishCallbacks.removeAll()
                        let result = finishResult
                        lock.unlock()
                        callbacks.forEach { $0(result) }
                    }
                }
                if let ew = encodedWriter {
                    ew.finish { [self] err in
                        if let err { setVideoError("原始视频：\(err)") }
                        closeFiles()
                    }
                } else if let writer, writer.status == .writing {
                    input?.markAsFinished()
                    writer.finishWriting { closeFiles() }
                } else { closeFiles() }
            }
        }
    }

    private func write(_ data: Data, to handle: FileHandle?) {
        guard let handle else { setVideoError("原始记录文件未打开"); return }
        do { try handle.write(contentsOf: data) }
        catch { setVideoError("原始记录写盘失败：\(error.localizedDescription)") }
    }

    /// 把任意字典里能写进 JSON 的值挑出来（数字、字符串、布尔、由它们组成的数组）。EXIF 里有些值不是 JSON 类型。
    static func jsonSafe(_ dict: [String: Any]) -> [String: Any] {
        var out: [String: Any] = [:]
        for (k, v) in dict {
            if let n = v as? NSNumber { out[k] = n }
            else if let s = v as? String { out[k] = s }
            else if let a = v as? [NSNumber] { out[k] = a }
            else if let a = v as? [String] { out[k] = a }
        }
        return out
    }
}

/// 后置路一帧的两部分（视频编码结果、回调结束时的字段）都到齐后，交给 RawRecorder 按顺序写 video_frames.jsonl 与深度。
final class FrameTicket {
    let seq: Int
    let common: SharedJSONObject
    let depth: DepthPacket?
    let timestamp: Double
    private weak var recorder: RawRecorder?
    private let lock = NSLock()
    private var parts = 2
    private(set) var extra: [String: Any] = [:]
    private(set) var videoIndex: Int?

    fileprivate init(seq: Int, recorder: RawRecorder, common: SharedJSONObject, depth: DepthPacket?, timestamp: Double) {
        self.seq = seq; self.recorder = recorder; self.common = common; self.depth = depth; self.timestamp = timestamp
    }

    /// 视频这一帧的结果：index 为写进 video.mov 的帧号（没写进为 nil），pts 为这一帧的显示时间。任何线程。
    func videoDone(index: Int?, pts: Double) {
        complete(["i": index.map { $0 as Any } ?? NSNull(), "pts": pts, "dropped": index == nil], index: index, setIndex: true)
    }

    /// 回调结束时的字段（frames_index、cb_ms）。来源的回调线程。
    func callbackDone(_ fields: [String: Any]) { complete(fields, index: nil, setIndex: false) }

    private func complete(_ fields: [String: Any], index: Int?, setIndex: Bool) {
        lock.lock()
        for (k, v) in fields { extra[k] = v }
        if setIndex { videoIndex = index }
        parts -= 1
        let done = parts == 0
        lock.unlock()
        if done { recorder?.ticketReady(self) }
    }
}
