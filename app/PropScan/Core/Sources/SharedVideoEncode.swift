import Foundation
import AVFoundation
import CoreMedia
import CoreVideo

// 后置路的 4K HEVC 只编码一遍（2026-10-03 Andy 定）。原来本地原始记录用 AVAssetWriter 自己压一遍，实时推流用 LiveHEVCEncoder
// 再压一遍。现在只用一个 VideoToolbox 编码会话（SharedVideoEncoder），压好的样本同时交给推流（原样发给 Mac）和本地文件
// （EncodedVideoFileWriter：AVAssetWriterInput 的 outputSettings 为 nil，直接写入已编码的样本）。
// 编码参数与原来两路相同：HEVC，码率每像素每帧 0.2 bit（4K 30 fps 约 50 Mbps），1 秒一个关键帧，不用 B 帧（见 LiveHEVCEncoder）。
//
// 丢帧的规矩：交给编码器之前丢一帧（在途太多）不影响后面的帧；压好之后哪一方没收下（推流在途已满、本地写入器没准备好），
// 那一方之后的帧要等到下一个关键帧才能接着收（KeyGate），同时请编码器尽快出一个关键帧，免得等满 1 秒。另一方不受影响。

/// 压缩后的帧中途少了一帧之后，等关键帧的门。推流与本地文件各有一个。
public struct KeyGate {
    public private(set) var gapped: Bool
    private var keyRequested = false
    /// 开始时要从关键帧收起。
    public init(startGapped: Bool = true) { gapped = startGapped }

    /// wanted：这一帧这一方本来要收（推流：发送时能收下；本地：写入器准备好了）。
    /// 返回是否收下这一帧，以及是否该请编码器出关键帧（每段缺口只请一次）。
    public mutating func admit(isKey: Bool, wanted: Bool) -> (pass: Bool, requestKey: Bool) {
        guard wanted else { gapped = true; keyRequested = false; return (false, false) }
        if gapped {
            if isKey { gapped = false; keyRequested = false; return (true, false) }
            let req = !keyRequested
            keyRequested = true
            return (false, req)
        }
        return (true, false)
    }

    /// 收下之后又没送出去（写入或发送失败）：之后要等关键帧。
    public mutating func markGap() { gapped = true; keyRequested = false }
}

/// 一个编码会话，压好的帧按提交顺序在自己的串行队列上交给调用方（再由调用方分给本地文件与推流）。
public final class SharedVideoEncoder {
    public let encoder: LiveHEVCEncoder
    public let maxInFlight: Int
    public var bitrate: Int { encoder.bitrate }
    private let outQueue = DispatchQueue(label: "propscan.video.out", qos: .userInitiated)
    private let lock = NSLock()
    private var inFlight = 0
    private var forceKey = false
    private var _forcedKeys = 0
    private var _droppedBeforeEncode = 0

    /// 统计：应推流或本地文件的请求而提前出的关键帧数、因在途已满在交给编码器之前丢掉的帧数。
    public var forcedKeys: Int { lock.lock(); defer { lock.unlock() }; return _forcedKeys }
    public var droppedBeforeEncode: Int { lock.lock(); defer { lock.unlock() }; return _droppedBeforeEncode }

    /// maxInFlight：同时在编码器里的帧数上限。留住的像素缓冲太多，ARKit 会停止送帧（原来推流的上限是 3）。
    public init?(width: Int, height: Int, fps: Double, maxInFlight: Int = 4) {
        guard let e = LiveHEVCEncoder(width: width, height: height, fps: fps) else { return nil }
        encoder = e
        self.maxInFlight = maxInFlight
    }

    /// 请编码器尽快出一个关键帧（下一次 submit 时生效）。任何线程。
    public func requestKeyFrame() { lock.lock(); forceKey = true; lock.unlock() }

    /// 在来源的回调线程上调用，不阻塞。在途已满或编码器不收时返回 false，done 不会被调用。
    /// done 在 outQueue 上按提交顺序调用；frame 为 nil 表示编码器自己丢了这一帧（这一帧不在码流里，不影响后面的帧）。
    @discardableResult
    public func submit(_ pixelBuffer: CVPixelBuffer, pts: Double, done: @escaping (EncodedVideoFrame?) -> Void) -> Bool {
        lock.lock()
        if inFlight >= maxInFlight { _droppedBeforeEncode += 1; lock.unlock(); return false }
        inFlight += 1
        let key = forceKey
        if key { forceKey = false; _forcedKeys += 1 }
        lock.unlock()
        let ok = encoder.encode(pixelBuffer, pts: pts, forceKey: key) { [self] frame in
            lock.lock(); inFlight -= 1; lock.unlock()
            outQueue.async { done(frame) }
        }
        if !ok {
            lock.lock(); inFlight -= 1; if key { forceKey = true; _forcedKeys -= 1 }; lock.unlock()
        }
        return ok
    }

    /// 等已经交进去的帧都压完、done 都调用完。来源停止送帧之后调用；可以调用多次。不要在 outQueue 上调用。
    public func finish() {
        encoder.finish()
        outQueue.sync {}
    }
}

/// 把已经压好的 HEVC 样本原样写进 .mov（不再压一遍）。格式描述（含参数集与颜色标注）取第一个关键帧样本自带的那一份。
/// append 要串行调用（SharedVideoEncoder 的 done 里）。
public final class EncodedVideoFileWriter {
    public let url: URL
    public private(set) var written = 0
    public private(set) var error: String?
    /// 第一个关键帧到来、写入器建立时调用（参数：格式描述），给调用方写 raw_meta.json 用。
    public var onStart: ((CMFormatDescription) -> Void)?
    /// 中途少写了一帧、要等关键帧时调用一次，调用方据此请编码器出关键帧。
    public var onNeedKey: (() -> Void)?
    private var writer: AVAssetWriter?
    private var input: AVAssetWriterInput?
    private var gate = KeyGate()
    private var lastPTS = -Double.infinity

    public init(url: URL) { self.url = url }

    /// 返回写进文件的帧号；没写进为 nil（还没等到第一个关键帧、写入器没准备好、或缺帧后在等关键帧）。
    public func append(_ frame: EncodedVideoFrame) -> Int? {
        guard error == nil, let sample = frame.sampleBuffer else { return nil }
        if writer == nil {
            guard frame.isKey, let fmt = CMSampleBufferGetFormatDescription(sample) else { return nil }
            do { try start(fmt) } catch { self.error = "无法开始写视频：\(error.localizedDescription)"; return nil }
            onStart?(fmt)
        }
        guard let writer, let input else { return nil }
        let pts = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample))
        let ready = writer.status == .writing && input.isReadyForMoreMediaData && pts > lastPTS
        let (pass, req) = gate.admit(isKey: frame.isKey, wanted: ready)
        if req { onNeedKey?() }
        guard pass else { return nil }
        guard input.append(sample) else {
            gate.markGap()
            if writer.status == .failed { error = "写视频帧失败：\(writer.error?.localizedDescription ?? "未知错误")" }
            return nil
        }
        lastPTS = pts
        written += 1
        return written - 1
    }

    private func start(_ fmt: CMFormatDescription) throws {
        try? FileManager.default.removeItem(at: url)
        let w = try AVAssetWriter(outputURL: url, fileType: .mov)
        let inp = AVAssetWriterInput(mediaType: .video, outputSettings: nil, sourceFormatHint: fmt)
        inp.expectsMediaDataInRealTime = true
        guard w.canAdd(inp) else { throw NSError(domain: "EncodedVideoFileWriter", code: 1, userInfo: [NSLocalizedDescriptionKey: "写入器不接受这个视频格式"]) }
        w.add(inp)
        guard w.startWriting() else { throw w.error ?? NSError(domain: "EncodedVideoFileWriter", code: 2) }
        w.startSession(atSourceTime: .zero)
        writer = w
        input = inp
    }

    /// 收尾（在 append 都结束之后调用）。completion 的参数是错误说明，成功为 nil。
    public func finish(_ completion: @escaping (String?) -> Void) {
        guard let writer else { completion(error ?? "没有收到可保存的视频帧"); return }
        guard writer.status == .writing else {
            completion(error ?? "视频写入状态异常：\(writer.error?.localizedDescription ?? "\(writer.status.rawValue)")"); return
        }
        input?.markAsFinished()
        writer.finishWriting { [self] in
            completion(writer.status == .completed ? error : "视频收尾失败：\(writer.error?.localizedDescription ?? "未完成")")
        }
    }
}
