import Foundation
import CoreMedia
import CoreVideo
import VideoToolbox

/// 实时传输用的视频压缩（2026-09-21 Andy 定：实时传到 Mac 的内容由未压缩画面改为压缩后的视频）。
/// 发送端用 LiveHEVCEncoder 把每一帧压成 HEVC，接收端用 LiveHEVCDecoder 做两件事：
/// 把收到的压缩数据原样写进 video.mov（不再压一遍），以及解码出画面给找桨、存 JPEG 和预览用。
/// 不用 B 帧，所以编码顺序就是显示顺序；每秒一个关键帧。
/// 丢帧的规矩：压缩之前丢一帧不影响后面的帧；压缩之后的帧不能丢，丢了要等到下一个关键帧才能恢复。

/// 画面缓冲上的颜色标注（YCbCr 矩阵、基色、传递函数）。存 JPEG 时 Core Image 按这些标注换算颜色，
/// 标注不同，同一份像素值存出来的 JPEG 就不同（用"假手机"检验时差到约 9 级亮度）。
/// 发送端在第一帧的信息里带上标注（colour），接收端标到自己的缓冲上；压缩与未压缩两种发法都这样做。
public enum PixelBufferColour {
    private static let keys: [(String, CFString)] = [("matrix", kCVImageBufferYCbCrMatrixKey), ("primaries", kCVImageBufferColorPrimariesKey),
                                                     ("transfer", kCVImageBufferTransferFunctionKey)]

    public static func read(_ pb: CVPixelBuffer) -> [String: String] {
        var out: [String: String] = [:]
        for (name, key) in keys {
            if let v = CVBufferCopyAttachment(pb, key, nil) as? String { out[name] = v }
        }
        return out
    }

    public static func apply(_ colour: [String: String], to pb: CVPixelBuffer) {
        for (name, key) in keys {
            if let v = colour[name] { CVBufferSetAttachment(pb, key, v as CFString, .shouldPropagate) }
        }
    }
}

/// 一帧压缩后的视频。
public struct EncodedVideoFrame {
    /// 若干个 NAL 单元，每个前面是 nalLength 个字节的大端长度（与 .mov 里的存法相同）。
    public var data: Data
    public var isKey: Bool
    /// 只在关键帧带：VPS、SPS、PPS。
    public var parameterSets: [Data]
    public var nalLength: Int
    public var pts: Double
    /// 编码器给出的样本本身（带格式描述与颜色标注），本地文件直接写它（EncodedVideoFileWriter，2026-10-03）。接收端解析出来的帧没有。
    public var sampleBuffer: CMSampleBuffer? = nil
}

public final class LiveHEVCEncoder {
    public let width: Int
    public let height: Int
    public let bitrate: Int
    private var session: VTCompressionSession?

    /// 码率的算法与 iPhone 本地原始记录相同：每像素每帧 0.2 bit，上限 160 Mbps。4K 30 fps 约 50 Mbps。
    public static func defaultBitrate(width: Int, height: Int, fps: Double) -> Int {
        Int(min(160_000_000.0, Double(width * height) * fps * 0.2))
    }

    public init?(width: Int, height: Int, fps: Double, bitrate: Int? = nil) {
        self.width = width; self.height = height
        self.bitrate = bitrate ?? Self.defaultBitrate(width: width, height: height, fps: fps)
        var spec: [CFString: Any] = [:]
        #if os(macOS)
        spec[kVTVideoEncoderSpecification_EnableHardwareAcceleratedVideoEncoder] = true
        #endif
        var s: VTCompressionSession?
        let st = VTCompressionSessionCreate(allocator: nil, width: Int32(width), height: Int32(height), codecType: kCMVideoCodecType_HEVC,
                                            encoderSpecification: spec as CFDictionary, imageBufferAttributes: nil,
                                            compressedDataAllocator: nil, outputCallback: nil, refcon: nil, compressionSessionOut: &s)
        guard st == noErr, let s else { return nil }
        let fpsInt = max(1, Int(fps.rounded()))
        let props: [CFString: Any] = [
            kVTCompressionPropertyKey_RealTime: true,
            kVTCompressionPropertyKey_AllowFrameReordering: false,
            kVTCompressionPropertyKey_AverageBitRate: self.bitrate,
            kVTCompressionPropertyKey_ExpectedFrameRate: fpsInt,
            kVTCompressionPropertyKey_MaxKeyFrameInterval: fpsInt,
            kVTCompressionPropertyKey_MaxKeyFrameIntervalDuration: 1.0,
            kVTCompressionPropertyKey_ProfileLevel: kVTProfileLevel_HEVC_Main_AutoLevel,
        ]
        for (k, v) in props { VTSessionSetProperty(s, key: k, value: v as CFTypeRef) }
        VTCompressionSessionPrepareToEncodeFrames(s)
        session = s
    }

    deinit { if let s = session { VTCompressionSessionInvalidate(s) } }

    /// 不阻塞：压好之后在编码器自己的线程上调用 done；编码器没有给出这一帧时 done(nil)。
    /// 像素缓冲由编码器留住到压完为止。返回 false 表示这一帧没有交进编码器（done 不会被调用）。
    @discardableResult
    public func encode(_ pixelBuffer: CVPixelBuffer, pts: Double, forceKey: Bool = false, done: @escaping (EncodedVideoFrame?) -> Void) -> Bool {
        guard let s = session else { return false }
        let props: CFDictionary? = forceKey ? [kVTEncodeFrameOptionKey_ForceKeyFrame: true] as CFDictionary : nil
        let st = VTCompressionSessionEncodeFrame(s, imageBuffer: pixelBuffer, presentationTimeStamp: CMTime(seconds: pts, preferredTimescale: 1_000_000),
                                                 duration: .invalid, frameProperties: props, infoFlagsOut: nil) { status, flags, sample in
            guard status == noErr, !flags.contains(.frameDropped), let sample else { done(nil); return }
            done(Self.extract(sample, pts: pts))
        }
        return st == noErr
    }

    /// 等编码器把已经交进去的帧都压完。
    public func finish() {
        if let s = session { VTCompressionSessionCompleteFrames(s, untilPresentationTimeStamp: .invalid) }
    }

    private static func extract(_ sample: CMSampleBuffer, pts: Double) -> EncodedVideoFrame? {
        guard let block = CMSampleBufferGetDataBuffer(sample), let fmt = CMSampleBufferGetFormatDescription(sample) else { return nil }
        let n = CMBlockBufferGetDataLength(block)
        var data = Data(count: n)
        let ok = data.withUnsafeMutableBytes { CMBlockBufferCopyDataBytes(block, atOffset: 0, dataLength: n, destination: $0.baseAddress!) == noErr }
        guard ok else { return nil }
        var isKey = true
        if let arr = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: false) as? [[CFString: Any]], let a = arr.first {
            isKey = !((a[kCMSampleAttachmentKey_NotSync] as? Bool) ?? false)
        }
        var sets: [Data] = []
        var nalLength: Int32 = 4
        var count = 0
        CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, parameterSetIndex: 0, parameterSetPointerOut: nil, parameterSetSizeOut: nil,
                                                           parameterSetCountOut: &count, nalUnitHeaderLengthOut: &nalLength)
        if isKey {
            for i in 0..<count {
                var p: UnsafePointer<UInt8>?
                var size = 0
                if CMVideoFormatDescriptionGetHEVCParameterSetAtIndex(fmt, parameterSetIndex: i, parameterSetPointerOut: &p, parameterSetSizeOut: &size,
                                                                      parameterSetCountOut: nil, nalUnitHeaderLengthOut: nil) == noErr, let p {
                    sets.append(Data(bytes: p, count: size))
                }
            }
            guard !sets.isEmpty else { return nil }
        }
        return EncodedVideoFrame(data: data, isKey: isKey, parameterSets: sets, nalLength: Int(nalLength), pts: pts, sampleBuffer: sample)
    }
}

public final class LiveHEVCDecoder {
    public private(set) var format: CMVideoFormatDescription?
    private var session: VTDecompressionSession?
    private var parameterSets: [Data] = []

    public init() {}

    deinit { if let s = session { VTDecompressionSessionInvalidate(s) } }

    /// 把收到的一帧包成 CMSampleBuffer，可以直接交给不重新压缩的 AVAssetWriterInput，也可以交给 decode。
    /// 关键帧带着参数集来；还没收到过关键帧时返回 nil。
    public func sampleBuffer(data: Data, isKey: Bool, parameterSets sets: [Data], nalLength: Int, pts: Double) -> CMSampleBuffer? {
        if isKey, !sets.isEmpty, sets != parameterSets || format == nil {
            guard let f = Self.makeFormat(sets, nalLength: nalLength) else { return nil }
            format = f
            parameterSets = sets
            if let s = session, !VTDecompressionSessionCanAcceptFormatDescription(s, formatDescription: f) {
                VTDecompressionSessionInvalidate(s)
                session = nil
            }
        }
        guard let fmt = format else { return nil }
        var block: CMBlockBuffer?
        guard CMBlockBufferCreateWithMemoryBlock(allocator: kCFAllocatorDefault, memoryBlock: nil, blockLength: data.count,
                                                 blockAllocator: kCFAllocatorDefault, customBlockSource: nil, offsetToData: 0,
                                                 dataLength: data.count, flags: 0, blockBufferOut: &block) == noErr, let block else { return nil }
        let copied = data.withUnsafeBytes { CMBlockBufferReplaceDataBytes(with: $0.baseAddress!, blockBuffer: block, offsetIntoDestination: 0, dataLength: data.count) }
        guard copied == noErr else { return nil }
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: CMTime(seconds: pts, preferredTimescale: 1_000_000),
                                        decodeTimeStamp: .invalid)
        var size = data.count
        var sample: CMSampleBuffer?
        guard CMSampleBufferCreateReady(allocator: kCFAllocatorDefault, dataBuffer: block, formatDescription: fmt, sampleCount: 1,
                                        sampleTimingEntryCount: 1, sampleTimingArray: &timing, sampleSizeEntryCount: 1,
                                        sampleSizeArray: &size, sampleBufferOut: &sample) == noErr, let sample else { return nil }
        if !isKey, let arr = CMSampleBufferGetSampleAttachmentsArray(sample, createIfNecessary: true), CFArrayGetCount(arr) > 0 {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(arr, 0), to: CFMutableDictionary.self)
            CFDictionarySetValue(dict, Unmanaged.passUnretained(kCMSampleAttachmentKey_NotSync).toOpaque(),
                                 Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
            CFDictionarySetValue(dict, Unmanaged.passUnretained(kCMSampleAttachmentKey_DependsOnOthers).toOpaque(),
                                 Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
        }
        return sample
    }

    /// 同步解码，返回双平面 YCbCr（全量程）的画面。
    public func decode(_ sample: CMSampleBuffer) -> CVPixelBuffer? {
        guard let fmt = CMSampleBufferGetFormatDescription(sample) else { return nil }
        if session == nil {
            let attrs: [CFString: Any] = [kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange]
            var s: VTDecompressionSession?
            guard VTDecompressionSessionCreate(allocator: nil, formatDescription: fmt, decoderSpecification: nil,
                                               imageBufferAttributes: attrs as CFDictionary, outputCallback: nil,
                                               decompressionSessionOut: &s) == noErr, let s else { return nil }
            session = s
        }
        var out: CVPixelBuffer?
        let st = VTDecompressionSessionDecodeFrame(session!, sampleBuffer: sample, flags: [], infoFlagsOut: nil) { status, _, image, _, _ in
            if status == noErr { out = image }
        }
        return st == noErr ? out : nil
    }

    private static func makeFormat(_ sets: [Data], nalLength: Int) -> CMVideoFormatDescription? {
        let pointers = sets.map { d -> UnsafeMutablePointer<UInt8> in
            let p = UnsafeMutablePointer<UInt8>.allocate(capacity: d.count)
            d.copyBytes(to: p, count: d.count)
            return p
        }
        defer { pointers.forEach { $0.deallocate() } }
        var fmt: CMVideoFormatDescription?
        let st = CMVideoFormatDescriptionCreateFromHEVCParameterSets(allocator: kCFAllocatorDefault, parameterSetCount: sets.count,
                                                                     parameterSetPointers: pointers.map { UnsafePointer($0) },
                                                                     parameterSetSizes: sets.map { $0.count }, nalUnitHeaderLength: Int32(nalLength),
                                                                     extensions: nil, formatDescriptionOut: &fmt)
        return st == noErr ? fmt : nil
    }
}
