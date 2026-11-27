import Foundation
import PropScanCore
import AVFoundation
import CoreMedia
import simd

/// I3 前置路备用：AVCaptureSession + builtInTrueDepthCamera + AVCaptureDepthDataOutput，
/// 用 AVCaptureDataOutputSynchronizer 把彩色帧与深度对齐。没有 ARKit 位姿，pose_arkit 写 null。
final class FrontAVSource: NSObject, FrameSource, AVCaptureDataOutputSynchronizerDelegate {
    var onFrame: ((CapturedFrame) -> Void)?
    var onStatus: ((String) -> Void)?
    var rawRecorder: RawRecorder?
    private(set) var nominalFPS: Double = 30

    private let session = AVCaptureSession()
    private let queue = DispatchQueue(label: "propscan.front.av", qos: .userInitiated)
    private let videoOutput = AVCaptureVideoDataOutput()
    private let depthOutput = AVCaptureDepthDataOutput()
    private var synchronizer: AVCaptureDataOutputSynchronizer?
    private let conversion = PixelConversion()
    private var throttle: FrameThrottle
    private let jpegQuality: Double
    private var index = 0
    private var firstTimestamp: Double?
    private var running = false
    private var device: AVCaptureDevice?

    init(settings: AppSettings.Snapshot) {
        throttle = FrameThrottle(targetFPS: settings.targetFPS)
        jpegQuality = settings.jpegQuality
        super.init()
    }

    static func availability() -> SourceAvailability {
        guard let dev = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) else {
            return .unavailable("此设备没有前置 TrueDepth 相机（模拟器上没有相机）。")
        }
        guard dev.formats.contains(where: { !$0.supportedDepthDataFormats.isEmpty }) else {
            return .unavailable("前置相机没有任何支持深度输出的格式。")
        }
        return .available
    }

    func start() throws {
        if let msg = Self.availability().message { throw CaptureError.unsupported(msg) }
        guard let dev = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) else {
            throw CaptureError.unsupported("找不到前置 TrueDepth 相机")
        }
        device = dev
        session.beginConfiguration()
        session.sessionPreset = .inputPriority
        let input = try AVCaptureDeviceInput(device: dev)
        guard session.canAddInput(input) else { throw CaptureError.configuration("无法添加相机输入") }
        session.addInput(input)

        videoOutput.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA]
        videoOutput.alwaysDiscardsLateVideoFrames = true
        guard session.canAddOutput(videoOutput) else { throw CaptureError.configuration("无法添加彩色输出") }
        session.addOutput(videoOutput)

        depthOutput.isFilteringEnabled = false      // 原始深度，空洞留空，不插值
        depthOutput.alwaysDiscardsLateDepthData = true
        guard session.canAddOutput(depthOutput) else { throw CaptureError.configuration("无法添加深度输出") }
        session.addOutput(depthOutput)

        // 选格式：4:3、支持 DepthFloat32 深度、彩色宽度不超过 1920，取深度分辨率最高者。
        try dev.lockForConfiguration()
        var best: (AVCaptureDevice.Format, AVCaptureDevice.Format)?
        var bestDepthW: Int32 = 0
        for f in dev.formats {
            let dims = CMVideoFormatDescriptionGetDimensions(f.formatDescription)
            guard dims.width <= 1920, abs(Double(dims.width) / Double(dims.height) - 4.0 / 3.0) < 0.01 else { continue }
            for d in f.supportedDepthDataFormats {
                guard CMFormatDescriptionGetMediaSubType(d.formatDescription) == kCVPixelFormatType_DepthFloat32 else { continue }
                let dd = CMVideoFormatDescriptionGetDimensions(d.formatDescription)
                let bestRGBW = best.map { CMVideoFormatDescriptionGetDimensions($0.0.formatDescription).width } ?? 0
                if best == nil || dd.width > bestDepthW || (dd.width == bestDepthW && dims.width > bestRGBW) {
                    bestDepthW = dd.width
                    best = (f, d)
                }
            }
        }
        if let (vf, df) = best {
            dev.activeFormat = vf
            dev.activeDepthDataFormat = df
        } else if let vf = dev.formats.first(where: { !$0.supportedDepthDataFormats.isEmpty }) {
            dev.activeFormat = vf
            dev.activeDepthDataFormat = vf.supportedDepthDataFormats.first
        }
        // 原始记录时把帧率开到所选格式允许的最高值（带深度的格式通常是 30，个别是 60）。
        let maxRate = dev.activeFormat.videoSupportedFrameRateRanges.map(\.maxFrameRate).max() ?? 30
        if rawRecorder != nil {
            dev.activeVideoMinFrameDuration = CMTime(value: 1, timescale: CMTimeScale(maxRate.rounded()))
            nominalFPS = maxRate
        } else {
            nominalFPS = min(30, maxRate)
        }
        dev.unlockForConfiguration()
        rawRecorder?.nominalFPS = nominalFPS
        let dims0 = CMVideoFormatDescriptionGetDimensions(dev.activeFormat.formatDescription)
        rawRecorder?.logEvent("video_format", ["width": Int(dims0.width), "height": Int(dims0.height), "fps": nominalFPS,
                                               "source": "AVCaptureDevice builtInTrueDepthCamera"])

        if let conn = videoOutput.connection(with: .video), conn.isCameraIntrinsicMatrixDeliverySupported {
            conn.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        // 保持传感器原始朝向：不设置旋转、不镜像，深度与彩色一致。
        session.commitConfiguration()

        let sync = AVCaptureDataOutputSynchronizer(dataOutputs: [videoOutput, depthOutput])
        sync.setDelegate(self, queue: queue)
        synchronizer = sync

        index = 0
        firstTimestamp = nil
        queue.sync { running = true }
        queue.async { [weak self] in
            self?.session.startRunning()
            self?.onStatus?("AVFoundation TrueDepth 已启动（无位姿）")
        }
    }

    func stop(completion: @escaping () -> Void) {
        queue.async { [self] in
            running = false
            session.stopRunning()
            completion()
        }
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput synchronizedDataCollection: AVCaptureSynchronizedDataCollection) {
        guard running else { return }
        guard let videoData = synchronizedDataCollection.synchronizedData(for: videoOutput) as? AVCaptureSynchronizedSampleBufferData,
              !videoData.sampleBufferWasDropped else { return }
        let depthSync0 = synchronizedDataCollection.synchronizedData(for: depthOutput) as? AVCaptureSynchronizedDepthData
        let depthOK = depthSync0.map { !$0.depthDataWasDropped } ?? false
        let sample = videoData.sampleBuffer
        let ts = CMTimeGetSeconds(sample.presentationTimeStamp)
        guard let pixel = CMSampleBufferGetImageBuffer(sample) else { return }

        // 原始记录：每一帧视频；有深度的帧同时记深度。抽稀在后面。
        var rawVideoIndex: Int?
        if let raw = rawRecorder {
            var info: [String: Any] = ["w": CVPixelBufferGetWidth(pixel), "h": CVPixelBufferGetHeight(pixel),
                                       "K": intrinsics(sample: sample, depth: depthOK ? depthSync0?.depthData : nil,
                                                       rgbW: CVPixelBufferGetWidth(pixel), rgbH: CVPixelBufferGetHeight(pixel)),
                                       "has_depth": depthOK]
            if let dev = device {
                info["lens_pos"] = Double(dev.lensPosition)
                info["iso"] = Double(dev.iso)
                let e = CMTimeGetSeconds(dev.exposureDuration)
                if e.isFinite { info["exposure_s"] = e }
            }
            rawVideoIndex = raw.appendVideo(pixel, timestamp: ts, info: info)
            if depthOK, let dd = depthSync0?.depthData, let (d, dw, dh) = PixelConversion.depthBytes(from: dd) {
                raw.appendDepth(depth: d, conf: nil, width: dw, height: dh, timestamp: ts, videoIndex: rawVideoIndex)
            }
        }

        guard depthOK, let depthSync = depthSync0 else { return }
        guard throttle.shouldEmit(at: ts) else { return }
        if firstTimestamp == nil { firstTimestamp = ts }
        let rgbW = CVPixelBufferGetWidth(pixel)
        let rgbH = CVPixelBufferGetHeight(pixel)

        guard let (depthBytes, dw, dh) = PixelConversion.depthBytes(from: depthSync.depthData) else { return }
        guard let jpg = conversion.jpeg(from: pixel, quality: jpegQuality) else { return }

        let k = intrinsics(sample: sample, depth: depthSync.depthData, rgbW: rgbW, rgbH: rgbH)

        let header = FrameHeader(
            index: index,
            t_sec: ts - (firstTimestamp ?? ts),
            intrinsics: k,
            rgb_size: [rgbW, rgbH],
            depth_size: [dw, dh],
            pose_arkit: nil,
            has_conf: false
        )
        index += 1
        onFrame?(CapturedFrame(header: header, jpg: jpg, depth: depthBytes, conf: nil))
    }
    /// 内参：优先取样本缓冲附带的矩阵（已按彩色帧尺寸），否则用深度标定数据按参考尺寸缩放；都取不到为四个 0。
    private func intrinsics(sample: CMSampleBuffer, depth: AVDepthData?, rgbW: Int, rgbH: Int) -> [Double] {
        if let att = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix, attachmentModeOut: nil),
           let data = att as? Data, data.count == MemoryLayout<matrix_float3x3>.size {
            let m = data.withUnsafeBytes { $0.load(as: matrix_float3x3.self) }
            return MatrixConversion.intrinsicsArray(m)
        }
        if let cal = depth?.cameraCalibrationData {
            let ref = cal.intrinsicMatrixReferenceDimensions
            return MatrixConversion.scaleIntrinsics(MatrixConversion.intrinsicsArray(cal.intrinsicMatrix),
                                                    from: (Int(ref.width), Int(ref.height)), to: (rgbW, rgbH))
        }
        return [0, 0, 0, 0]
    }
}
