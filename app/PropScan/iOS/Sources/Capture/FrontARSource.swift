import Foundation
import PropScanCore
import ARKit
import AVFoundation

/// I3 前置路首选：ARFaceTrackingConfiguration + isWorldTrackingEnabled。
/// 取 frame.capturedDepthData（TrueDepth）与 camera.transform。
/// 未经真机验证的点：画面里没有人脸时 capturedDepthData 是否仍然有值。若为 nil，切到 FrontAVSource。
final class FrontARSource: NSObject, FrameSource, ARSessionDelegate {
    var onFrame: ((CapturedFrame) -> Void)?
    var onStatus: ((String) -> Void)?
    var rawRecorder: RawRecorder?
    private(set) var nominalFPS: Double = 60

    let session = ARSession()
    private let queue = DispatchQueue(label: "propscan.front.ar", qos: .userInitiated)
    private let conversion = PixelConversion()
    private var throttle: FrameThrottle
    private let jpegQuality: Double
    private var index = 0
    private var firstTimestamp: Double?
    private var running = false
    private var lastDepthTimestamp: Double = -1
    private var framesWithoutDepth = 0
    private var reportedNoDepth = false

    init(settings: AppSettings.Snapshot) {
        throttle = FrameThrottle(targetFPS: settings.targetFPS)
        jpegQuality = settings.jpegQuality
        super.init()
    }

    static func availability() -> SourceAvailability {
        guard ARFaceTrackingConfiguration.isSupported else {
            return .unavailable("此设备不支持 ARKit 人脸追踪配置（模拟器上没有相机）。")
        }
        guard AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) != nil else {
            return .unavailable("此设备没有前置 TrueDepth 相机。")
        }
        return .available
    }

    func start() throws {
        if let msg = Self.availability().message { throw CaptureError.unsupported(msg) }
        let config = ARFaceTrackingConfiguration()
        config.isLightEstimationEnabled = false
        config.maximumNumberOfTrackedFaces = 1
        if ARFaceTrackingConfiguration.supportsWorldTracking {
            config.isWorldTrackingEnabled = true
        } else {
            onStatus?("此设备不支持人脸追踪配合世界追踪，位姿可能不可用")
        }
        // 优先 4:3 格式，与 TrueDepth 深度图（4:3）同视场。
        if let fmt = ARFaceTrackingConfiguration.supportedVideoFormats
            .filter({ abs($0.imageResolution.width / $0.imageResolution.height - 4.0 / 3.0) < 0.01 })
            .max(by: { $0.imageResolution.width < $1.imageResolution.width }) {
            config.videoFormat = fmt
        }
        nominalFPS = Double(config.videoFormat.framesPerSecond)
        rawRecorder?.nominalFPS = nominalFPS
        let res0 = config.videoFormat.imageResolution
        rawRecorder?.logEvent("video_format", ["width": Int(res0.width), "height": Int(res0.height), "fps": nominalFPS,
                                               "source": "ARFaceTrackingConfiguration"])
        session.delegate = self
        session.delegateQueue = queue
        index = 0
        firstTimestamp = nil
        lastDepthTimestamp = -1
        framesWithoutDepth = 0
        reportedNoDepth = false
        queue.sync { running = true }
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
        onStatus?("ARKit 人脸追踪配置已启动（含世界追踪）")
    }

    func stop(completion: @escaping () -> Void) {
        // This barrier follows every accepted frame callback. Later callbacks see running=false.
        queue.async { [self] in
            running = false
            session.pause()
            completion()
        }
    }

    func session(_ session: ARSession, didUpdate frame: ARFrame) {
        guard running else { return }
        let emitted = emitThrottled(frame)
        guard let raw = rawRecorder else { return }
        var info = RearARSource.rawInfo(frame)
        info["frames_index"] = emitted.map { $0 as Any } ?? NSNull()
        let vi = raw.appendVideo(frame.capturedImage, timestamp: frame.timestamp, info: info)
        // 深度约 15 fps：同一份深度只记一次
        if let dd = frame.capturedDepthData, frame.capturedDepthDataTimestamp != lastRawDepthTimestamp,
           let (d, dw, dh) = PixelConversion.depthBytes(from: dd) {
            lastRawDepthTimestamp = frame.capturedDepthDataTimestamp
            raw.appendDepth(depth: d, conf: nil, width: dw, height: dh, timestamp: frame.capturedDepthDataTimestamp, videoIndex: vi)
        }
    }

    private var lastRawDepthTimestamp: Double = -1

    /// 抽稀后的一帧，给写盘、实时流与预览。返回写出的帧号；这一帧不写则为 nil。
    private func emitThrottled(_ frame: ARFrame) -> Int? {
        guard let depthData = frame.capturedDepthData else {
            framesWithoutDepth += 1
            // 连续 3 秒（60 fps 计）没有深度就提示一次，让操作者知道该切到 AVFoundation 备用路径。
            if framesWithoutDepth > 180, !reportedNoDepth {
                reportedNoDepth = true
                onStatus?("ARKit 未输出前置深度（capturedDepthData 为空）。请在设置里切换到 AVFoundation 备用路径。")
            }
            return nil
        }
        framesWithoutDepth = 0
        // 深度约 15 fps，比彩色慢；同一份深度只用一次。
        guard frame.capturedDepthDataTimestamp != lastDepthTimestamp else { return nil }
        lastDepthTimestamp = frame.capturedDepthDataTimestamp
        guard throttle.shouldEmit(at: frame.timestamp) else { return nil }
        if firstTimestamp == nil { firstTimestamp = frame.timestamp }

        guard let (depthBytes, dw, dh) = PixelConversion.depthBytes(from: depthData) else { return nil }
        guard let jpg = conversion.jpeg(from: frame.capturedImage, quality: jpegQuality) else { return nil }

        let res = frame.camera.imageResolution
        let header = FrameHeader(
            index: index,
            t_sec: frame.timestamp - (firstTimestamp ?? frame.timestamp),
            intrinsics: MatrixConversion.intrinsicsArray(frame.camera.intrinsics),
            rgb_size: [Int(res.width), Int(res.height)],
            depth_size: [dw, dh],
            pose_arkit: MatrixConversion.poseArray(frame.camera.transform),
            has_conf: false
        )
        index += 1
        onFrame?(CapturedFrame(header: header, jpg: jpg, depth: depthBytes, conf: nil))
        return header.index
    }

    func session(_ session: ARSession, cameraDidChangeTrackingState camera: ARCamera) {
        onStatus?(RearARSource.describe(camera.trackingState))
    }

    func session(_ session: ARSession, didFailWithError error: Error) {
        onStatus?("ARKit 出错：\(error.localizedDescription)")
    }

    func sessionWasInterrupted(_ session: ARSession) {
        onStatus?("ARKit 会话被中断")
    }

    func sessionInterruptionEnded(_ session: ARSession) {
        onStatus?("ARKit 会话恢复")
    }
}
