import Foundation
import PropScanCore

/// 三种采集来源的公共接口。回调在来源自己的后台队列上调用。
protocol FrameSource: AnyObject {
    /// 每帧调用一次。已经按目标帧率抽稀。
    var onFrame: ((CapturedFrame) -> Void)? { get set }
    /// 状态文字（追踪状态、中断、错误），给界面显示。
    var onStatus: ((String) -> Void)? { get set }
    /// 不为 nil 时，来源把抽稀之前的每一帧视频与每一份深度交给它（见 RawRecorder）。
    var rawRecorder: RawRecorder? { get set }
    /// 传感器在所选格式下的名义帧率，start() 之后有效；原始记录用它设定编码码率。
    var nominalFPS: Double { get }
    func start() throws
    func stop(completion: @escaping () -> Void)
}

enum SourceAvailability {
    case available
    case unavailable(String)

    var message: String? {
        if case .unavailable(let m) = self { return m }
        return nil
    }
}

/// 按目标帧率抽稀。传感器给 30 或 60 fps，只放行间隔够长的帧。
struct FrameThrottle {
    let interval: Double
    private var lastEmitted: Double = -.infinity

    init(targetFPS: Int) {
        interval = 1.0 / Double(max(1, targetFPS))
    }

    mutating func shouldEmit(at timestamp: Double) -> Bool {
        // 留 10% 余量，避免因传感器时间抖动漏掉整拍。
        if timestamp - lastEmitted >= interval * 0.9 {
            lastEmitted = timestamp
            return true
        }
        return false
    }
}

enum CaptureError: LocalizedError {
    case unsupported(String)
    case cameraDenied
    case configuration(String)

    var errorDescription: String? {
        switch self {
        case .unsupported(let s): return s
        case .cameraDenied: return "相机权限被拒绝。请在系统设置里允许 PropScan 使用相机。"
        case .configuration(let s): return s
        }
    }
}
