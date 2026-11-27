import Foundation
import PropScanCore
import Combine

/// FEATURES.md I8 设置。所有值存 UserDefaults，采集开始时读一次快照。
final class AppSettings: ObservableObject {
    static let shared = AppSettings()

    enum FrontMode: String, CaseIterable, Identifiable {
        case arkit
        case avfoundation
        var id: String { rawValue }
        var displayName: String {
            switch self {
            case .arkit: return "ARKit 人脸追踪配置（含位姿）"
            case .avfoundation: return "AVFoundation TrueDepth（无位姿）"
            }
        }
    }

    @Published var targetFPS: Int { didSet { save() } }              // 10 或 15
    @Published var jpegQuality: Double { didSet { save() } }         // 0.3–0.95
    /// 后置路在手机上另存每秒 10 帧的 JPEG 与深度（frames/）。默认关（Andy 2026-10-03 定：去掉手机端 JPEG，省下回调里的 4K JPEG 编码）；
    /// 关掉时 frames/ 由 Mac 实时接收时自己生成，或之后用 pipeline/tools/extract_raw.py 从 raw/ 生成。前置路不受影响。
    @Published var rearJPEG: Bool { didSet { save() } }
    @Published var saveConfidence: Bool { didSet { save() } }        // 后置路是否保存置信度
    @Published var manualHost: String { didSet { save() } }          // Mac 端地址，空则只用 Bonjour
    @Published var manualPort: Int { didSet { save() } }
    @Published var streamingEnabled: Bool { didSet { save() } }
    @Published var frontMode: FrontMode { didSet { save() } }
    @Published var previewEnabled: Bool { didSet { save() } }
    @Published var rawRecording: Bool { didSet { save() } }          // 原始记录：全部视频帧、深度、IMU、事件
    @Published var liveRawStreaming: Bool { didSet { save() } }      // 采集时把全部数据实时发到 Mac
    @Published var liveCompressed: Bool { didSet { save() } }        // 实时发到 Mac 的视频先压成 HEVC（关掉则发未压缩画面）
    @Published var prefer4K: Bool { didSet { save() } }              // 后置路用 4K 视频格式（16:9，视场比 4:3 窄）
    @Published var tabletopBoard: Bool { didSet { save() } }         // 新建会话：平放桌面时桌上有 iPad 显示的标记板（记住上次的选择）
    // 新建会话的“闪光灯交替”（2026-09-28）：开关本身不记住，每次新建会话默认关；周期与亮度记住上次的选择。
    @Published var torchPeriod: Int { didSet { save() } }            // 每几帧切换一次：1、2、3
    @Published var torchLevel: Double { didSet { save() } }          // 闪光灯亮度 0.1–1.0
    // 按位姿触发（2026-10-03）：每次开几帧、手机端假定的延迟；记住上次的选择
    @Published var torchBurstFrames: Int { didSet { save() } }       // 2–8
    @Published var torchDelayFrames: Int { didSet { save() } }       // 0–8

    private let defaults = UserDefaults.standard
    private var loading = true

    private init() {
        let d = UserDefaults.standard
        targetFPS = d.object(forKey: "targetFPS") as? Int ?? 10
        jpegQuality = d.object(forKey: "jpegQuality") as? Double ?? 0.85
        rearJPEG = d.object(forKey: "rearPhoneJPEG") as? Bool ?? false
        saveConfidence = d.object(forKey: "saveConfidence") as? Bool ?? true
        manualHost = d.string(forKey: "manualHost") ?? ""
        manualPort = d.object(forKey: "manualPort") as? Int ?? Int(PropScanStream.port)
        streamingEnabled = d.object(forKey: "streamingEnabled") as? Bool ?? true
        frontMode = FrontMode(rawValue: d.string(forKey: "frontMode") ?? "") ?? .arkit
        previewEnabled = d.object(forKey: "previewEnabled") as? Bool ?? true
        rawRecording = d.object(forKey: "rawRecording") as? Bool ?? true
        prefer4K = d.object(forKey: "prefer4K") as? Bool ?? true
        liveRawStreaming = d.object(forKey: "liveRawStreaming") as? Bool ?? true
        liveCompressed = d.object(forKey: "liveCompressed") as? Bool ?? true
        tabletopBoard = d.object(forKey: "tabletopBoard") as? Bool ?? false
        torchPeriod = d.object(forKey: "torchPeriod") as? Int ?? 2
        torchLevel = d.object(forKey: "torchLevel") as? Double ?? 1.0
        torchBurstFrames = d.object(forKey: "torchBurstFrames") as? Int ?? 4
        torchDelayFrames = d.object(forKey: "torchDelayFrames") as? Int ?? 2
        loading = false
    }

    private func save() {
        guard !loading else { return }
        defaults.set(targetFPS, forKey: "targetFPS")
        defaults.set(jpegQuality, forKey: "jpegQuality")
        defaults.set(rearJPEG, forKey: "rearPhoneJPEG")
        defaults.set(saveConfidence, forKey: "saveConfidence")
        defaults.set(manualHost, forKey: "manualHost")
        defaults.set(manualPort, forKey: "manualPort")
        defaults.set(streamingEnabled, forKey: "streamingEnabled")
        defaults.set(frontMode.rawValue, forKey: "frontMode")
        defaults.set(previewEnabled, forKey: "previewEnabled")
        defaults.set(rawRecording, forKey: "rawRecording")
        defaults.set(prefer4K, forKey: "prefer4K")
        defaults.set(liveRawStreaming, forKey: "liveRawStreaming")
        defaults.set(liveCompressed, forKey: "liveCompressed")
        defaults.set(tabletopBoard, forKey: "tabletopBoard")
        defaults.set(torchPeriod, forKey: "torchPeriod")
        defaults.set(torchLevel, forKey: "torchLevel")
        defaults.set(torchBurstFrames, forKey: "torchBurstFrames")
        defaults.set(torchDelayFrames, forKey: "torchDelayFrames")
    }

    /// 采集期间用的只读快照，避免中途改设置影响正在进行的会话。
    struct Snapshot {
        var targetFPS: Int
        var jpegQuality: Double
        var rearJPEG: Bool
        var saveConfidence: Bool
        var manualHost: String
        var manualPort: Int
        var streamingEnabled: Bool
        var frontMode: FrontMode
        var previewEnabled: Bool
        var rawRecording: Bool
        var prefer4K: Bool
        var liveRawStreaming: Bool
        var liveCompressed: Bool
    }

    var snapshot: Snapshot {
        Snapshot(targetFPS: targetFPS, jpegQuality: jpegQuality, rearJPEG: rearJPEG, saveConfidence: saveConfidence,
                 manualHost: manualHost.trimmingCharacters(in: .whitespaces), manualPort: manualPort,
                 streamingEnabled: streamingEnabled, frontMode: frontMode, previewEnabled: previewEnabled,
                 rawRecording: rawRecording, prefer4K: prefer4K, liveRawStreaming: liveRawStreaming, liveCompressed: liveCompressed)
    }
}
