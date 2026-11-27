import Foundation

/// 采集回调的逐阶段计时（2026-10-03 Andy 定：先加计时，再决定后续优化）。纯逻辑，不依赖相机，手机端与自测共用。
///
/// 用法：每帧在 ARKit 回调里对各阶段计时后调 add(stage:ms:)，回调结束时调 endFrame(callbackMs:backlogMs:now:)。
/// 距上一次汇总满 window 秒时 endFrame 返回一份汇总（写进 raw/events.jsonl 的 frame_timing 事件），其余时候返回 nil。
///
/// 汇总的字段：
///   window_s        这一份覆盖的时长（秒，按 now 计）
///   frames          这段时间里处理的帧数
///   over_33ms       回调总时长超过 33 ms 的帧数（30 fps 下一帧的间隔约 33 ms，超过就会挤占下一帧）
///   backlog_ms      回调开始时刻与这一帧传感器时间戳之差：{median, p90, max}。含 ARKit 自身的处理时间，不只是排队
///   stages          各阶段的耗时（毫秒）：{阶段名: {median, p90, max, n}}；n 是这段时间里这一阶段实际执行的次数
/// 阶段名见 Stage；callback 是整个回调。
public final class FrameTiming {
    public enum Stage: String, CaseIterable {
        case blur = "blur"                  // 运动模糊估计
        case torch = "torch"                // 闪光灯交替的逐帧计数
        case emit = "emit"                  // 抽稀写 frames/（手机端 JPEG 关掉时只剩深度统计）
        case guide = "guide"                // 找桨与覆盖统计（GuideEngine.process，含它要的取数据）
        case frameInfo = "frame_info"       // 组装每帧信息（内参、位姿、EXIF 等）
        case depth = "depth"                // 深度与置信度从像素缓冲转成字节（每帧一次，记录、推流、找桨共用）
        case appendVideo = "append_video"   // 交给编码器（只编一遍：本地 video.mov 与推流共用这一次，编码在别的线程上做）
        case liveSend = "live_send"         // 未压缩画面的旧发法交给推流（压缩发送时没有这一阶段）
        case callback = "callback"          // 整个回调
    }

    /// 回调总时长的超时界限（毫秒）。
    public static let overrunMs = 33.0

    public let window: Double
    private var samples: [Stage: [Double]] = [:]
    private var backlog: [Double] = []
    private var frames = 0
    private var overruns = 0
    private var windowStart: Double?

    public init(window: Double = 1.0) { self.window = window }

    public func add(_ stage: Stage, ms: Double) {
        guard ms.isFinite else { return }
        samples[stage, default: []].append(ms)
    }

    /// now：处理时刻（与 ARFrame.timestamp 同为开机以来的秒数）。返回汇总或 nil。
    public func endFrame(callbackMs: Double, backlogMs: Double, now: Double) -> [String: Any]? {
        if windowStart == nil { windowStart = now }
        add(.callback, ms: callbackMs)
        if backlogMs.isFinite { backlog.append(backlogMs) }
        frames += 1
        if callbackMs > Self.overrunMs { overruns += 1 }
        guard let start = windowStart, now - start >= window else { return nil }
        let out = summary(windowSeconds: now - start)
        reset(start: now)
        return out
    }

    /// 当前未满一个窗口的部分（结束采集时调用，最后不足一秒的也记下来）。没有帧时返回 nil。
    public func flush(now: Double) -> [String: Any]? {
        guard frames > 0, let start = windowStart else { return nil }
        let out = summary(windowSeconds: now - start)
        reset(start: now)
        return out
    }

    private func reset(start: Double) {
        samples.removeAll(keepingCapacity: true)
        backlog.removeAll(keepingCapacity: true)
        frames = 0
        overruns = 0
        windowStart = start
    }

    private func summary(windowSeconds: Double) -> [String: Any] {
        var stages: [String: Any] = [:]
        for s in Stage.allCases {
            guard let v = samples[s], !v.isEmpty else { continue }
            var d = Self.describe(v)
            d["n"] = v.count
            stages[s.rawValue] = d
        }
        var out: [String: Any] = ["window_s": Self.round3(windowSeconds), "frames": frames, "over_33ms": overruns, "stages": stages]
        if !backlog.isEmpty { out["backlog_ms"] = Self.describe(backlog) }
        return out
    }

    /// {median, p90, max}，保留三位小数。
    public static func describe(_ v: [Double]) -> [String: Any] {
        let s = v.sorted()
        return ["median": round3(quantile(sorted: s, 0.5)), "p90": round3(quantile(sorted: s, 0.9)), "max": round3(s.last ?? 0)]
    }

    /// 线性插值分位数（与 numpy.percentile 的默认算法相同）。s 须已排序且非空。
    public static func quantile(sorted s: [Double], _ q: Double) -> Double {
        guard !s.isEmpty else { return .nan }
        let pos = q * Double(s.count - 1)
        let lo = Int(pos.rounded(.down)), hi = min(lo + 1, s.count - 1)
        return s[lo] + (s[hi] - s[lo]) * (pos - Double(lo))
    }

    static func round3(_ x: Double) -> Double { (x * 1000).rounded() / 1000 }

    /// 当前时刻（开机以来的秒数），与 ARFrame.timestamp 同一时基。
    @inline(__always) public static func now() -> Double { ProcessInfo.processInfo.systemUptime }

    /// 给 Mac 实时接收页看的简要：最近一秒回调总时长的中位数、超时帧数、帧数。由完整汇总取出。
    public static func brief(_ summary: [String: Any]) -> [String: Any] {
        var out: [String: Any] = ["frames": summary["frames"] ?? 0, "over_33ms": summary["over_33ms"] ?? 0]
        if let st = summary["stages"] as? [String: Any], let cb = st[Stage.callback.rawValue] as? [String: Any] {
            out["cb_median_ms"] = cb["median"] ?? 0
            out["cb_max_ms"] = cb["max"] ?? 0
        }
        if let b = summary["backlog_ms"] as? [String: Any] { out["backlog_median_ms"] = b["median"] ?? 0 }
        return out
    }

    /// Mac 实时接收页上的一行字。
    public static func briefText(_ b: [String: Any]) -> String {
        func num(_ k: String) -> Double { (b[k] as? NSNumber)?.doubleValue ?? 0 }
        return String(format: "手机回调（最近一秒）：中位 %.1f ms，最长 %.1f ms，超过 33 ms 的 %d 帧（共 %d 帧），积压中位 %.0f ms",
                      num("cb_median_ms"), num("cb_max_ms"), Int(num("over_33ms")), Int(num("frames")), num("backlog_median_ms"))
    }
}
