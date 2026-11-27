import Foundation
import simd

/// 闪光灯按位姿触发（2026-10-03，Andy 定）：只在手机到了还缺开、关帧对的明暗格子、又拿得稳时开一小段闪光灯。
/// 起因：固定周期交替（每 1 到 3 帧切换，一分钟约 900 次）造成不必要的明暗变化，影响 ARKit 追踪和找板的稳定。
///
/// 纯逻辑，不碰相机与闪光灯：手机端（iOS/Sources/Capture/RearARSource.swift 的 TorchStrober）每个 ARFrame 调一次 step，
/// 按返回的 command 下达开关命令；只用位姿的回放（Core/Tests/GuideReplay.swift --poses）调同一个 step。
///
/// 格子：TorchCellsSpec（低、中、高三个仰角环；2026-10-05 起低圈、中圈各 12 个方位、高圈 8 个，共 32 格，之前每环 8 个共 24 格），
///   方位、仰角按 GuideEngine 定下的桨的位置（PropLocation.viewAngles）。
/// 触发条件（全部满足）：知道桨的位置；ARKit 追踪正常；相机在某一格里；这一格还没有 min_pairs_per_cell 对、触发次数不到 max_triggers_per_cell；
///   整支桨在画面里且不太远（GuideLogic.assess，不看模糊）；离上一次关灯命令已过 cooldown_s 秒；拿得稳：平移速度 < stable_mm_s 毫米每秒、
///   转动 < stable_deg_s 度每秒，连续 stable_frames 帧（速度按当前帧与约 speed_span_s 秒之前的那一帧之差算）。
/// 一次开灯（以触发那一帧的帧号为 k）：处理第 k 帧时下达开灯命令，处理第 k + burst_frames 帧时下达关灯命令；
///   计划状态（torch_target）为开的帧是 k + lead_frames 到 k + lead_frames + burst_frames − 1。
/// 有没有记到一对：按假定的延迟 D（assumed_delay_frames，与 torch_check.py 的延迟同一定义：
///   画面第 j 帧的实际状态 = 第 j − D 帧记录的 torch_cmd），开灯帧是 k+1+D 到 k+burst_frames+D，第一张开灯帧可能半亮不算；
///   关灯后的第一张完整关灯帧是 k+burst_frames+D+2（判定帧）。两条都满足才算这一格记到一对：
///   1. 从触发到判定帧，每一帧追踪正常、仍在同一格、整支桨在画面里；
///   2. 亮度检查（2026-10-05 加，spec.min_flash_ratio > 0 且调用方给了 luma 时）：桨框（GuideLogic.boxCorners 投到画面上的外接矩形）里的
///      平均灰度。两边比较：关灯值 = max(触发前一帧 k−1, 判定帧 k+burst_frames+D+2)，开灯值 = k+1 到判定帧前一帧里最亮的一帧，
///      上升比例（开 − 关）/ 关 ≥ min_flash_ratio。只和触发前一帧比时，拿稳后镜头仍在慢慢移动，框内亮度会单调变几个百分点，
///      分不出有没有亮；关灯值取前后两边较亮的一个，这种单调变化不会被算成闪光灯（任务 C 用 10-04 数据定的做法与门槛 0.03）。
///      开灯窗口覆盖延迟 0 到 D+1 帧，10-04 实测的延迟 1 到 2 帧都在里面。触发前一帧没取到亮度时（那一帧还不像要触发，例如桨刚进画面）
///      用触发那一帧代替：处理它时才下达开灯命令，它的曝光在命令之前，也是关灯帧。
///      不过的一对不算数，这一格仍算缺，冷却后可以再触发（同一格仍最多 max_triggers_per_cell 次）。
///      回放只有位姿、没有画面时不给 luma，这一条不检查（事件里 flash_ok 为 null）。
///   真实延迟要真机上用 torch_check.py 测；手机端的判定只决定还要不要再触发，离线工具另行核对。
public struct TorchTrigger {
    public enum Reason: String {
        case waiting = "waiting"             // 还没开始（锁定之前）；step 不会返回它，给调用方用
        case noLocation = "no_location"      // 还不知道桨在哪
        case tracking = "tracking"           // ARKit 追踪不正常
        case outsideCells = "outside_cells"  // 不在任何明暗格里（仰角低于最低一环）
        case cellDone = "cell_done"          // 这一格已有足够的对
        case cellGaveUp = "cell_gave_up"     // 这一格已触发到上限、仍没有记到一对
        case cooldown = "cooldown"           // 上一次关灯后还没过冷却时间
        case propNotInView = "prop_not_in_view"
        case unstable = "unstable"           // 没拿稳
        case burst = "burst"                 // 正在一次开灯里（从触发到估计看到关灯后的完整一帧）
        case triggered = "triggered"         // 这一帧触发
    }

    /// 桨框在画面上的外接矩形（像素；坐标系是传给 step 的相机的 width × height；x1、y1 不含；已裁到画面以内）。
    public struct PropRect: Equatable {
        public var x0: Int, y0: Int, x1: Int, y1: Int
        public var width: Int, height: Int   // 这个坐标系的画面大小
        public init(x0: Int, y0: Int, x1: Int, y1: Int, width: Int, height: Int) {
            self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1; self.width = width; self.height = height
        }
        public var area: Int { max(0, x1 - x0) * max(0, y1 - y0) }
        public var array: [Int] { [x0, y0, x1, y1] }
    }

    public struct Burst {
        public var id: Int
        public var cell: Int
        public var attempt: Int
        public var triggerK: Int
        public var triggerT: Double
        /// 下达关灯命令的帧号
        public var offK: Int
        /// 估计看到关灯后第一张完整关灯帧的帧号；到这一帧判定有没有记到一对
        public var doneK: Int
        public var offT: Double?
        public var ok = true
        public var why: String?
        /// 亮度检查：调用方给了 luma 才检查；触发前的关灯值（k−1，取不到时用触发帧 k）与它在第几帧（相对触发帧）、判定帧的关灯值、
        /// 开灯窗口里的最大值与它在第几帧、窗口里逐帧的值（k+1 到判定帧）
        public var lumaChecked = false
        public var lumaBefore: Double?
        public var lumaBeforeOffset: Int?
        public var lumaAfter: Double?
        public var lumaOff: Double? {
            switch (lumaBefore, lumaAfter) {
            case let (a?, b?): return max(a, b)
            default: return nil
            }
        }
        public var lumaOn: Double?
        public var lumaOnOffset: Int?
        public var lumaFrames: [Double?] = []
    }

    public struct Step {
        /// 这一帧按计划应处于的状态
        public var target = false
        /// 这一帧要下达的命令（nil = 不下达）
        public var command: Bool?
        public var burstID: Int?
        /// 相机这一帧所在的明暗格（不在格子里或不知道桨的位置时为 nil）
        public var cellID: Int?
        public var reason: Reason = .noLocation
        /// 要写进 events.jsonl 的事件：torch_burst（触发）、torch_burst_end（判定）
        public var events: [(name: String, detail: [String: Any])] = []
        public var az: Float?
        public var el: Float?
        public var speedMMs: Double?
        public var speedDegs: Double?
        public var stable = false
    }

    public let spec: TorchStrobeSpec
    /// 各格记到的对数、触发次数
    public private(set) var pairs: [Int]
    public private(set) var triggers: [Int]
    public private(set) var bursts = 0
    public private(set) var validBursts = 0
    /// 位姿等条件都满足、只因亮度上升不够（或取不到亮度）没算数的次数
    public private(set) var flashRejected = 0
    /// 每次开灯的判定结果（写进 summary 的 bursts_detail）
    public private(set) var burstLog: [[String: Any]] = []
    /// 当前帧号（第一次调用 step 时为 0）
    public private(set) var k = -1
    public private(set) var active: Burst?
    private var cooldownUntil = -Double.infinity
    private var stableCount = 0
    private var history: [(t: Double, T: simd_float4x4)] = []
    /// 上一帧的桨框亮度（只在下一帧可能触发时取，见 step），触发时作“触发前一帧”的关灯值
    private var lastLuma: (k: Int, v: Double)?

    public init(spec: TorchStrobeSpec) {
        self.spec = spec
        pairs = [Int](repeating: 0, count: spec.cells.cellCount)
        triggers = [Int](repeating: 0, count: spec.cells.cellCount)
    }

    public var cellCount: Int { spec.cells.cellCount }
    public func done(_ c: Int) -> Bool { pairs[c] >= spec.min_pairs_per_cell }
    public var cellsDone: Int { (0..<cellCount).filter { done($0) }.count }

    /// 界面上的一行：“明暗格 已有 n/32、触发 m 次”，有亮度不够的再加一句。
    public var statusText: String {
        "明暗格 已有 \(cellsDone)/\(cellCount)、触发 \(bursts) 次" + (flashRejected > 0 ? "（亮度不够没算数 \(flashRejected) 次）" : "")
    }

    /// 平移速度（毫米每秒）与转动速度（度每秒）：当前位姿与约 span 秒之前那一帧之差。
    static func speeds(from a: simd_float4x4, to b: simd_float4x4, dt: Double) -> (mm: Double, deg: Double) {
        let dp = simd_length(simd_make_float3(b.columns.3) - simd_make_float3(a.columns.3))
        let rel = simd_mul(simd_inverse(a), b)
        let tr = rel.columns.0.x + rel.columns.1.y + rel.columns.2.z
        let ang = Double(acos(max(-1, min(1, (tr - 1) / 2)))) * 180 / .pi
        return (Double(dp) * 1000 / dt, ang / dt)
    }

    /// 桨框（GuideLogic.boxCorners，与画框线、判断整支桨在不在画面里用的同一个盒子）8 个角投到画面上的外接矩形，裁到画面以内。
    /// 有角在相机后方或裁完是空的时为 nil。
    public static func propRect(camera: GuideCamera, location: PropLocation, radius: Float) -> PropRect? {
        var u0 = Float.infinity, v0 = Float.infinity, u1 = -Float.infinity, v1 = -Float.infinity
        for p in GuideLogic.boxCorners(location, radius: radius) {
            guard let q = camera.project(p) else { return nil }
            u0 = min(u0, q.u); u1 = max(u1, q.u); v0 = min(v0, q.v); v1 = max(v1, q.v)
        }
        let x0 = max(0, Int(u0.rounded(.down))), y0 = max(0, Int(v0.rounded(.down)))
        let x1 = min(camera.width, Int(u1.rounded(.up)) + 1), y1 = min(camera.height, Int(v1.rounded(.up)) + 1)
        guard x1 > x0, y1 > y0 else { return nil }
        return PropRect(x0: x0, y0: y0, x1: x1, y1: y1, width: camera.width, height: camera.height)
    }

    /// 亮度平面（一个像素一个字节，行主序）在矩形里的平均值：每 step × step 个像素取一个点（默认 4，与 1/4 分辨率灰度图的平均同一个量）。
    /// 矩形的坐标系与亮度平面大小不同时按比例换算。videoRange：Y 是 16–235 的视频范围时换算到 0–255。取不到点时为 nil。
    public static func meanLuma(y yp: UnsafePointer<UInt8>, yStride: Int, width W: Int, height H: Int, rect: PropRect,
                                step: Int = 4, videoRange: Bool = false) -> Double? {
        guard W > 0, H > 0, rect.width > 0, rect.height > 0, step >= 1 else { return nil }
        let sx = Double(W) / Double(rect.width), sy = Double(H) / Double(rect.height)
        let x0 = max(0, Int(Double(rect.x0) * sx)), x1 = min(W, Int((Double(rect.x1) * sx).rounded(.up)))
        let y0 = max(0, Int(Double(rect.y0) * sy)), y1 = min(H, Int((Double(rect.y1) * sy).rounded(.up)))
        guard x1 > x0, y1 > y0 else { return nil }
        var sum: UInt64 = 0, n: UInt64 = 0
        var j = y0 + min(step / 2, y1 - y0 - 1)
        while j < y1 {
            let row = yp + j * yStride
            var i = x0 + min(step / 2, x1 - x0 - 1)
            while i < x1 { sum += UInt64(row[i]); n += 1; i += step }
            j += step
        }
        guard n > 0 else { return nil }
        let m = Double(sum) / Double(n)
        return videoRange ? max(0, (m - 16) * 255 / 219) : m
    }

    /// 每个 ARFrame 调一次（锁定之后）。location 为 GuideEngine 当前的桨的位置（GuideEngine.box()），radius 为画框线用的半径。
    /// luma：取这一帧桨框里的平均灰度（见 meanLuma），只在触发那一帧和开灯窗口里的帧调用；为 nil 时不做亮度检查（只有位姿的回放）。
    public mutating func step(t: Double, tracking: Bool, camera: GuideCamera, location: PropLocation?, radius: Float?,
                              luma: ((PropRect) -> Double?)? = nil) -> Step {
        k += 1
        var out = Step()
        // 拿得稳
        if tracking {
            history.append((t, camera.transform))
            while let f = history.first, t - f.t > max(1.0, 4 * spec.speed_span_s) { history.removeFirst() }
            if let ref = history.last(where: { t - $0.t >= spec.speed_span_s }) {
                let s = Self.speeds(from: ref.T, to: camera.transform, dt: t - ref.t)
                out.speedMMs = s.mm; out.speedDegs = s.deg
            }
        } else {
            history.removeAll()
        }
        if let mm = out.speedMMs, let dg = out.speedDegs, tracking, mm < spec.stable_mm_s, dg < spec.stable_deg_s {
            stableCount += 1
        } else {
            stableCount = 0
        }
        out.stable = stableCount >= spec.stable_frames
        // 所在格子与整支桨在不在画面里
        var inView = false
        var dist: Float?
        if let loc = location {
            let a = loc.viewAngles(from: camera.position)
            out.az = a.az; out.el = a.el; dist = a.distance
            out.cellID = spec.cells.cell(az: Double(a.az), el: Double(a.el))
            let v = GuideLogic.assess(camera: camera, location: loc, radius: radius ?? loc.radius, blurPx: nil)
            inView = v.wholePropInFrame && !v.tooFar
        }
        let N = spec.burst_frames, D = spec.assumed_delay_frames, lead = spec.lead_frames

        // 正在一次开灯里
        if var b = active {
            out.burstID = b.id
            out.reason = .burst
            out.target = k >= b.triggerK + lead && k < b.triggerK + lead + N
            if k == b.offK { out.command = false; b.offT = t }
            if b.ok {
                if !tracking { b.ok = false; b.why = "tracking" }
                else if location == nil { b.ok = false; b.why = "no_location" }
                else if out.cellID != b.cell { b.ok = false; b.why = "left_cell" }
                else if !inView { b.ok = false; b.why = "prop_not_in_view" }
            }
            // 开灯窗口（触发后一帧到判定帧前一帧）与判定帧，逐帧取桨框亮度（位姿条件已不满足时不必再取）
            if b.lumaChecked, b.ok, k <= b.doneK, let loc = location, let luma {
                let v = Self.propRect(camera: camera, location: loc, radius: radius ?? loc.radius).flatMap(luma)
                b.lumaFrames.append(v)
                if k == b.doneK {
                    b.lumaAfter = v
                } else if let v, v > (b.lumaOn ?? -Double.infinity) {
                    b.lumaOn = v; b.lumaOnOffset = k - b.triggerK
                }
            }
            if k >= b.doneK {
                // 亮度检查
                var ratio: Double?
                if let off = b.lumaOff, let on = b.lumaOn, off > 0 { ratio = (on - off) / off }
                var flashOK: Bool?
                if b.lumaChecked && spec.min_flash_ratio > 0 { flashOK = ratio.map { $0 >= spec.min_flash_ratio } ?? false }
                if b.ok, flashOK == false {
                    b.ok = false
                    b.why = ratio == nil ? "no_luma" : "flash_weak"
                    flashRejected += 1
                }
                if b.ok { pairs[b.cell] += 1; validBursts += 1 }
                var d: [String: Any] = ["burst_id": b.id, "cell_id": b.cell, "frame_k": k, "t": t, "valid": b.ok,
                                        "pairs_in_cell": pairs[b.cell], "cells_done": cellsDone, "bursts": bursts,
                                        "valid_bursts": validBursts]
                d["why_invalid"] = b.why.map { $0 as Any } ?? NSNull()
                d["flash_checked"] = b.lumaChecked
                d["min_flash_ratio"] = spec.min_flash_ratio
                d["flash_ratio"] = ratio.map { $0 as Any } ?? NSNull()
                d["flash_ok"] = flashOK.map { $0 as Any } ?? NSNull()
                if b.lumaChecked {
                    d["luma_before"] = b.lumaBefore.map { $0 as Any } ?? NSNull()
                    d["luma_before_offset"] = b.lumaBeforeOffset.map { $0 as Any } ?? NSNull()
                    d["luma_after"] = b.lumaAfter.map { $0 as Any } ?? NSNull()
                    d["luma_off"] = b.lumaOff.map { $0 as Any } ?? NSNull()
                    d["luma_on_max"] = b.lumaOn.map { $0 as Any } ?? NSNull()
                    d["luma_on_offset"] = b.lumaOnOffset.map { $0 as Any } ?? NSNull()
                    // k+1 到判定帧逐帧的值，最后一个是判定帧
                    d["luma_window"] = b.lumaFrames.map { $0.map { ($0 * 100).rounded() / 100 as Any } ?? NSNull() }
                }
                out.events.append(("torch_burst_end", d))
                var rec: [String: Any] = ["burst_id": b.id, "cell_id": b.cell, "attempt": b.attempt, "valid": b.ok,
                                          "why_invalid": b.why.map { $0 as Any } ?? NSNull(),
                                          "flash_ratio": ratio.map { $0 as Any } ?? NSNull(), "flash_ok": flashOK.map { $0 as Any } ?? NSNull()]
                if b.lumaChecked {
                    rec["luma_off"] = b.lumaOff.map { $0 as Any } ?? NSNull()
                    rec["luma_on_max"] = b.lumaOn.map { $0 as Any } ?? NSNull()
                }
                burstLog.append(rec)
                cooldownUntil = (b.offT ?? t) + spec.cooldown_s
                active = nil
            } else {
                active = b
            }
            return out
        }

        guard let loc = location else { out.reason = .noLocation; return out }
        guard tracking else { out.reason = .tracking; return out }
        guard let c = out.cellID else { out.reason = .outsideCells; return out }
        if done(c) { out.reason = .cellDone; return out }
        if triggers[c] >= spec.max_triggers_per_cell { out.reason = .cellGaveUp; return out }
        // 这一帧不触发、而下一帧可能触发（整支桨在画面里、再拿稳一帧就够、冷却在约 0.1 秒内结束）时取这一帧的桨框亮度，
        // 作触发前一帧的关灯值；其余帧不取，平时不占回调时间
        if let luma, inView, stableCount >= spec.stable_frames - 1, t + 0.1 >= cooldownUntil, !out.stable || t < cooldownUntil {
            lastLuma = Self.propRect(camera: camera, location: loc, radius: radius ?? loc.radius).flatMap(luma).map { (k, $0) }
        }
        if t < cooldownUntil { out.reason = .cooldown; return out }
        if !inView { out.reason = .propNotInView; return out }
        if !out.stable { out.reason = .unstable; return out }

        // 触发
        bursts += 1
        triggers[c] += 1
        var b = Burst(id: bursts, cell: c, attempt: triggers[c], triggerK: k, triggerT: t, offK: k + N, doneK: k + N + D + 2)
        var rect: PropRect?
        if let luma {
            b.lumaChecked = true
            rect = Self.propRect(camera: camera, location: loc, radius: radius ?? loc.radius)
            if let p = lastLuma, p.k == k - 1 {
                b.lumaBefore = p.v; b.lumaBeforeOffset = -1
            } else if let v = rect.flatMap(luma) {
                // 触发前一帧没取到：用触发这一帧（曝光在开灯命令之前，也是关灯帧）
                b.lumaBefore = v; b.lumaBeforeOffset = 0
            }
        }
        lastLuma = nil
        active = b
        out.reason = .triggered
        out.burstID = b.id
        out.command = true
        out.target = lead == 0
        var d: [String: Any] = ["burst_id": b.id, "cell_id": c, "cell_name": spec.cells.name(c), "attempt": b.attempt,
                                "frame_k": k, "t": t, "burst_frames": N, "off_command_k": b.offK,
                                "expected_on_k": [k + 1 + D, k + N + D], "judge_k": b.doneK, "assumed_delay_frames": D,
                                "centre_world_m": [Double(loc.centre.x), Double(loc.centre.y), Double(loc.centre.z)]]
        if let az = out.az, let el = out.el, let dist {
            d["az_deg"] = Double(az); d["el_deg"] = Double(el); d["distance_m"] = Double(dist)
        }
        if let s = out.speedMMs { d["speed_mm_s"] = s }
        if let s = out.speedDegs { d["rot_deg_s"] = s }
        if b.lumaChecked {
            d["luma_before"] = b.lumaBefore.map { $0 as Any } ?? NSNull()
            d["luma_before_offset"] = b.lumaBeforeOffset.map { $0 as Any } ?? NSNull()
            d["prop_rect"] = rect.map { $0.array as Any } ?? NSNull()
            if let r = rect { d["prop_rect_image"] = [r.width, r.height] }
        }
        out.events.append(("torch_burst", d))
        return out
    }

    /// 结束时的汇总（写进 torch_strobe_stop 事件与 coverage.json 的 torch 一节）。
    public func summary() -> [String: Any] {
        ["cells_done": cellsDone, "cell_count": cellCount, "ring_sectors": spec.cells.ring_sectors, "bursts": bursts,
         "valid_bursts": validBursts, "flash_rejected": flashRejected, "min_flash_ratio": spec.min_flash_ratio,
         "pairs": pairs, "triggers": triggers, "min_pairs_per_cell": spec.min_pairs_per_cell,
         "bursts_detail": burstLog,
         "unfinished_burst": active.map { $0.id as Any } ?? NSNull()]
    }
}
