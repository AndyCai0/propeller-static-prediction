import Foundation

/// FEATURES.md §3 meta.json 里的 board 字段。键名逐字对应。
/// 解码时缺少的键取默认值（iPhone 端写出的 meta.json 总是齐全，Mac 端自动建立的会话可能不齐）。
/// margin_mm 与 name 是 2026-09-23 为 iPad 显示的标记板加的：旧会话没有这两个键，解码为 0 与空串；
/// 编码时只在有值（margin_mm 不为 0、name 不为空）时写出，所以默认板写出的 board 与加这两个键之前逐字相同。
public struct BoardSpec: Codable, Equatable {
    public var type: String
    public var dict: String
    public var marker_mm: Double
    public var gap_mm: Double
    public var cols: Int
    public var rows: Int
    public var margin_mm: Double     // 标记区域外的白边宽度，毫米；0 = 未记录
    public var name: String          // 板的名字，例如 "ipad13_8x6_22mm"；空串 = 未记录

    public init(type: String = "aruco_grid", dict: String = "DICT_4X4_50",
                marker_mm: Double = 20, gap_mm: Double = 5, cols: Int = 6, rows: Int = 4,
                margin_mm: Double = 0, name: String = "") {
        self.type = type
        self.dict = dict
        self.marker_mm = marker_mm
        self.gap_mm = gap_mm
        self.cols = cols
        self.rows = rows
        self.margin_mm = margin_mm
        self.name = name
    }

    /// FEATURES.md §3 与 §5 规定的板：DICT_4X4_50，标记 20 mm，间距 5 mm，6×4。
    public static let featuresDefault = BoardSpec()

    /// 13 英寸 iPad Pro 上由 App 显示的板，与 fixture/ipad13/board_ipad.json 一致：
    /// DICT_4X4_50，8 列 × 6 行，标记 22 mm，间距 6 mm，四周白边 6 mm，含白边 230×174 mm。
    public static let ipad13 = BoardSpec(marker_mm: 22, gap_mm: 6, cols: 8, rows: 6,
                                         margin_mm: 6, name: "ipad13_8x6_22mm")

    enum CodingKeys: String, CodingKey { case type, dict, marker_mm, gap_mm, cols, rows, margin_mm, name }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = BoardSpec.featuresDefault
        type = try c.decodeIfPresent(String.self, forKey: .type) ?? d.type
        dict = try c.decodeIfPresent(String.self, forKey: .dict) ?? d.dict
        marker_mm = try c.decodeIfPresent(Double.self, forKey: .marker_mm) ?? d.marker_mm
        gap_mm = try c.decodeIfPresent(Double.self, forKey: .gap_mm) ?? d.gap_mm
        cols = try c.decodeIfPresent(Int.self, forKey: .cols) ?? d.cols
        rows = try c.decodeIfPresent(Int.self, forKey: .rows) ?? d.rows
        margin_mm = try c.decodeIfPresent(Double.self, forKey: .margin_mm) ?? 0
        name = try c.decodeIfPresent(String.self, forKey: .name) ?? ""
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(type, forKey: .type)
        try c.encode(dict, forKey: .dict)
        try c.encode(marker_mm, forKey: .marker_mm)
        try c.encode(gap_mm, forKey: .gap_mm)
        try c.encode(cols, forKey: .cols)
        try c.encode(rows, forKey: .rows)
        if margin_mm != 0 { try c.encode(margin_mm, forKey: .margin_mm) }
        if !name.isEmpty { try c.encode(name, forKey: .name) }
    }
}

/// 闪光灯试验（2026-09-28 加固定周期交替；2026-10-03 Andy 定改为默认按位姿触发，固定周期留作诊断）。
/// 开灯帧减关灯帧只剩闪光灯造成的明暗，光度立体的第一步试验。
/// 写进 meta.json 的 torch_strobe；没开这个选项的会话不写这个键，写出的 meta.json 与加这个字段之前逐字相同。
/// 每帧的目标状态、下达命令的时间与结果记在 raw/video_frames.jsonl 与 raw/events.jsonl（见 README §3.5b、§3.6）。
///
/// 两种方式（mode）：
///   pose      按位姿触发（默认）：手机到了明暗格子（TorchCellsSpec，朝上一面三个仰角环，低圈、中圈各 12 个方位、高圈 8 个，共 32 格；
///             2026-10-05 前每环 8 个共 24 格）里还缺开、关帧对的一格，追踪正常、拿得稳、整支桨在画面里时，开 burst_frames 帧闪光灯后关，
///             再冷却 cooldown_s 秒；桨框里亮度上升比例不到 min_flash_ratio 的一对不算数（2026-10-05 加）。逻辑在 TorchTrigger.swift。
///   periodic  固定周期（诊断）：开始后先开、关各 marker_frames 帧作标记，之后每 period_frames 帧切换一次。
/// 两种方式都在追踪正常持续 warmup_s 秒时锁定曝光与白平衡（lock_camera；2026-10-05 起不锁对焦），锁定之前不开灯。
public struct TorchStrobeSpec: Codable, Equatable {
    public static let modePose = "pose"
    public static let modePeriodic = "periodic"
    /// "pose" 或 "periodic"。2026-10-03 之前的会话没有这个键，解码为 periodic。
    public var mode: String
    /// 固定周期：每几帧切换一次，2 表示开 2 帧、关 2 帧。只取 1、2、3。按位姿触发时不用（不写出）。
    public var period_frames: Int
    /// 闪光灯亮度档位，0 到 1（AVCaptureDevice.setTorchModeOn(level:)）；实际下达时不超过系统当时允许的上限。
    public var level: Double
    /// 追踪正常持续这么多秒后开始（先让对焦稳定），开始时自动锁定曝光与白平衡；这之前不开灯。
    public var warmup_s: Double
    /// 提前几帧下达命令：处理第 k 帧时按第 k + lead_frames 帧的目标状态下命令。
    public var lead_frames: Int
    /// 开始时是否自动锁定曝光与白平衡（现有锁定按钮的做法；对焦保持自动）。开了闪光灯试验时界面上的按钮不能放开锁定。
    public var lock_camera: Bool
    /// 固定周期的起始标记段：先连续开 marker_frames 帧、再连续关 marker_frames 帧，之后才按周期交替。
    /// 规则交替是周期 2 × period_frames 帧的方波，从画面只能把开关延迟定到这个周期以内；
    /// 标记段比可能的延迟长，离线检查（torch_check.py）靠它定出确切的延迟。0 = 不加。按位姿触发时为 0。
    public var marker_frames: Int
    // 以下只用于按位姿触发
    /// 每次开灯的帧数（2 到 8）。
    public var burst_frames: Int
    /// 手机端估计“有没有记到一对”时假定的延迟：画面第 j 帧的实际状态 = 第 j − 这么多帧时已下达的命令（与 torch_check.py 的延迟同一定义）。
    /// 默认 2 帧是估计值，真机测出后再改（0 到 8）。
    public var assumed_delay_frames: Int
    /// 一次开灯结束（下达关灯命令）后至少隔这么多秒才能再触发。
    public var cooldown_s: Double
    /// 同一格最多触发几次；记到 min_pairs_per_cell 对后不再触发。
    public var max_triggers_per_cell: Int
    /// 一格要几对有效的开、关帧。
    public var min_pairs_per_cell: Int
    /// 一对开、关帧算数要过的亮度检查（2026-10-05 加；只用于按位姿触发）：桨框（GuideLogic.boxCorners 投到画面上的外接矩形）里的平均灰度，
    /// 开灯窗口里最亮的一帧相对关灯值（触发前一帧与判定帧两者较亮的一个）上升的比例（开 − 关）/ 关 不小于这个值，
    /// 否则这一格仍算缺、可以再触发。灰度是画面亮度平面（伽马编码后的 Y，未反伽马）每 4×4 个像素取一个点的平均。0 = 不检查。
    /// 默认 0.03（任务 C 按 10-04 的数据定：22 次开灯在 0.042 到 0.289，没开灯的 1469 个会触发的时刻只有 3 个超过 0.03）。
    /// 旧会话的 meta.json 没有这个键，解码为 0（那时没有这项检查）。
    public var min_flash_ratio: Double
    /// 拿得稳：相机平移速度低于 stable_mm_s 毫米每秒、转动低于 stable_deg_s 度每秒，连续 stable_frames 帧。
    /// 速度按当前帧与约 speed_span_s 秒之前的那一帧之差算，减少 ARKit 位姿逐帧抖动的影响。
    public var stable_mm_s: Double
    public var stable_deg_s: Double
    public var stable_frames: Int
    public var speed_span_s: Double
    /// 明暗格子的定义。
    public var cells: TorchCellsSpec

    public static let allowedPeriods = [1, 2, 3]
    public static let burstRange = 2...8
    public static let delayRange = 0...8
    public static let flashRatioRange = 0.0...5.0

    public init(mode: String = TorchStrobeSpec.modePose, period_frames: Int = 2, level: Double = 1.0, warmup_s: Double = 2.0,
                lead_frames: Int = 1, lock_camera: Bool = true, marker_frames: Int = 10,
                burst_frames: Int = 4, assumed_delay_frames: Int = 2, cooldown_s: Double = 1.0, max_triggers_per_cell: Int = 3,
                min_pairs_per_cell: Int = 1, min_flash_ratio: Double = 0.03,
                stable_mm_s: Double = 20, stable_deg_s: Double = 10, stable_frames: Int = 5,
                speed_span_s: Double = 0.1, cells: TorchCellsSpec = TorchCellsSpec()) {
        self.mode = mode == TorchStrobeSpec.modePeriodic ? TorchStrobeSpec.modePeriodic : TorchStrobeSpec.modePose
        self.period_frames = TorchStrobeSpec.allowedPeriods.contains(period_frames) ? period_frames : 2
        self.level = min(1.0, max(0.05, level))
        self.warmup_s = max(0, warmup_s)
        self.lead_frames = max(0, lead_frames)
        self.lock_camera = lock_camera
        self.marker_frames = self.mode == TorchStrobeSpec.modePose ? 0 : max(0, marker_frames)
        self.burst_frames = min(TorchStrobeSpec.burstRange.upperBound, max(TorchStrobeSpec.burstRange.lowerBound, burst_frames))
        self.assumed_delay_frames = min(TorchStrobeSpec.delayRange.upperBound, max(TorchStrobeSpec.delayRange.lowerBound, assumed_delay_frames))
        self.cooldown_s = max(0, cooldown_s)
        self.max_triggers_per_cell = max(1, max_triggers_per_cell)
        self.min_pairs_per_cell = max(1, min_pairs_per_cell)
        // 只用于按位姿触发；固定周期不写出这个键，取 0
        self.min_flash_ratio = self.mode == TorchStrobeSpec.modePose && min_flash_ratio.isFinite
            ? min(TorchStrobeSpec.flashRatioRange.upperBound, max(TorchStrobeSpec.flashRatioRange.lowerBound, min_flash_ratio)) : 0
        self.stable_mm_s = max(0, stable_mm_s)
        self.stable_deg_s = max(0, stable_deg_s)
        self.stable_frames = max(1, stable_frames)
        self.speed_span_s = max(0.02, speed_span_s)
        self.cells = cells
    }

    public var isPose: Bool { mode == TorchStrobeSpec.modePose }

    enum CodingKeys: String, CodingKey {
        case mode, period_frames, level, warmup_s, lead_frames, lock_camera, marker_frames
        case burst_frames, assumed_delay_frames, cooldown_s, max_triggers_per_cell, min_pairs_per_cell, min_flash_ratio
        case stable_mm_s, stable_deg_s, stable_frames, speed_span_s, cells
    }

    /// 解码宽松：缺的键取默认值；没有 mode 的（2026-10-03 之前）是固定周期，缺 marker_frames 当作不加标记段，
    /// 缺 min_flash_ratio（2026-10-05 之前）当作不检查亮度。
    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = TorchStrobeSpec()
        self.init(mode: try c.decodeIfPresent(String.self, forKey: .mode) ?? TorchStrobeSpec.modePeriodic,
                  period_frames: try c.decodeIfPresent(Int.self, forKey: .period_frames) ?? d.period_frames,
                  level: try c.decodeIfPresent(Double.self, forKey: .level) ?? d.level,
                  warmup_s: try c.decodeIfPresent(Double.self, forKey: .warmup_s) ?? d.warmup_s,
                  lead_frames: try c.decodeIfPresent(Int.self, forKey: .lead_frames) ?? d.lead_frames,
                  lock_camera: try c.decodeIfPresent(Bool.self, forKey: .lock_camera) ?? d.lock_camera,
                  marker_frames: try c.decodeIfPresent(Int.self, forKey: .marker_frames) ?? 0,
                  burst_frames: try c.decodeIfPresent(Int.self, forKey: .burst_frames) ?? d.burst_frames,
                  assumed_delay_frames: try c.decodeIfPresent(Int.self, forKey: .assumed_delay_frames) ?? d.assumed_delay_frames,
                  cooldown_s: try c.decodeIfPresent(Double.self, forKey: .cooldown_s) ?? d.cooldown_s,
                  max_triggers_per_cell: try c.decodeIfPresent(Int.self, forKey: .max_triggers_per_cell) ?? d.max_triggers_per_cell,
                  min_pairs_per_cell: try c.decodeIfPresent(Int.self, forKey: .min_pairs_per_cell) ?? d.min_pairs_per_cell,
                  min_flash_ratio: try c.decodeIfPresent(Double.self, forKey: .min_flash_ratio) ?? 0,
                  stable_mm_s: try c.decodeIfPresent(Double.self, forKey: .stable_mm_s) ?? d.stable_mm_s,
                  stable_deg_s: try c.decodeIfPresent(Double.self, forKey: .stable_deg_s) ?? d.stable_deg_s,
                  stable_frames: try c.decodeIfPresent(Int.self, forKey: .stable_frames) ?? d.stable_frames,
                  speed_span_s: try c.decodeIfPresent(Double.self, forKey: .speed_span_s) ?? d.speed_span_s,
                  cells: try c.decodeIfPresent(TorchCellsSpec.self, forKey: .cells) ?? d.cells)
    }

    /// 固定周期只写原来的六个键加 mode；按位姿触发写触发用的参数与格子定义，不写 period_frames。
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(mode, forKey: .mode)
        if !isPose { try c.encode(period_frames, forKey: .period_frames) }
        try c.encode(level, forKey: .level)
        try c.encode(warmup_s, forKey: .warmup_s)
        try c.encode(lead_frames, forKey: .lead_frames)
        try c.encode(lock_camera, forKey: .lock_camera)
        try c.encode(marker_frames, forKey: .marker_frames)
        guard isPose else { return }
        try c.encode(burst_frames, forKey: .burst_frames)
        try c.encode(assumed_delay_frames, forKey: .assumed_delay_frames)
        try c.encode(cooldown_s, forKey: .cooldown_s)
        try c.encode(max_triggers_per_cell, forKey: .max_triggers_per_cell)
        try c.encode(min_pairs_per_cell, forKey: .min_pairs_per_cell)
        try c.encode(min_flash_ratio, forKey: .min_flash_ratio)
        try c.encode(stable_mm_s, forKey: .stable_mm_s)
        try c.encode(stable_deg_s, forKey: .stable_deg_s)
        try c.encode(stable_frames, forKey: .stable_frames)
        try c.encode(speed_span_s, forKey: .speed_span_s)
        try c.encode(cells, forKey: .cells)
    }

    /// 写进 events.jsonl 的 session_start 里的 torch_strobe（与 meta.json 里的相同）。
    public var eventDetail: [String: Any] {
        guard let data = try? JSONEncoder().encode(self),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return ["mode": mode] }
        return obj
    }

    /// 固定周期：交替开始后的第 k 帧（从 0 起）按计划应处于的状态：先是起始标记段（开 marker_frames 帧、关 marker_frames 帧），
    /// 之后前 period_frames 帧开、后 period_frames 帧关，依此循环。
    public func targetOn(frame k: Int) -> Bool {
        guard k >= 0 else { return false }
        if k < marker_frames { return true }
        if k < 2 * marker_frames { return false }
        return ((k - 2 * marker_frames) / max(1, period_frames)) % 2 == 0
    }

    /// 两端界面上显示的一行说明。
    public var summary: String {
        if isPose {
            let check = min_flash_ratio > 0 ? String(format: "桨框亮度至少升 %g%% 才算一对", min_flash_ratio * 100) : "不检查亮度"
            return String(format: "闪光灯按位置触发：明暗格 %d 格，每格要 %d 对（%@）；到了缺的格子、拿稳时开 %d 帧后关，冷却 %.0f 秒，同一格最多 %d 次；亮度 %.2f；追踪正常 %.0f 秒后锁定曝光",
                          cells.cellCount, min_pairs_per_cell, check, burst_frames, cooldown_s, max_triggers_per_cell, level, warmup_s)
        }
        return String(format: "闪光灯固定周期交替（诊断）：每 %d 帧切换一次，亮度 %.2f，追踪正常 %.0f 秒后开始并锁定曝光，开头先开、关各 %d 帧作标记",
                      period_frames, level, warmup_s, marker_frames)
    }
}

/// 明暗格子（2026-10-03，Andy 定；2026-10-05 低圈、中圈改为 12 个方位）：朝上那一面的三个仰角环，与覆盖图的低、中、高圈相同
/// （CoverageGrid.bands 前三个，不含平视圈），各环按方位分 ring_sectors[环] 格。方位、仰角按 PropLocation.viewAngles：
/// 方位从桨的展向起算，操作者面对桨时右手方向为正；仰角按手机定的桨心算。
/// 格子编号按环累加：环 r 的第一格编号 = 前面各环格数之和，再加扇区；环 0 是低圈、1 中圈、2 高圈；
/// 扇区 = ⌊方位（0 到 360°）/（360° / 这一环的格数）⌋。默认 12、12、8：低圈 0–11、中圈 12–23、高圈 24–31。
/// meta.json 里写 ring_sectors（各环格数的数组）；2026-10-05 之前写的是 sectors（一个整数，各环相同），解码时照样读，编号即环 × sectors + 扇区。
public struct TorchCellsSpec: Codable, Equatable {
    /// 各环的仰角范围（度，[下限, 上限)；最后一环包含上限）。
    public var elevation_deg: [[Double]]
    public var ring_names: [String]
    /// 各环的方位格数，个数与 elevation_deg 相同。
    public var ring_sectors: [Int]

    public static let defaultRingSectors = [12, 12, 8]

    public init(elevation_deg: [[Double]] = [[12, 35], [35, 58], [58, 90]], ring_names: [String] = ["低圈", "中圈", "高圈"],
                ring_sectors: [Int] = TorchCellsSpec.defaultRingSectors) {
        self.elevation_deg = elevation_deg
        self.ring_names = ring_names
        self.ring_sectors = TorchCellsSpec.normalised(ring_sectors, rings: elevation_deg.count)
    }

    /// 各环格数相同（2026-10-05 之前的定义）。
    public init(elevation_deg: [[Double]] = [[12, 35], [35, 58], [58, 90]], ring_names: [String] = ["低圈", "中圈", "高圈"],
                uniformSectors: Int) {
        self.init(elevation_deg: elevation_deg, ring_names: ring_names,
                  ring_sectors: [Int](repeating: uniformSectors, count: elevation_deg.count))
    }

    /// 个数补齐到环数（缺的按最后一个补，没有时按 8），每环至少 1 格。
    static func normalised(_ s: [Int], rings: Int) -> [Int] {
        var out = Array(s.prefix(rings)).map { max(1, $0) }
        while out.count < rings { out.append(out.last ?? 8) }
        return out
    }

    enum CodingKeys: String, CodingKey { case elevation_deg, ring_names, ring_sectors, sectors }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        let d = TorchCellsSpec()
        let elev = try c.decodeIfPresent([[Double]].self, forKey: .elevation_deg) ?? d.elevation_deg
        let names = try c.decodeIfPresent([String].self, forKey: .ring_names) ?? d.ring_names
        if let rs = try c.decodeIfPresent([Int].self, forKey: .ring_sectors) {
            self.init(elevation_deg: elev, ring_names: names, ring_sectors: rs)
        } else if let n = try c.decodeIfPresent(Int.self, forKey: .sectors) {
            self.init(elevation_deg: elev, ring_names: names, uniformSectors: n)
        } else {
            self.init(elevation_deg: elev, ring_names: names, ring_sectors: d.ring_sectors)
        }
    }

    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(elevation_deg, forKey: .elevation_deg)
        try c.encode(ring_names, forKey: .ring_names)
        try c.encode(ring_sectors, forKey: .ring_sectors)
    }

    public var rings: Int { elevation_deg.count }
    public var cellCount: Int { ring_sectors.reduce(0, +) }
    /// 环 r 的第一格的编号。
    public func firstCell(ring r: Int) -> Int { ring_sectors.prefix(max(0, r)).reduce(0, +) }
    public func sectors(ring r: Int) -> Int { r >= 0 && r < ring_sectors.count ? ring_sectors[r] : 1 }
    public func sectorDeg(ring r: Int) -> Double { 360 / Double(sectors(ring: r)) }

    /// 方位、仰角（度）落在哪一格；不在任何一环里时为 nil。
    public func cell(az: Double, el: Double) -> Int? {
        guard let r = ring(el: el) else { return nil }
        var a = az.truncatingRemainder(dividingBy: 360)
        if a < 0 { a += 360 }
        let n = sectors(ring: r)
        return firstCell(ring: r) + min(n - 1, Int(a / sectorDeg(ring: r)))
    }

    public func ring(el: Double) -> Int? {
        for (i, b) in elevation_deg.enumerated() where b.count == 2 {
            if el >= b[0] && (el < b[1] || (i == elevation_deg.count - 1 && el <= b[1])) { return i }
        }
        return nil
    }

    public func ring(ofCell c: Int) -> Int {
        var start = 0
        for (r, n) in ring_sectors.enumerated() {
            if c < start + n { return r }
            start += n
        }
        return max(0, ring_sectors.count - 1)
    }
    public func sector(ofCell c: Int) -> Int { c - firstCell(ring: ring(ofCell: c)) }

    /// “中圈 方位 90°–120°”
    public func name(_ c: Int) -> String {
        let r = ring(ofCell: c), s = sector(ofCell: c), w = sectorDeg(ring: r)
        let rn = r < ring_names.count ? ring_names[r] : "第 \(r) 环"
        return "\(rn) 方位 \(Int((Double(s) * w).rounded()))°–\(Int((Double(s + 1) * w).rounded()))°"
    }
}

/// 位姿来源。rawValue 即 meta.json 的 pose_source 字段。
/// 空串 = 未记录：桌面模式沿用 ARKit 位姿，支架模式照旧用底板上的打印板（2026-09-23 之前的会话都没有这个键）。
/// "board" = 桌面上有 iPad 显示的标记板，Mac 端流水线（reconstruct.py）据此改用标记板位姿。
public enum PoseSource: String, CaseIterable, Identifiable, Codable {
    case board
    public var id: String { rawValue }
}

/// 采集路别。rawValue 即 meta.json 的 route 字段。
public enum CaptureRoute: String, CaseIterable, Identifiable, Codable {
    case rear
    case front
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .rear: return "后置路（LiDAR）"
        case .front: return "前置路（TrueDepth）"
        }
    }
}

/// 桨面处理。rawValue 即 meta.json 的 surface_prep 字段；旧会话没有这个键，解码为空串（未记录）。
/// 用途：同一支桨画网格与不画网格、不同重建方法的结果要能分开比较。
public enum SurfacePrep: String, CaseIterable, Identifiable, Codable {
    case none
    case marker_grid
    case spray
    case other
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .none: return "不处理"
        case .marker_grid: return "马克笔画网格"
        case .spray: return "显像喷剂"
        case .other: return "其他（写在备注里）"
        }
    }
    /// meta.json 里的字符串 → 显示文字；空串或未知值原样说明。
    public static func displayName(forRaw raw: String) -> String {
        if raw.isEmpty { return "未记录" }
        return SurfacePrep(rawValue: raw)?.displayName ?? raw
    }
}

/// 摆放方式。rawValue 即 meta.json 的 setup 字段；旧会话没有这个键，解码为空串，Mac 端流水线按画面里有没有标记板自行判断。
public enum CaptureSetup: String, CaseIterable, Identifiable, Codable {
    case tabletop
    case stand
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        // 2026-10-03 Andy 定：新建会话页不再有“摆放方式”一项，新会话一律写 tabletop；stand 只为解码旧会话保留。
        // 起因：Andy 用 iPad 标记板、桨垫在笔帽上采集时，看到“支架加标记板”里的“标记板”选了它，整场找不到桨。
        case .tabletop: return "平放桌面（含垫高）"
        case .stand: return "早期专用支架（底板印刷板，已停用）"
        }
    }
}

/// 桨下面有没有垫东西（2026-10-03 Andy 定）。rawValue 即 meta.json 的 support 字段；旧会话没有这个键，解码为空串。
/// 高度仍由程序自己量（手机端三视角定位、流水线掩码法），这个字段只告诉流水线“一定贴着桌面”时不去求高度（`--on-table`），
/// 以及记录采集条件。
public enum PropSupport: String, CaseIterable, Identifiable, Codable {
    /// 桨直接放在桌面（或 iPad 板）上
    case table
    /// 用笔帽、瓶子等细长物体把桨毂垫高，桨叶悬空
    case slender
    public var id: String { rawValue }
    public var displayName: String {
        switch self {
        case .table: return "不垫高，直接放在桌面上"
        case .slender: return "用细长物体垫高（笔帽、瓶子）"
        }
    }
    public static func displayName(forRaw raw: String) -> String {
        PropSupport(rawValue: raw)?.displayName ?? (raw.isEmpty ? "未记录" : raw)
    }
}

/// meta.json 的 board_gate（2026-11-20，Andy 定：手机采集时“这一帧能不能计入覆盖”与流水线“这一帧位姿合格”用同一套规则）。
/// 板模式的新会话写 BoardGateSpec.v1；流水线（pipeline/propscan/board_gate.py）见到 name 为 board_gate_v1 就按同一规则判定，
/// 没有这个键的旧会话仍按原来的自适应规则。这里是 Swift 端常数的唯一出处（BoardGate.swift 与 GuideLogic 都引用它）；
/// 改常数要与 board_gate.py 一起改并换一个规则名，pipeline/tools/check_board_gate_consistency.py 读两份源码核对。
public struct BoardGateSpec: Codable, Equatable {
    public var name: String
    public var downscale: Int
    public var small_subpix_win: Int
    public var full_subpix_win: Int
    public var subpix_max_iter: Int
    public var subpix_eps: Double
    public var inset_mm: Double
    public var max_rms_px: Double
    public var min_markers: Int

    public static let v1 = BoardGateSpec(name: "board_gate_v1", downscale: 4, small_subpix_win: 3, full_subpix_win: 5,
                                         subpix_max_iter: 30, subpix_eps: 0.1, inset_mm: 0.22, max_rms_px: 4.0, min_markers: 4)
}

/// FEATURES.md §3 meta.json。键名逐字对应。编码时写出下面 CodingKeys 列出的全部键（含 2026-09-23 加的 pose_source；
/// 2026-09-28 加的 torch_strobe 只在开了闪光灯交替时写出，2026-11-20 加的 board_gate 只在板模式写出），
/// board 里的 margin_mm 与 name 只在有值时写出（见 BoardSpec）。
/// 解码宽松：缺少的字符串键取空串、board 取默认值，这样 Mac 端也能读不齐全的 meta.json 和旧会话。
public struct SessionMeta: Codable, Equatable {
    public var session_id: String
    public var prop_model: String
    public var route: String            // "rear" 或 "front"
    public var device: String
    public var os_version: String
    public var created_utc: String
    public var depth_format: String
    public var board: BoardSpec
    public var notes: String
    public var surface_prep: String     // SurfacePrep 的 rawValue；空串 = 未记录
    public var setup: String            // CaptureSetup 的 rawValue；空串 = 未记录
    public var pose_source: String      // PoseSource 的 rawValue；空串 = 未记录（桌面模式沿用 ARKit 位姿）
    public var support: String          // PropSupport 的 rawValue；空串 = 未记录（2026-10-03 加；空串时不写这个键）
    public var torch_strobe: TorchStrobeSpec?   // 闪光灯交替；nil = 没开（不写这个键）
    public var board_gate: BoardGateSpec?       // 板位姿判定规则（2026-11-20 加）；nil = 旧会话或不用板（不写这个键）

    public static let depthFormat = "float32_le_meters"

    public init(session_id: String, prop_model: String, route: String, device: String, os_version: String,
                created_utc: String, depth_format: String = SessionMeta.depthFormat,
                board: BoardSpec = .featuresDefault, notes: String, surface_prep: String = "",
                setup: String = "", pose_source: String = "", support: String = "", torch_strobe: TorchStrobeSpec? = nil,
                board_gate: BoardGateSpec? = nil) {
        self.session_id = session_id
        self.prop_model = prop_model
        self.route = route
        self.device = device
        self.os_version = os_version
        self.created_utc = created_utc
        self.depth_format = depth_format
        self.board = board
        self.notes = notes
        self.surface_prep = surface_prep
        self.setup = setup
        self.pose_source = pose_source
        self.support = support
        self.torch_strobe = torch_strobe
        self.board_gate = board_gate
    }

    enum CodingKeys: String, CodingKey {
        case session_id, prop_model, route, device, os_version, created_utc, depth_format, board, notes
        case surface_prep, setup, pose_source, support, torch_strobe, board_gate
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        session_id = try c.decodeIfPresent(String.self, forKey: .session_id) ?? ""
        prop_model = try c.decodeIfPresent(String.self, forKey: .prop_model) ?? ""
        route = try c.decodeIfPresent(String.self, forKey: .route) ?? ""
        device = try c.decodeIfPresent(String.self, forKey: .device) ?? ""
        os_version = try c.decodeIfPresent(String.self, forKey: .os_version) ?? ""
        created_utc = try c.decodeIfPresent(String.self, forKey: .created_utc) ?? ""
        depth_format = try c.decodeIfPresent(String.self, forKey: .depth_format) ?? SessionMeta.depthFormat
        board = try c.decodeIfPresent(BoardSpec.self, forKey: .board) ?? .featuresDefault
        notes = try c.decodeIfPresent(String.self, forKey: .notes) ?? ""
        surface_prep = try c.decodeIfPresent(String.self, forKey: .surface_prep) ?? ""
        setup = try c.decodeIfPresent(String.self, forKey: .setup) ?? ""
        pose_source = try c.decodeIfPresent(String.self, forKey: .pose_source) ?? ""
        support = try c.decodeIfPresent(String.self, forKey: .support) ?? ""
        torch_strobe = try c.decodeIfPresent(TorchStrobeSpec.self, forKey: .torch_strobe)
        board_gate = try c.decodeIfPresent(BoardGateSpec.self, forKey: .board_gate)
    }

    /// 编码：torch_strobe 只在开了闪光灯交替时写出，support 只在记了垫高方式时写出，其余键与之前相同。
    public func encode(to encoder: Encoder) throws {
        var c = encoder.container(keyedBy: CodingKeys.self)
        try c.encode(session_id, forKey: .session_id)
        try c.encode(prop_model, forKey: .prop_model)
        try c.encode(route, forKey: .route)
        try c.encode(device, forKey: .device)
        try c.encode(os_version, forKey: .os_version)
        try c.encode(created_utc, forKey: .created_utc)
        try c.encode(depth_format, forKey: .depth_format)
        try c.encode(board, forKey: .board)
        try c.encode(notes, forKey: .notes)
        try c.encode(surface_prep, forKey: .surface_prep)
        try c.encode(setup, forKey: .setup)
        try c.encode(pose_source, forKey: .pose_source)
        if !support.isEmpty { try c.encode(support, forKey: .support) }
        try c.encodeIfPresent(torch_strobe, forKey: .torch_strobe)
        try c.encodeIfPresent(board_gate, forKey: .board_gate)
    }

    public var captureRoute: CaptureRoute? { CaptureRoute(rawValue: route) }

    // MARK: 生成

    /// 新会话的 meta。session_id = 本地时间 yyyyMMdd_HHmmss + 路别 + 型号（非字母数字替换为下划线）。
    /// poseSource 为 nil 时 pose_source 写空串、board 写默认板（与 2026-09-23 之前相同）；
    /// 为 .board 时 board 写 iPad 显示的板（BoardSpec.ipad13），board_gate 写 BoardGateSpec.v1（2026-11-20）。
    public static func make(propModel: String, route: CaptureRoute, notes: String,
                            device: String, osVersion: String, surfacePrep: SurfacePrep = .none,
                            setup: CaptureSetup = .tabletop, poseSource: PoseSource? = nil,
                            support: PropSupport? = nil,
                            torchStrobe: TorchStrobeSpec? = nil, date: Date = Date()) -> SessionMeta {
        SessionMeta(
            session_id: sessionID(propModel: propModel, route: route, date: date),
            prop_model: propModel,
            route: route.rawValue,
            device: device,
            os_version: osVersion,
            created_utc: utcString(date),
            board: poseSource == .board ? .ipad13 : .featuresDefault,
            notes: notes,
            surface_prep: surfacePrep.rawValue,
            setup: setup.rawValue,
            pose_source: poseSource?.rawValue ?? "",
            support: support?.rawValue ?? "",
            torch_strobe: torchStrobe,
            board_gate: poseSource == .board && setup == .tabletop ? .v1 : nil
        )
    }

    public static func sessionID(propModel: String, route: CaptureRoute, date: Date) -> String {
        let modelPart = propModel.replacingOccurrences(of: "[^A-Za-z0-9._-]+", with: "_", options: .regularExpression)
        return "\(localStamp(date))_\(route.rawValue)_\(modelPart.isEmpty ? "prop" : modelPart)"
    }

    /// 没有 session_start 就来帧时，Mac 端用这个名字建会话：unnamed_yyyyMMdd_HHmmss。
    public static func autoName(date: Date = Date()) -> String {
        "unnamed_" + localStamp(date)
    }

    /// 只知道文件夹名时的占位 meta（meta.json 缺失或无法解析）。
    public static func placeholder(sessionID: String, route: String = "", notes: String = "",
                                   date: Date = Date()) -> SessionMeta {
        SessionMeta(session_id: sessionID, prop_model: "", route: route, device: "", os_version: "",
                    created_utc: utcString(date), notes: notes)
    }

    public static func utcString(_ date: Date) -> String {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        iso.timeZone = TimeZone(identifier: "UTC")
        return iso.string(from: date)
    }

    static func localStamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyyMMdd_HHmmss"
        f.timeZone = TimeZone.current
        f.locale = Locale(identifier: "en_US_POSIX")
        return f.string(from: date)
    }
}
