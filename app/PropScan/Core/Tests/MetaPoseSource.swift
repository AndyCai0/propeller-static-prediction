// meta.json 的 pose_source 与 board.margin_mm / board.name 编解码自测（2026-09-23）：只依赖 Foundation。
// 运行：app/PropScan/Core/Tests/run_meta_check.sh [写出样本 meta.json 的目录]
// 检查项：
//   1. 旧会话的 meta.json（没有 pose_source，board 没有 margin_mm 与 name）解码后 pose_source 为空串、margin_mm 为 0、name 为空串
//   2. 旧 meta 再编码：写出 pose_source 空串；board 只有原来的六个键，与加字段之前的写法相同
//   3. 勾选“桌面上有 iPad 显示的标记板”的新会话：编码后 pose_source 为 "board"，board 为 8×6、22 mm、间距 6 mm、白边 6 mm、name 为 ipad13_8x6_22mm
//   4. 不勾选的新会话：pose_source 为空串，board 为默认板（6×4、20 mm、间距 5 mm），不写 margin_mm 与 name
//   5. 两种新会话都能编码 → 解码 → 相等，再编码逐字节相同
//   6. 闪光灯交替（2026-09-28）：没开时不写 torch_strobe 键；开了时写出周期、亮度等，解码后相等；旧 meta 解码为 nil；
//      每 1、2、3 帧切换时的目标状态序列
//   7. 按位姿触发（2026-10-03）：默认方式；mode、burst_frames、assumed_delay_frames、cooldown_s、稳定阈值与 cells 定义的写出与往返；
//      参数限幅；9-28 版没有 mode 的解码为固定周期；session_start 事件的 torch_strobe；明暗格编号与名称
//   8. 垫高方式 support（2026-10-03）：选了时写 "table" 或 "slender"，没选时不写这个键；旧 meta 解码为空串、再编码不写；往返相等
// 给了目录时把第 3 条的 meta.json 写到 <目录>/board/meta.json、第 4 条写到 <目录>/arkit/meta.json，供流水线入口核对。
import Foundation

var failures = 0
func check(_ cond: Bool, _ what: String) {
    print((cond ? "PASS  " : "FAIL  ") + what)
    if !cond { failures += 1 }
}

func object(_ data: Data) -> [String: Any] {
    (try? JSONSerialization.jsonObject(with: data)) as? [String: Any] ?? [:]
}

@main
struct MetaPoseSourceCheck {
  static func main() {
    // 2026-09-22 以前 iPhone 端写出的 meta.json（键与当时的 SessionMeta 编码一致）
    let old = """
    {
      "board" : { "cols" : 6, "dict" : "DICT_4X4_50", "gap_mm" : 5, "marker_mm" : 20, "rows" : 4, "type" : "aruco_grid" },
      "created_utc" : "2026-09-22T05:00:00.000Z", "depth_format" : "float32_le_meters", "device" : "iPhone18,2",
      "notes" : "", "os_version" : "iOS 27.0", "prop_model" : "APC 11x5 Sport", "route" : "rear",
      "session_id" : "20260922_150000_rear_APC_11x5_Sport", "setup" : "tabletop", "surface_prep" : "none"
    }
    """.data(using: .utf8)!
    guard let m0 = try? JSONCoding.decoder.decode(SessionMeta.self, from: old) else {
        print("FAIL  旧 meta.json 解码失败"); exit(1)
    }
    check(m0.pose_source == "", "旧 meta 解码：pose_source 为空串")
    check(m0.board.margin_mm == 0 && m0.board.name == "", "旧 meta 解码：board.margin_mm = 0，board.name 为空串")
    check(m0.board == .featuresDefault, "旧 meta 解码：board 等于默认板")
    let e0 = try! JSONCoding.metaEncoder.encode(m0)
    let o0 = object(e0)
    check(o0["pose_source"] as? String == "", "旧 meta 再编码：写出 pose_source 空串")
    let b0 = o0["board"] as? [String: Any] ?? [:]
    check(Set(b0.keys) == ["type", "dict", "marker_mm", "gap_mm", "cols", "rows"], "旧 meta 再编码：board 只有原来的六个键")
    let oldBoard = object(old)["board"] as? NSDictionary
    check(oldBoard == (b0 as NSDictionary), "旧 meta 再编码：board 的值与原文件相同")

    let date = Date(timeIntervalSince1970: 1_790_000_000)
    let mb = SessionMeta.make(propModel: "APC 11x5 Sport", route: .rear, notes: "iPad 标记板", device: "iPhone18,2",
                              osVersion: "iOS 27.0", setup: .tabletop, poseSource: .board, date: date)
    let eb = try! JSONCoding.metaEncoder.encode(mb)
    let ob = object(eb)
    let bb = ob["board"] as? [String: Any] ?? [:]
    check(ob["pose_source"] as? String == "board", "有标记板的新会话：pose_source = \"board\"")
    check(ob["setup"] as? String == "tabletop", "有标记板的新会话：setup = \"tabletop\"")
    check(bb["name"] as? String == "ipad13_8x6_22mm", "有标记板的新会话：board.name = ipad13_8x6_22mm")
    check(bb["cols"] as? Int == 8 && bb["rows"] as? Int == 6 && bb["marker_mm"] as? Double == 22
          && bb["gap_mm"] as? Double == 6 && bb["margin_mm"] as? Double == 6 && bb["dict"] as? String == "DICT_4X4_50"
          && bb["type"] as? String == "aruco_grid",
          "有标记板的新会话：board = aruco_grid DICT_4X4_50 8×6 22 mm 间距 6 mm 白边 6 mm")

    let ma = SessionMeta.make(propModel: "APC 11x5 Sport", route: .rear, notes: "", device: "iPhone18,2",
                              osVersion: "iOS 27.0", setup: .tabletop, date: date)
    let ea = try! JSONCoding.metaEncoder.encode(ma)
    let oa = object(ea)
    let ba = oa["board"] as? [String: Any] ?? [:]
    check(oa["pose_source"] as? String == "", "没有标记板的新会话：pose_source 为空串")
    check(ma.board == .featuresDefault && Set(ba.keys) == ["type", "dict", "marker_mm", "gap_mm", "cols", "rows"],
          "没有标记板的新会话：board 为默认板，不写 margin_mm 与 name")

    for (label, m, e) in [("有标记板", mb, eb), ("没有标记板", ma, ea)] {
        let back = try? JSONCoding.decoder.decode(SessionMeta.self, from: e)
        check(back == m, "\(label)：编码 → 解码后相等")
        if let back { check((try? JSONCoding.metaEncoder.encode(back)) == e, "\(label)：再编码逐字节相同") }
    }

    // 8. 垫高方式 support（2026-10-03）
    check(m0.support == "" && o0["support"] == nil, "旧 meta：support 解码为空串，再编码不写这个键")
    check(ob["support"] == nil && oa["support"] == nil, "没选垫高方式的新会话不写 support 键")
    let ms = SessionMeta.make(propModel: "APC 11x8E", route: .rear, notes: "", device: "iPhone18,2",
                              osVersion: "iOS 27.0", setup: .tabletop, poseSource: .board, support: .slender, date: date)
    let es = try! JSONCoding.metaEncoder.encode(ms)
    let os_ = object(es)
    check(os_["support"] as? String == "slender" && os_["setup"] as? String == "tabletop" && os_["pose_source"] as? String == "board",
          "垫高的新会话：support = \"slender\"，setup 仍为 tabletop，pose_source = board")
    let mTable = SessionMeta.make(propModel: "APC 11x8E", route: .rear, notes: "", device: "iPhone18,2",
                                  osVersion: "iOS 27.0", setup: .tabletop, support: .table, date: date)
    check(object(try! JSONCoding.metaEncoder.encode(mTable))["support"] as? String == "table", "不垫高的新会话：support = \"table\"")
    let backS = try? JSONCoding.decoder.decode(SessionMeta.self, from: es)
    check(backS == ms && backS?.support == "slender" && (try? JSONCoding.metaEncoder.encode(backS!)) == es,
          "垫高：编码 → 解码后相等，再编码逐字节相同")
    check(PropSupport.allCases.map(\.rawValue) == ["table", "slender"] && PropSupport.displayName(forRaw: "") == "未记录",
          "PropSupport 的 rawValue 为 table、slender；空串显示为未记录")

    // 6. 闪光灯交替
    check(m0.torch_strobe == nil && o0["torch_strobe"] == nil, "旧 meta：torch_strobe 解码为 nil，再编码不写这个键")
    check(oa["torch_strobe"] == nil && ob["torch_strobe"] == nil, "没开闪光灯交替的新会话不写 torch_strobe")
    let spec = TorchStrobeSpec(mode: TorchStrobeSpec.modePeriodic, period_frames: 2, level: 0.8)
    let mt = SessionMeta.make(propModel: "APC 11x5 Sport", route: .rear, notes: "iPad 标记板", device: "iPhone18,2",
                              osVersion: "iOS 27.0", setup: .tabletop, poseSource: .board, torchStrobe: spec, date: date)
    let et = try! JSONCoding.metaEncoder.encode(mt)
    let ot = object(et)
    let tt = ot["torch_strobe"] as? [String: Any] ?? [:]
    check(tt["period_frames"] as? Int == 2 && tt["level"] as? Double == 0.8 && tt["lead_frames"] as? Int == 1
          && tt["lock_camera"] as? Bool == true && tt["warmup_s"] as? Double == 2 && tt["marker_frames"] as? Int == 10
          && tt["mode"] as? String == "periodic"
          && Set(tt.keys) == ["mode", "period_frames", "level", "warmup_s", "lead_frames", "lock_camera", "marker_frames"],
          "固定周期：torch_strobe 写出 mode periodic、周期 2、亮度 0.8、提前 1 帧、锁定、等 2 秒、起始标记段 10 帧，没有按位姿触发的键")
    let bt = try? JSONCoding.decoder.decode(SessionMeta.self, from: et)
    check(bt == mt && bt?.torch_strobe == spec, "开了闪光灯交替：编码 → 解码后相等")
    var ostrip = ot; ostrip["torch_strobe"] = nil
    var obs = ob; obs["session_id"] = nil; ostrip["session_id"] = nil
    check(NSDictionary(dictionary: ostrip) == NSDictionary(dictionary: obs), "开了闪光灯交替：除 torch_strobe 外与没开时相同")
    func seq(_ p: Int, _ m: Int = 0, _ n: Int = 12) -> String {
        (0..<n).map { TorchStrobeSpec(mode: TorchStrobeSpec.modePeriodic, period_frames: p, marker_frames: m).targetOn(frame: $0) ? "1" : "0" }.joined()
    }
    check(seq(1) == "101010101010" && seq(2) == "110011001100" && seq(3) == "111000111000", "目标状态序列（不加标记段）：每 1、2、3 帧切换")
    check(seq(2, 3, 14) == "11100011001100", "目标状态序列：起始标记段开 3 关 3，之后每 2 帧切换")
    let noMarker = try? JSONCoding.decoder.decode(TorchStrobeSpec.self, from: Data(#"{"period_frames":1,"level":0.5}"#.utf8))
    check(noMarker?.marker_frames == 0 && noMarker?.period_frames == 1 && noMarker?.lead_frames == 1 && noMarker?.mode == "periodic",
          "torch_strobe 缺键时取默认值（缺 marker_frames 当作不加标记段，缺 mode 当作固定周期）")
    check(TorchStrobeSpec(period_frames: 5).period_frames == 2 && TorchStrobeSpec(level: 3).level == 1.0, "周期只取 1、2、3，亮度不超过 1")

    // 7. 按位姿触发（2026-10-03）
    let ps = TorchStrobeSpec()
    check(ps.isPose && ps.burst_frames == 4 && ps.assumed_delay_frames == 2 && ps.marker_frames == 0 && ps.cells.cellCount == 32
          && ps.min_flash_ratio == 0.03,
          "默认是按位姿触发：每次开 4 帧、假定延迟 2 帧、不加标记段、明暗格 32 格、桨框亮度至少升 3% 才算一对")
    let mp = SessionMeta.make(propModel: "APC 11x5 Sport", route: .rear, notes: "iPad 标记板", device: "iPhone18,2",
                              osVersion: "iOS 27.0", setup: .tabletop, poseSource: .board,
                              torchStrobe: TorchStrobeSpec(level: 0.9, burst_frames: 5, assumed_delay_frames: 3), date: date)
    let ep = try! JSONCoding.metaEncoder.encode(mp)
    let tp = object(ep)["torch_strobe"] as? [String: Any] ?? [:]
    let cells = tp["cells"] as? [String: Any] ?? [:]
    let elev = (cells["elevation_deg"] as? [[Double]]) ?? []
    check(tp["mode"] as? String == "pose" && tp["burst_frames"] as? Int == 5 && tp["assumed_delay_frames"] as? Int == 3
          && tp["level"] as? Double == 0.9 && tp["marker_frames"] as? Int == 0 && tp["period_frames"] == nil
          && tp["cooldown_s"] as? Double == 1 && tp["max_triggers_per_cell"] as? Int == 3 && tp["min_pairs_per_cell"] as? Int == 1
          && tp["stable_mm_s"] as? Double == 20 && tp["stable_deg_s"] as? Double == 10 && tp["stable_frames"] as? Int == 5
          && tp["speed_span_s"] as? Double == 0.1 && tp["lock_camera"] as? Bool == true && tp["min_flash_ratio"] as? Double == 0.03,
          "按位姿触发：torch_strobe 写出 mode pose、每次开 5 帧、假定延迟 3 帧、冷却 1 s、每格最多 3 次、每格 1 对、稳 20 mm/s 与 10°/s 连续 5 帧，不写 period_frames")
    check(elev == [[12, 35], [35, 58], [58, 90]] && cells["ring_sectors"] as? [Int] == [12, 12, 8] && cells["sectors"] == nil
          && (cells["ring_names"] as? [String]) == ["低圈", "中圈", "高圈"],
          "按位姿触发：cells 写出三环仰角 12–35°、35–58°、58–90° 与各环方位格数 ring_sectors [12, 12, 8]，不写旧的 sectors")
    let bp = try? JSONCoding.decoder.decode(SessionMeta.self, from: ep)
    check(bp == mp && (try? JSONCoding.metaEncoder.encode(bp!)) == ep, "按位姿触发：编码 → 解码后相等，再编码逐字节相同")
    check(TorchStrobeSpec(burst_frames: 1).burst_frames == 2 && TorchStrobeSpec(burst_frames: 20).burst_frames == 8
          && TorchStrobeSpec(assumed_delay_frames: -1).assumed_delay_frames == 0 && TorchStrobeSpec(assumed_delay_frames: 30).assumed_delay_frames == 8
          && TorchStrobeSpec(marker_frames: 10).marker_frames == 0,
          "按位姿触发：每次开的帧数限在 2 到 8、假定延迟限在 0 到 8，标记段固定为 0")
    // 2026-09-28 版写出的 torch_strobe（没有 mode）解码为固定周期，参数不变
    let v928 = try? JSONCoding.decoder.decode(TorchStrobeSpec.self, from: Data(
        #"{"period_frames":2,"level":1,"warmup_s":2,"lead_frames":1,"lock_camera":true,"marker_frames":10}"#.utf8))
    check(v928?.mode == "periodic" && v928?.period_frames == 2 && v928?.marker_frames == 10 && v928?.targetOn(frame: 9) == true
          && v928?.targetOn(frame: 10) == false, "2026-09-28 版的 torch_strobe 解码为固定周期，标记段 10 帧不变")
    // session_start 事件里的 torch_strobe 与 meta.json 相同（原来漏了 marker_frames）
    let evP = TorchStrobeSpec(mode: TorchStrobeSpec.modePeriodic).eventDetail, evQ = TorchStrobeSpec().eventDetail
    check(evP["marker_frames"] as? Int == 10 && evP["mode"] as? String == "periodic" && evQ["burst_frames"] as? Int == 4
          && evQ["cells"] != nil && evQ["assumed_delay_frames"] as? Int == 2,
          "session_start 事件的 torch_strobe：固定周期含 marker_frames，按位姿触发含 burst_frames、assumed_delay_frames、cells")
    // 2026-10-04 会话写出的 torch_strobe（cells 是 sectors: 8，没有 min_flash_ratio）：解码为每环 8 格、不检查亮度，再编码改写成 ring_sectors
    let v1004 = try? JSONCoding.decoder.decode(TorchStrobeSpec.self, from: Data(
        #"{"assumed_delay_frames":2,"burst_frames":4,"cells":{"elevation_deg":[[12,35],[35,58],[58,90]],"ring_names":["低圈","中圈","高圈"],"sectors":8},"cooldown_s":1,"lead_frames":1,"level":1,"lock_camera":true,"marker_frames":0,"max_triggers_per_cell":3,"min_pairs_per_cell":1,"mode":"pose","speed_span_s":0.1,"stable_deg_s":10,"stable_frames":5,"stable_mm_s":20,"warmup_s":2}"#.utf8))
    check(v1004?.isPose == true && v1004?.cells.ring_sectors == [8, 8, 8] && v1004?.cells.cellCount == 24 && v1004?.min_flash_ratio == 0
          && v1004?.cells.cell(az: 100, el: 70) == 18,
          "10-04 版的 torch_strobe（sectors: 8）解码为每环 8 格共 24 格、编号环 × 8 + 扇区，缺 min_flash_ratio 当作不检查亮度")
    // 格子编号：环 × 8 + 扇区，扇区按方位 0 到 360° 每 45° 一格（旧定义，各环 8 格）
    let cs = TorchCellsSpec(uniformSectors: 8)
    check(cs.cell(az: 10, el: 20) == 0 && cs.cell(az: -10, el: 40) == 15 && cs.cell(az: 100, el: 70) == 18
          && cs.cell(az: 180, el: 35) == 12 && cs.cell(az: 359.9, el: 58) == 23 && cs.cell(az: 0, el: 90) == 16
          && cs.cell(az: 0, el: 11.9) == nil && cs.cell(az: 0, el: -5) == nil,
          "明暗格编号：(10°, 20°)→0、(−10°, 40°)→15、(100°, 70°)→18、(180°, 35°)→12、(359.9°, 58°)→23、(0°, 90°)→16，仰角低于 12° 不在格子里")
    check(cs.name(18) == "高圈 方位 90°–135°" && cs.name(0) == "低圈 方位 0°–45°", "明暗格名称：\(cs.name(18))、\(cs.name(0))")

    if CommandLine.arguments.count > 1 {
        let dir = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        for (sub, data) in [("board", eb), ("arkit", ea)] {
            let d = dir.appendingPathComponent(sub, isDirectory: true)
            try? FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            try! data.write(to: d.appendingPathComponent("meta.json"))
        }
        print("样本 meta.json 写到 \(dir.path)/board 与 \(dir.path)/arkit")
    }
    print(failures == 0 ? "全部通过" : "\(failures) 项未通过")
    exit(failures == 0 ? 0 : 1)
  }
}
