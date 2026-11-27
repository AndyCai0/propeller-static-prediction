// 实时角度提示的回放检验：用录好的真实帧按时间顺序喂给 Core/Sources/CaptureGuide.swift，
// 并与 Python 流水线（pipeline/propscan/tabletop.py）在同一份数据上的结果比较。
// 回放数据由 pipeline/tools/dump_guide_testdata.py 导出。
// 运行：app/PropScan/Core/Tests/run_guide_replay.sh <回放数据目录>
// 检查项：
//   1. 饱和度公式与 OpenCV 的一致（第 0 帧逐格比较）
//   2. 桌面高度与流水线拟合的桌面平面在桨心处的高度相差不超过 5 mm
//   3. 桨的位置：中心相差不超过 15 mm，展向相差不超过 5°，半径相差不超过 10 mm
//   4. 用同一批帧统计的视角覆盖，各圈已覆盖的度数与流水线的统计相差不超过两格
//   5. 从型号读标称半径
//   6. 不需要数据的检查：相机模型的左右、分格、缺口范围、提示里的左右、位置更新后重算
// 另外按手机上的节奏回放一遍（每 0.25 秒找一次桨，位置固定后才开始统计覆盖），报告第几秒固定位置、结束时界面上会显示什么。
// 板模式（桌面上有 iPad 标记板，2026-09-23）：加 --board，按 GuideEngine 的节奏调用同一个 BoardGuide.step，
//   报告第几秒定位、板面高度、板中心、桨的高度与方向；--board-truth x,y,z 给出板中心的真值（ARKit 世界系，米，
//   可由 OpenCV 解 ArUco 板位姿求出）时核对板中心；--board-trace 把逐次结果与最后的框写成 JSON，画叠加图用
//   （每一次的步骤、提示、板外形、当时的框都在里面）。2026-09-23 晚加：报告找板失败的各种原因、板没有完整进画面时
//   在投影的板外形里分出的中线数、两侧视角、提示的变化；--expect-provisional-by 秒、--expect-settled-by 秒、
//   --max-centre-err-mm 毫米 作验收；--allow-provisional 时结束时仍是暂定位置不算失败（操作者没绕到桨的另一侧的会话）；
//   --expect-no-board 要求一次都没认成板。
//   不需要数据的板模式检查（boardLocatorChecks）每次都做。
import Foundation
import simd

var failures = 0
func check(_ cond: Bool, _ what: String) {
    print((cond ? "PASS  " : "FAIL  ") + what)
    if !cond { failures += 1 }
}

struct ReplayFrame {
    var t: Double
    var sourceIndex: Int
    var camera: GuideCamera
    var tracked: Bool
    var blurPx: Float?
    var gridW: Int
    var gridH: Int
    var depthW: Int
    var depthH: Int
}

func loadFrames(_ dir: URL) throws -> [ReplayFrame] {
    let arr = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("frames.json"))) as! [[String: Any]]
    return arr.map { f in
        let p = (f["pose"] as! [NSNumber]).map { $0.floatValue }
        let T = simd_float4x4(columns: (SIMD4(p[0], p[1], p[2], p[3]), SIMD4(p[4], p[5], p[6], p[7]),
                                        SIMD4(p[8], p[9], p[10], p[11]), SIMD4(p[12], p[13], p[14], p[15])))
        let K = (f["K"] as! [NSNumber]).map { $0.floatValue }
        let rgb = (f["rgb_size"] as! [NSNumber]).map { $0.intValue }
        let grid = (f["grid"] as! [NSNumber]).map { $0.intValue }
        let ds = (f["depth_size"] as! [NSNumber]).map { $0.intValue }
        return ReplayFrame(t: (f["t"] as! NSNumber).doubleValue, sourceIndex: (f["index"] as? NSNumber)?.intValue ?? -1,
                           camera: GuideCamera(transform: T, fx: K[0], fy: K[1], cx: K[2], cy: K[3], width: rgb[0], height: rgb[1]),
                           tracked: (f["tracked"] as! NSNumber).boolValue,
                           blurPx: (f["blur_px"] as? NSNumber)?.floatValue,
                           gridW: grid[0], gridH: grid[1], depthW: ds[0], depthH: ds[1])
    }
}

/// 位于 (az, el, 距离) 处、对着桨心的相机。ARKit 相机轴：+X 右，+Y 上，+Z 朝后；画面横向。
func lookAtCamera(_ loc: PropLocation, az: Float, el: Float, distance: Float) -> GuideCamera {
    let a = az * .pi / 180, e = el * .pi / 180
    let dir = cos(e) * cos(a) * loc.axis + cos(e) * sin(a) * loc.side + sin(e) * SIMD3<Float>(0, 1, 0)
    let pos = loc.centre + distance * dir
    let z = simd_normalize(pos - loc.centre)
    let x = simd_normalize(simd_cross(SIMD3<Float>(0, 1, 0), z))
    let y = simd_cross(z, x)
    let T = simd_float4x4(columns: (SIMD4(x, 0), SIMD4(y, 0), SIMD4(z, 0), SIMD4(pos, 1)))
    return GuideCamera(transform: T, fx: 2650, fy: 2650, cx: 1919.5, cy: 1079.5, width: 3840, height: 2160)
}

/// 不需要数据的检查：相机模型的左右、分格、缺口范围与提示里的左右。
func syntheticChecks() {
    let loc = PropLocation(centre: SIMD3<Float>(0.3, -0.2, 0.1), axis: simd_normalize(SIMD3<Float>(0.8, 0, -0.6)), radius: 0.1397, detections: 10)
    let cam = lookAtCamera(loc, az: 30, el: 45, distance: 0.45)
    let centreUV = cam.project(loc.centre)!
    check(abs(centreUV.u - cam.cx) < 0.5 && abs(centreUV.v - cam.cy) < 0.5, "对着桨心的相机把桨心投到画面中心")
    let back = cam.hitTable(u: centreUV.u, v: centreUV.v, tableY: loc.centre.y)!
    check(simd_length(back - loc.centre) < 1e-4, "画面中心的视线与桌面的交点回到桨心")
    let a = loc.viewAngles(from: cam.position)
    check(abs(a.az - 30) < 0.01 && abs(a.el - 45) < 0.01 && abs(a.distance - 0.45) < 1e-4, "方位角、仰角、距离与给定值一致")
    let rightNeighbour = lookAtCamera(loc, az: 50, el: 45, distance: 0.45).position
    check((cam.project(rightNeighbour)?.u ?? -1) > cam.cx, "方位角增大的方向在画面右侧，也就是操作者的右手边")

    var tracker = CoverageTracker()
    var az: Float = 0.5
    while az < 180 {
        let c = lookAtCamera(loc, az: az, el: 45, distance: 0.45)
        let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: 2)
        if v.qualifies { tracker.add(position: c.position, location: loc) }
        az += 1
    }
    check(tracker.grid.coveredDegrees(band: 1) == 180 && tracker.grid.coveredDegrees(band: 0) == 0 && tracker.grid.coveredDegrees(band: 2) == 0,
          "中圈绕半周：中圈已覆盖 \(tracker.grid.coveredDegrees(band: 1))°，另两圈为 0°")
    let miss = tracker.grid.missingRanges(band: 1)
    check(miss.count == 1 && miss[0].from == 180 && miss[0].to == 360, "中圈还缺的范围是 180°–360°")
    let nearEnd = GuideLogic.assess(camera: lookAtCamera(loc, az: 170, el: 45, distance: 0.45), location: loc, radius: loc.radius, blurPx: 2)
    let nearStart = GuideLogic.assess(camera: lookAtCamera(loc, az: 10, el: 45, distance: 0.45), location: loc, radius: loc.radius, blurPx: 2)
    let h1 = GuideLogic.hint(grid: tracker.grid, view: nearEnd), h2 = GuideLogic.hint(grid: tracker.grid, view: nearStart)
    check(h1.contains("右侧约 15°") && h2.contains("左侧约 15°"), "提示里的左右：「\(h1)」「\(h2)」")
    let far = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 45, distance: 0.6), location: loc, radius: loc.radius, blurPx: 2)
    let close = GuideLogic.assess(camera: lookAtCamera(loc, az: 0, el: 80, distance: 0.25), location: loc, radius: loc.radius, blurPx: 2)
    let fast = GuideLogic.assess(camera: cam, location: loc, radius: loc.radius, blurPx: 9)
    check(far.tooFar && !far.qualifies && !close.wholePropInFrame && !fast.qualifies && fast.wholePropInFrame,
          "太远、桨出画面、移动太快的画面不计入")
    // 运动模糊估计。绕着桨走、镜头一直对着桨心：桨心在画面里不动，按桨上三点算出来的模糊应远小于"平移加转动"的上限。
    let orbitA = lookAtCamera(loc, az: 30, el: 45, distance: 0.45), orbitB = lookAtCamera(loc, az: 31, el: 45, distance: 0.45)
    let atProp = GuideLogic.motionBlur(previous: orbitA, current: orbitB, dt: 1.0 / 30, exposure: 0.01, location: loc, radius: loc.radius) ?? -1
    let bound = GuideLogic.motionBlur(previous: orbitA, current: orbitB, dt: 1.0 / 30, exposure: 0.01, location: nil, radius: nil) ?? -1
    check(atProp >= 0 && atProp < 0.35 * bound, String(format: "绕桨走 1°：按桨上三点估计 %.1f 像素，上限估计 %.1f 像素", atProp, bound))
    // 相机只横着平移 3 mm、不转：桨心在画面里移动 fx × 3 mm / 距离，模糊是它乘以曝光时间与帧间隔之比。
    var slid = orbitA
    slid.transform.columns.3 += SIMD4(0.003 * simd_make_float3(orbitA.transform.columns.0), 0)
    let slide = GuideLogic.motionBlur(previous: orbitA, current: slid, dt: 1.0 / 30, exposure: 0.01, location: loc, radius: loc.radius) ?? -1
    let expect = Double(2650 * 0.003 / 0.45) * 0.01 * 30
    check(slide >= expect * 0.95 && slide <= expect * 1.4, String(format: "横移 3 mm：估计 %.2f 像素，桨心处应为 %.2f 像素（叶尖更近时略大）", slide, expect))
    // 桨顺着画面短边放不下时，提示转手机；顺着长边只是出了画面时，不提示转手机。
    let acrossShort = GuideLogic.assess(camera: lookAtCamera(loc, az: 0, el: 80, distance: 0.3), location: loc, radius: loc.radius, blurPx: 2)
    let alongLong = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 80, distance: 0.15), location: loc, radius: loc.radius, blurPx: 2)
    check(!acrossShort.wholePropInFrame && acrossShort.shouldRotatePhone && GuideLogic.hint(grid: tracker.grid, view: acrossShort).contains("转 90°")
          && !alongLong.wholePropInFrame && !alongLong.shouldRotatePhone && !GuideLogic.hint(grid: tracker.grid, view: alongLong).contains("转 90°"),
          "桨顺着画面短边放不下时提示把手机转 90°，顺着长边时不提示")
    // 竖着拿手机、退到整支桨放得进短边的距离：整支桨在画面里，但已经太远，提示转手机再靠近。
    let portraitFar = GuideLogic.assess(camera: lookAtCamera(loc, az: 0, el: 80, distance: 0.5), location: loc, radius: loc.radius, blurPx: 2)
    check(portraitFar.wholePropInFrame && portraitFar.tooFar && GuideLogic.hint(grid: tracker.grid, view: portraitFar).contains("转 90°"),
          "桨顺着短边、退到 0.5 m 才放得下：提示「\(GuideLogic.hint(grid: tracker.grid, view: portraitFar))」")
    // 位置更新后分格按新位置重算：展向转 30°，已覆盖的范围跟着平移 30°。
    var moved = loc
    let t: Float = 30 * .pi / 180
    moved.axis = cos(t) * loc.axis + sin(t) * loc.side
    tracker.relocate(moved)
    let miss2 = tracker.grid.missingRanges(band: 1)
    check(miss2.count == 1 && miss2[0].from == 150 && miss2[0].to == 330, "桨的展向更新 30° 后，还缺的范围变成 \(miss2.map { "\($0.from)°–\($0.to)°" }.joined())")
    propLineSaturationChecks()
}

/// 暖色灯光下找桨的中线（2026-10-10）：合成 320×180 的小图，板（白底、8×6 黑格）放在桌面上，一根灰色的桨斜穿过板、两端伸出板外。
/// 颜色取自真机画面：10-09 夜里暖光下桨叶 (117, 100, 48)（饱和度 149）、木桌面 (183, 123, 5)（251）；10-04 日光下桨叶 (133, 136, 104)（59）、
/// 米色桌面 (140, 132, 92)（86）。原上限 70 在暖光下把桨叶整体排除；放宽后按桌面饱和度的 0.7（175）再找，桌面（251）仍排除。
func propLineSaturationChecks() {
    let w = 320, h = 180
    let bx0 = 60, bx1 = 260, by0 = 15, by1 = 165
    let region: [SIMD2<Float>] = [SIMD2(Float(bx0), Float(by0)), SIMD2(Float(bx1), Float(by0)), SIMD2(Float(bx1), Float(by1)), SIMD2(Float(bx0), Float(by1))]
    let a = SIMD2<Float>(32, 100), b = SIMD2<Float>(288, 80)      // 桨的中线两端（小图像素），两端伸出板外 28 像素
    let lineDir = simd_normalize(b - a)
    func scene(prop: (Int, Int, Int), table: (Int, Int, Int)) -> [UInt8] {
        var rgb = [UInt8](repeating: 0, count: w * h * 3)
        for y in 0..<h {
            for x in 0..<w {
                var c = table
                if x >= bx0, x <= bx1, y >= by0, y <= by1 {
                    c = (240, 240, 240)
                    // 8×6 黑格，每格 12 像素、间距 24 像素
                    if x - bx0 >= 8, y - by0 >= 6 {
                        let gx = (x - bx0 - 8) / 24, gy = (y - by0 - 6) / 24
                        let ix = (x - bx0 - 8) % 24, iy = (y - by0 - 6) % 24
                        if gx < 8, gy < 6, ix < 12, iy < 12 { c = (30, 30, 30) }
                    }
                }
                let p = SIMD2<Float>(Float(x), Float(y))
                let t = max(0, min(simd_length(b - a), simd_dot(p - a, lineDir)))
                if simd_length(p - (a + t * lineDir)) <= 4 { c = prop }
                let k = 3 * (y * w + x)
                rgb[k] = UInt8(c.0); rgb[k + 1] = UInt8(c.1); rgb[k + 2] = UInt8(c.2)
            }
        }
        return rgb
    }
    let loc = PropLocation(centre: SIMD3<Float>(0, -0.25, 0), axis: SIMD3<Float>(1, 0, 0), radius: 0.1397, detections: 10)
    let cam = lookAtCamera(loc, az: 0, el: 89, distance: 0.45)
    var det = BoardDetector(board: .ipad13)
    func find(_ rgb: [UInt8]) -> PropLineSighting? {
        det.detectPropLine(rgb: rgb, luma: BoardDetector.luma(rgb, count: w * h), width: w, height: h, camera: cam, region: region)
    }
    func along(_ l: PropLineSighting?) -> Bool { l.map { abs(simd_dot($0.dir, lineDir)) > 0.995 && $0.lengthPx > 200 } ?? false }
    let warm = scene(prop: (117, 100, 48), table: (183, 123, 5))
    let day = scene(prop: (133, 136, 104), table: (140, 132, 92))
    let lWarm = find(warm), lDay = find(day)
    det.propSaturationOfTable = 0
    let lWarmOld = find(warm), lDayOld = find(day)
    let tableSat = Int(GuideColour.saturation(r: 183, g: 123, b: 5)), propSat = Int(GuideColour.saturation(r: 117, g: 100, b: 48))
    let expectedCap = Int(0.7 * Float(tableSat))
    check(along(lDay) && lDay?.satCap == 70 && along(lDayOld),
          "日光下的桨叶（饱和度 59）与米色桌面（86）：按原上限 70 分出中线，方向对；不放宽也一样")
    check(lWarmOld == nil && along(lWarm) && lWarm?.satCap == expectedCap,
          "暖光下的桨叶（饱和度 \(propSat)）与木桌面（\(tableSat)）：不放宽时分不出；放宽到桌面的 0.7（\(expectedCap)）后分出中线（记的上限 \(lWarm?.satCap ?? -1)），方向对、长 \(Int(lWarm?.lengthPx ?? 0)) 像素，桌面没有混进来")
    det.propSaturationOfTable = 0.7
    det.maxPropSaturationRelaxed = 120
    check(find(warm) == nil, "放宽上限封顶 120 时（低于桨叶的 149）仍分不出：封顶生效")
}

/// 测厚度的格子（ThicknessGrid，2026-09-28）：分格、按"离开再进入"数段、边界上来回不多算段、不计入的帧也能结束一段、
/// 提示与小窗文字、位置更新后重算、coverage.json 与状态的编码。构造的相机，不需要数据。
/// 四环都填满的分格（桨垫高），测厚度提示的检查用。
enum CoverageGridFull {
    static func raised() -> CoverageGrid {
        var g = CoverageGrid()
        g.raised = true
        for (b, band) in CoverageGrid.bands.enumerated() {
            for k in 0..<band.sectors {
                for _ in 0..<3 { g.add(az: (Float(k) + 0.5) * 360 / Float(band.sectors), el: Float(band.targetEl) + (b == 2 ? 5 : 0)) }
            }
        }
        return g
    }
}

func thicknessChecks() {
    // 2026-10-05 由四段（5°–33°，8 格）加到六段（5°–47°，12 格），下标 = 侧 × 6 + 段：第 1 侧的格号各加 2
    // （cell(270, 30) 由 7 变 9，cell(-85, 16) 由 5 变 7）；33° 原来不在任何一格，现在是第 0 侧第 4 段（下标 4）
    check(ThicknessGrid.cellCount == 12 && ThicknessGrid.cell(az: 90, el: 10) == 0 && ThicknessGrid.cell(az: 112, el: 32.9) == 3
          && ThicknessGrid.cell(az: 270, el: 30) == 9 && ThicknessGrid.cell(az: -85, el: 16) == 7 && ThicknessGrid.cell(az: 60, el: 10) == nil
          && ThicknessGrid.cell(az: 90, el: 33) == 4 && ThicknessGrid.cell(az: 90, el: 46.9) == 5
          && ThicknessGrid.cell(az: 270, el: 39.9) == 10 && ThicknessGrid.cell(az: 270, el: 40) == 11 && ThicknessGrid.cell(az: 250, el: 44) == 11 && ThicknessGrid.cell(az: 90, el: 47) == nil
          && ThicknessGrid.cell(az: 90, el: 4.9) == nil && ThicknessGrid.cell(az: 0, el: 20) == nil
          && ThicknessGrid.bandsText([0, 1, 4, 5]) == "5° 到 19°、33° 到 47°",
          "测厚度的分格：两侧 90°、270° 各 ±25°，仰角 5–12、12–19、19–26、26–33、33–40、40–47°，共 12 格")
    let loc = PropLocation(centre: SIMD3<Float>(0.1, -0.2, -0.1), axis: simd_normalize(SIMD3<Float>(1, 0, 0.2)), radius: 0.1397, detections: 10)
    var tr = CoverageTracker()
    var passEvents = 0
    func feed(az: Float, el: Float, blur: Float = 2, dist: Float = 0.35) {
        let c = lookAtCamera(loc, az: az, el: el, distance: dist)
        let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: blur, raised: true)
        if v.qualifies { tr.add(position: c.position, location: loc) }
        if tr.observe(position: c.position, location: loc, counted: v.countable) != nil { passEvents += 1 }
    }
    func sweep(az: Float, from a: Float, to b: Float, blur: Float = 2) {
        let n = Int(abs(b - a) / 0.5)
        for i in 0...n { feed(az: az, el: a + (b - a) * Float(i) / Float(n), blur: blur) }
    }
    // 上沿 50° 超过最高一段的上沿 47° 加离开判据 2°，每次掉头都离开最高一格（原来四段时扫到 36°）
    sweep(az: 90, from: 2, to: 50)
    let afterOne = tr.thickness.passes
    sweep(az: 90, from: 50, to: 2); sweep(az: 90, from: 2, to: 50)
    let afterThree = tr.thickness.cellsDone
    sweep(az: 90, from: 50, to: 2); sweep(az: 90, from: 2, to: 50)
    let t = tr.thickness
    check(afterOne == [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0] && afterThree == 0 && t.passes == [5, 5, 5, 5, 5, 5, 0, 0, 0, 0, 0, 0]
          && t.cellsDone == 6 && passEvents == 30 && t.frames[0] >= 5 * t.minFramesPerPass && t.frames[5] >= 5 * t.minFramesPerPass,
          "方位 90° 从 2° 抬到 50° 一次，每格 1 段；上下共 3 次还不够，共 5 次后每格 5 段、这一侧 6 格都够（段数 \(t.passes)，每格位置数 \(t.frames)）")
    // 在 12° 的边界上来回抖（方位一点点挪，保证每次都隔 5 mm 以上）：不多算段。
    // 2026-10-08 起一段要竖向抬过 4°，这样抖动每格仰角范围是 0，一段都不算；不看仰角范围（minElSpan = 0）时两格各只算 1 段
    var tb = CoverageTracker()
    var tb0 = ThicknessGrid()
    tb0.minElSpan = 0
    for i in 0..<60 {
        let c = lookAtCamera(loc, az: 80 + Float(i) * 0.5, el: i % 2 == 0 ? 11.3 : 12.7, distance: 0.35)
        let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: 2, raised: true)
        tb.observe(position: c.position, location: loc, counted: v.countable)
        let a = loc.viewAngles(from: c.position)
        tb0.observe(az: a.az, el: a.el, position: c.position, counted: v.countable)
    }
    check(tb0.passes[0] == 1 && tb0.passes[1] == 1 && tb.thickness.passes[0] == 0 && tb.thickness.passes[1] == 0,
          "在 12° 边界上来回 60 次：不看仰角范围时 5–12° 与 12–19° 两格各只算 1 段（\(tb0.passes[0])、\(tb0.passes[1])）；"
          + "要竖向抬 4° 时一段都不算（\(tb.thickness.passes[0])、\(tb.thickness.passes[1])）")
    // 离开时的帧不计入（移动太快）也算离开：回来是新的一段（2026-10-08 起两次都在格里竖向走 5°，否则不算数）
    var tc = CoverageTracker()
    func feedC(_ az: Float, _ el: Float, _ blur: Float) {
        let c = lookAtCamera(loc, az: az, el: el, distance: 0.35)
        let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: blur, raised: true)
        tc.observe(position: c.position, location: loc, counted: v.countable)
    }
    for i in 0..<6 { feedC(265 + Float(i) * 2, 13 + Float(i), 2) }
    for i in 0..<6 { feedC(277, 20 + Float(i) * 3, 9) }
    for i in 0..<6 { feedC(277 - Float(i) * 2, 18 - Float(i), 2) }
    check(tc.thickness.passes[7] == 2, "移动太快（不计入）离开 12–19° 这一格（第 1 侧，下标 7）再回来：算第 2 段（\(tc.thickness.passes[7])）")
    // 2026-10-08（任务 H）：横着经过一格（中圈绕圈经过 33–40°）不算一段；竖向抬过才算，在最高一格里掉头（不越过 49°）也算
    var th = CoverageTracker()
    var hEvents = 0, hRejectedCells: [Int] = []
    func feedH(_ az: Float, _ el: Float) {
        let c = lookAtCamera(loc, az: az, el: el, distance: 0.35)
        let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: 2, raised: true)
        if th.observe(position: c.position, location: loc, counted: v.countable) != nil { hEvents += 1 }
        hRejectedCells += th.thickness.lastRejected.map { $0.cell }
    }
    // 方位 55° 到 125° 横着走，仰角在 36° 上下 1° 起伏：经过第 0 侧 33–40° 一格（下标 4），离开时这一段不计数
    for i in 0...70 { feedH(55 + Float(i), 36 + sin(Float(i) * 0.3)) }
    let hz = th.thickness
    let hzRejected = hRejectedCells
    // 再在方位 90° 从 38° 抬到 47°、掉头放回 37° 以下：40–47° 一格（下标 5）里掉头点 47° 不越过 49°，没有离开，抬上去、放下来合起来算 1 段
    // （若按"从下沿进、上沿出"判，这一段从下沿进、又从下沿出，不算）
    for i in 0...18 { feedH(90 + Float(i % 2) * 0.01, 38 + 0.5 * Float(i)) }
    for i in 0...18 { feedH(90 + Float(i % 2) * 0.01, 47 - 0.5 * Float(i)) }
    for i in 0...10 { feedH(90, 37 - Float(i)) }
    let vt = th.thickness
    check(hz.passes[4] == 0 && hz.rejected[4] == 1 && hzRejected == [4] && vt.passes[5] == 1 && vt.rejected[5] == 0
          && hRejectedCells == [4] && hEvents == vt.passes.reduce(0, +),
          "横着经过 33–40° 一格：不算段、记为不计数 1 段（段数 \(hz.passes[4])、不计数 \(hz.rejected[4])、结束时报出的不计数段所在格 \(hzRejected)）；"
          + "在 40–47° 里抬到 47° 掉头放低：算 \(vt.passes[5]) 段（段数 \(vt.passes)）")
    // 小窗：位置数够了、仰角范围不够时说要竖向抬；提示里说横着绕过不算
    var tw = CoverageTracker()
    for i in 0..<5 {
        let c = lookAtCamera(loc, az: 80 + Float(i) * 2, el: 36, distance: 0.35)
        tw.observe(position: c.position, location: loc, counted: true)
    }
    let wv = GuideLogic.assess(camera: lookAtCamera(loc, az: 88, el: 36, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let bw = GuideLogic.brief(grid: CoverageGridFull.raised(), view: wv, thickness: tw.thickness)
    let hw = GuideLogic.hint(grid: CoverageGridFull.raised(), view: wv, thickness: tw.thickness)
    check(tw.thickness.currentFrames(4) == 5 && bw == "测厚度 0/5 段，本段要竖向抬，已抬 0°/4°" && hw.contains("每竖向抬过一次算一段，横着绕过不算"),
          "位置数够、仰角没变：小窗「\(bw)」，提示「\(hw)」")
    // 四环都够、测厚度的格子还缺：结束前的提示说怎么补（四环的分格直接填满）
    var fullGrid = CoverageGrid()
    fullGrid.raised = true
    for (b, band) in CoverageGrid.bands.enumerated() {
        for k in 0..<band.sectors {
            for _ in 0..<3 { fullGrid.add(az: (Float(k) + 0.5) * 360 / Float(band.sectors), el: Float(band.targetEl) + (b == 2 ? 5 : 0)) }
        }
    }
    struct Full { var grid: CoverageGrid; var thickness: ThicknessGrid }
    let fullRaised = Full(grid: fullGrid, thickness: ThicknessGrid())
    // 提示：这一侧够了、对面没有
    let here = GuideLogic.assess(camera: lookAtCamera(loc, az: 95, el: 18, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h0 = GuideLogic.hint(grid: tr.grid, view: here, thickness: tr.thickness)
    check(!h0.contains("测厚度"), "四环还没够时提示照旧，不说测厚度：「\(h0)」")
    let h1 = GuideLogic.hint(grid: fullGrid, view: here, thickness: tr.thickness)
    check(h1.contains("这一侧已够") && h1.contains("对面还缺仰角 5° 到 47°"), "这一侧 6 格都够时的提示：「\(h1)」")
    let other = GuideLogic.assess(camera: lookAtCamera(loc, az: 265, el: 11, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h2 = GuideLogic.hint(grid: fullGrid, view: other, thickness: tr.thickness)
    let b2 = GuideLogic.brief(grid: fullGrid, view: other, thickness: tr.thickness)
    check(h2.contains("测厚度（仰角 5° 到 12°）") && h2.contains("0/5 段") && h2.contains("抬到约 47° 后放低到约 5°") && b2.contains("测厚度 0/5 段"),
          "对面低处的提示：「\(h2)」，小窗「\(b2)」")
    let top = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 70, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h3 = GuideLogic.hint(grid: fullRaised.grid, view: top, thickness: fullRaised.thickness)
    let h3old = GuideLogic.hint(grid: fullRaised.grid, view: top)
    let end = GuideLogic.assess(camera: lookAtCamera(loc, az: 150, el: 45, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h4 = GuideLogic.hint(grid: fullRaised.grid, view: end, thickness: fullRaised.thickness)
    check(fullRaised.grid.fractionCovered >= 1 && h3.hasPrefix("四环已够。还要测厚度：这一侧的位置对了，把手机放低到约 5°")
          && h4.hasPrefix("四环已够。还要测厚度：走到桨的侧面") && h3old == "需要的角度都已覆盖，可以结束",
          "四环都够、测厚度的格子没有：侧面高处「\(h3)」；斜对叶尖「\(h4)」；不传测厚度的格子时仍是「\(h3old)」")
    // 2026-10-10（Andy 定）：四环的一格位置够了但这一格闪光灯还没记到，不算完成：提示让停下等开灯，结束前列出还缺的格，覆盖图上不标绿
    var tcPairs = [Int](repeating: 1, count: 32)
    tcPairs[1] = 0; tcPairs[14] = 0; tcPairs[27] = 0             // 低圈 30°–60°、中圈 60°–90°、高圈 135°–180° 没记到
    let tcMissing = GuideLogic.TorchCells(pairs: tcPairs, minPairs: 1, ringSectors: [12, 12, 8])
    let atMissing = GuideLogic.assess(camera: lookAtCamera(loc, az: 45, el: 25, distance: 0.3), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let hm = GuideLogic.hint(grid: fullGrid, view: atMissing, thickness: nil, torch: true, torchCells: tcMissing)
    let hd = GuideLogic.hint(grid: fullGrid, view: top, thickness: nil, torch: true, torchCells: tcMissing)
    let hAll = GuideLogic.hint(grid: fullGrid, view: top, thickness: nil, torch: true,
                               torchCells: GuideLogic.TorchCells(pairs: [Int](repeating: 1, count: 32), minPairs: 1, ringSectors: [12, 12, 8]))
    check(hm.hasPrefix("低圈：这个方位的位置已够，闪光灯还没记到。停约半秒不动"),
          "四环已满、站在闪光灯没记到的低圈 30°–60° 格：「\(hm)」")
    check(hd.hasPrefix("四环与测厚度都已够。闪光灯还缺 3 格：低圈 30°–60°，中圈 60°–90°，高圈 135°–180°") && hAll == "需要的角度都已覆盖，可以结束",
          "四环已满、站在已记到的格：「\(hd)」；32 格都记到才说「\(hAll)」")
    var gs = GuideStatus()
    gs.counts = fullGrid.counts; gs.minFrames = 3; gs.torchPairs = tcPairs; gs.torchMinPairs = 1; gs.torchRingSectors = [12, 12, 8]
    let gsNone = { () -> GuideStatus in var g = GuideStatus(); g.counts = fullGrid.counts; g.minFrames = 3; return g }()
    check(gs.torchCell(band: 0, sector: 2) == 1 && gs.torchCell(band: 0, sector: 3) == 1 && gs.torchCell(band: 2, sector: 11) == 31
          && gs.torchCell(band: 3, sector: 0) == nil && gs.covered(band: 0, sector: 2) && !gs.sectorComplete(band: 0, sector: 2)
          && gs.sectorComplete(band: 0, sector: 0) && gs.sectorComplete(band: 3, sector: 0) && gsNone.sectorComplete(band: 0, sector: 2),
          "覆盖图：低圈 15° 格对明暗格 30° 格（第 2、3 格都对第 1 格）、高圈最后一格对第 31 格、平视圈不对应；位置够但没记到的格不算完成，没有明暗格时照旧")
    // 2026-10-05 加的两段（33–40、40–47°）：低处四段已够、只缺高处两段时，提示只在 33° 到 47° 之间来回，不再让放回 5°。
    // 33° 以上的帧按移动太快（不计入）喂，这样低处四格各 5 段、高处两格 0 段；扫到 38° 超过 33° 加 2°，每次都离开 26–33° 这一格
    var td = CoverageTracker()
    for k in 0..<5 {
        for i in 0...72 {
            let el: Float = k % 2 == 0 ? 2 + 0.5 * Float(i) : 38 - 0.5 * Float(i)
            let c = lookAtCamera(loc, az: 90, el: el, distance: 0.35)
            let v = GuideLogic.assess(camera: c, location: loc, radius: loc.radius, blurPx: el >= 33 ? 9 : 2, raised: true)
            td.observe(position: c.position, location: loc, counted: v.countable)
        }
    }
    let highIn = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 36, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h5 = GuideLogic.hint(grid: fullGrid, view: highIn, thickness: td.thickness)
    let b5 = GuideLogic.brief(grid: fullGrid, view: highIn, thickness: td.thickness)
    let highAbove = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 60, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h6 = GuideLogic.hint(grid: fullGrid, view: highAbove, thickness: td.thickness)
    let highLow = GuideLogic.assess(camera: lookAtCamera(loc, az: 90, el: 15, distance: 0.35), location: loc, radius: loc.radius, blurPx: 2, raised: true)
    let h7 = GuideLogic.hint(grid: fullGrid, view: highLow, thickness: td.thickness)
    check(td.thickness.passes == [5, 5, 5, 5, 0, 0, 0, 0, 0, 0, 0, 0] && td.thickness.missingBands(side: 0) == [4, 5]
          && h5.contains("测厚度（仰角 33° 到 40°）") && h5.contains("抬到约 47° 后放低到约 33°") && b5.contains("测厚度 0/5 段")
          && h6.contains("放低到约 33°，再慢慢抬到约 47°") && h7.contains("这一侧还缺仰角 33° 到 47°"),
          "低处四段已够、只缺 33° 到 47°（段数 \(td.thickness.passes)）：在 36° 时「\(h5)」，小窗「\(b5)」；在 60° 时「\(h6)」；在 15° 时「\(h7)」")
    // 位置更新：展向转 10°，方位整体差 10°，仍在同一侧扇区里，已有的段数不变
    var moved = loc
    let a: Float = 10 * .pi / 180
    moved.axis = cos(a) * loc.axis + sin(a) * loc.side
    tr.relocate(moved)
    check(tr.thickness.passes == t.passes, "桨的展向更新 10° 后重算，测厚度各格段数不变（\(tr.thickness.passes)）")
    // coverage.json 的 thickness 一节能写成 JSON；状态带上新字段能编码，去掉（旧版手机）也能解码
    let sum = tr.thickness.summary()
    let okJSON = JSONSerialization.isValidJSONObject(sum) && (sum["cells"] as? [[String: Any]])?.count == 12 && (sum["cells_done"] as? Int) == 6
        && (sum["elevation_bands_deg"] as? [[Double]])?.last == [40, 47] && (sum["min_el_span_deg"] as? Double) == 4
        && (sum["cells"] as? [[String: Any]])?.allSatisfy { $0["rejected_passes"] is Int } == true
    var st = GuideStatus()
    st.thickPasses = tr.thickness.passes; st.thickFrames = tr.thickness.frames; st.thickMinPasses = 5
    var roundTrip = false, oldOK = false
    if let d = try? JSONEncoder().encode(st), let back = try? JSONDecoder().decode(GuideStatus.self, from: d),
       var obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
        roundTrip = back == st && back.thickDone(0) && back.thickDone(5) && !back.thickDone(6)
        obj["thickPasses"] = nil; obj["thickFrames"] = nil; obj["thickMinPasses"] = nil
        if let d2 = try? JSONSerialization.data(withJSONObject: obj), let old = try? JSONDecoder().decode(GuideStatus.self, from: d2) {
            oldOK = old.thickPasses == nil && !old.thickDone(0)
        }
    }
    check(okJSON && roundTrip && oldOK, "coverage.json 的 thickness 一节是合法 JSON、12 格、有 min_el_span_deg 与各格 rejected_passes；状态带测厚度的字段编码后解码不变，旧版状态也能解码")
    check(GuideStatus.stepTitle(4).hasPrefix("第 4 步（共 4 步）") && GuideStatus.stepTitle(3).hasPrefix("第 3 步（共 4 步）"), "板模式步骤标题改为共 4 步")
}

/// 闪光灯按位姿触发（TorchTrigger，2026-10-03）：构造的相机，不需要数据。
/// 格子与覆盖图三环一致（2026-10-05 起低圈、中圈 12 格，高圈 8 格，共 32 格）；停在一格里触发一次、记到一对后不再触发；移动太快不触发；
/// 开灯中追踪中断算没记到、冷却后重试、同一格最多 3 次；桨不在画面里、不知道桨的位置、仰角太低时不触发；两次触发之间至少隔冷却时间；
/// 计划为开的帧数等于每次开的帧数。亮度检查（2026-10-05）见 torchFlashChecks。
func torchTriggerChecks() {
    let spec = TorchStrobeSpec()
    let cells = spec.cells
    var ringsMatch = true
    for r in 0..<3 {
        let band = CoverageGrid.bands[r]
        let lo = Float(cells.elevation_deg[r][0]), hi = Float(cells.elevation_deg[r][1])
        let hiOK = hi == band.elMax || (r == 2 && band.elMax > 90)
        if lo != band.elMin || !hiOK || cells.ring_names[r] != band.name { ringsMatch = false }
    }
    check(ringsMatch && cells.cellCount == 32 && cells.ring_sectors == [12, 12, 8],
          "明暗格三环与覆盖图的低、中、高圈相同（不含平视圈），低圈、中圈各 12 格、高圈 8 格，共 32 格")
    let loc = PropLocation(centre: SIMD3<Float>(0.1, -0.2, -0.1), axis: simd_normalize(SIMD3<Float>(1, 0, 0.2)), radius: 0.1397, detections: 10)
    let R: Float = 0.1397
    let dt = 1.0 / 30
    struct Run { var trig: TorchTrigger; var t: Double; var steps: [TorchTrigger.Step] }
    func run(_ n: Int, _ r: inout Run, tracking: (Int) -> Bool = { _ in true }, location: PropLocation? = nil,
             camera: (Int) -> GuideCamera) {
        for i in 0..<n {
            let s = r.trig.step(t: r.t, tracking: tracking(i), camera: camera(i), location: location ?? loc, radius: R)
            r.steps.append(s)
            r.t += dt
        }
    }
    // 1. 停在中圈方位 100° 那一格 3 秒（中圈第 3 格，编号 12 + 3 = 15）
    var a = Run(trig: TorchTrigger(spec: spec), t: 10, steps: [])
    let still = lookAtCamera(loc, az: 100, el: 45, distance: 0.35)
    run(90, &a) { _ in still }
    let trigIdx = a.steps.firstIndex { $0.reason == .triggered }
    let cmds = a.steps.enumerated().compactMap { i, s in s.command.map { (i, $0) } }
    let targets = a.steps.filter { $0.target }.count
    let ends = a.steps.flatMap { $0.events }.filter { $0.name == "torch_burst_end" }
    check(trigIdx != nil && a.trig.bursts == 1 && a.steps[trigIdx!].cellID == 15 && targets == 4
          && cmds.count == 2 && cmds[0].1 && !cmds[1].1 && cmds[1].0 - cmds[0].0 == 4
          && ends.count == 1 && (ends[0].detail["valid"] as? Bool) == true && a.trig.pairs[15] == 1 && a.trig.cellsDone == 1
          && a.steps.last?.reason == .cellDone && (ends[0].detail["flash_checked"] as? Bool) == false && ends[0].detail["flash_ok"] is NSNull,
          "停在中圈方位 100° 的格（15 号）、没有给亮度（只有位姿，不检查亮度）：第 \(trigIdx ?? -1) 帧触发一次，计划为开 \(targets) 帧，开、关命令隔 4 帧，"
          + "第 \(ends.first.map { "\($0.detail["frame_k"] ?? "")" } ?? "—") 帧判定记到一对，之后不再触发（\(a.steps.last?.reason.rawValue ?? "")）")
    let firstStable = a.steps.firstIndex { $0.stable }
    check(trigIdx == firstStable && (trigIdx ?? 0) >= spec.stable_frames,
          "要先连续拿稳 \(spec.stable_frames) 帧（速度按约 0.1 秒前的那一帧算）：第 \(trigIdx ?? -1) 帧才触发")
    let ev = a.steps[trigIdx ?? 0].events.first { $0.name == "torch_burst" }?.detail ?? [:]
    check((ev["expected_on_k"] as? [Int]) == [(trigIdx ?? 0) + 3, (trigIdx ?? 0) + 6] && ev["cell_name"] as? String == "中圈 方位 90°–120°"
          && ev["speed_mm_s"] != nil && ev["attempt"] as? Int == 1,
          "torch_burst 事件：格子名称、第几次、预计看到开灯的帧（假定延迟 2 帧：触发帧 +3 到 +6）、触发时的速度")
    // 2. 绕着桨走，方位每秒 30°（约 180 mm/s）：一直不稳，不触发
    var b = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    run(90, &b) { i in lookAtCamera(loc, az: 60 + 30 * Float(i) * Float(dt), el: 45, distance: 0.35) }
    check(b.trig.bursts == 0 && b.steps.dropFirst(10).allSatisfy { $0.reason == .unstable },
          "绕着桨走（方位每秒 30°）：不触发，原因都是没拿稳（最后一帧平移 \(Int(b.steps.last?.speedMMs ?? -1)) mm/s）")
    // 慢慢转动手机（每秒 15°，位置不动）：转动超过 10°/s，不触发
    var b2 = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    run(60, &b2) { i in
        var c = still
        let ang = 15 * Float(i) * Float(dt) * .pi / 180
        let rot = simd_float4x4(simd_quatf(angle: ang, axis: SIMD3<Float>(0, 1, 0)))
        var T = simd_mul(still.transform, rot); T.columns.3 = still.transform.columns.3
        c.transform = T
        return c
    }
    check(b2.trig.bursts == 0 && (b2.steps.last?.speedDegs ?? 0) > 10, "位置不动、手机每秒转 15°：不触发（转动 \(String(format: "%.1f", b2.steps.last?.speedDegs ?? -1))°/s）")
    // 3. 开灯中追踪中断一帧：算没记到；冷却 1 秒后重试；同一格最多 3 次
    var c = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    var lostAt = Set<Int>()
    var lastTrig = -100
    for i in 0..<400 {
        let s = c.trig.step(t: c.t, tracking: !lostAt.contains(i), camera: still, location: loc, radius: R)
        if s.reason == .triggered { lastTrig = i; lostAt.insert(i + 3) }
        c.steps.append(s); c.t += dt
    }
    let cTrig = c.steps.enumerated().filter { $0.element.reason == .triggered }.map { $0.offset }
    let cOff = c.steps.enumerated().filter { $0.element.command == false }.map { $0.offset }
    let gaps = zip(cOff, cTrig.dropFirst()).map { Double($1 - $0) * dt }
    check(cTrig.count == 3 && c.trig.pairs[15] == 0 && c.trig.triggers[15] == 3 && c.steps.last?.reason == .cellGaveUp
          && cOff.count == 3 && gaps.allSatisfy { $0 >= spec.cooldown_s - 1e-6 } && lastTrig > 0,
          "开灯中追踪中断：每次都算没记到，触发 \(cTrig.count) 次后放弃这一格（\(c.steps.last?.reason.rawValue ?? "")）；"
          + "每次都下了关灯命令；两次之间离上一次关灯 \(gaps.map { String(format: "%.2f", $0) }.joined(separator: "、")) 秒（冷却 1 秒）")
    // 4. 一格记到之后走到另一格（高圈方位 280°，高圈第 6 格，编号 24 + 6 = 30）：冷却过后、拿稳后再触发
    var d = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    run(20, &d) { _ in still }
    let other = lookAtCamera(loc, az: 280, el: 70, distance: 0.35)
    run(60, &d) { _ in other }
    let dTrig = d.steps.enumerated().filter { $0.element.reason == .triggered }
    check(d.trig.bursts == 2 && d.trig.pairs[15] == 1 && d.trig.pairs[30] == 1 && dTrig.count == 2 && dTrig[1].element.cellID == 30
          && d.steps[20...].contains { $0.reason == .cooldown },
          "记到一格后走到高圈方位 280° 的格（30 号）：先等冷却，第 \(dTrig.last?.offset ?? -1) 帧再触发（离第一次关灯 \(String(format: "%.2f", Double((dTrig.last?.offset ?? 0) - (d.steps.firstIndex { $0.command == false } ?? 0)) * dt)) 秒），两格各一对；最后原因 \(d.steps.last?.reason.rawValue ?? "")")
    // 5. 不触发的几种情况
    var e = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    var away = still
    away.transform = simd_mul(still.transform, simd_float4x4(simd_quatf(angle: .pi / 2, axis: SIMD3<Float>(0, 1, 0))))
    away.transform.columns.3 = still.transform.columns.3
    run(30, &e) { _ in away }
    var f = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    for _ in 0..<30 { f.steps.append(f.trig.step(t: f.t, tracking: true, camera: still, location: nil, radius: R)); f.t += dt }
    var g = Run(trig: TorchTrigger(spec: spec), t: 0, steps: [])
    run(30, &g) { _ in lookAtCamera(loc, az: 100, el: 8, distance: 0.35) }
    check(e.trig.bursts == 0 && e.steps.last?.reason == .propNotInView && f.trig.bursts == 0 && f.steps.last?.reason == .noLocation
          && g.trig.bursts == 0 && g.steps.last?.reason == .outsideCells,
          "不触发：桨不在画面里（\(e.steps.last?.reason.rawValue ?? "")）、不知道桨的位置（\(f.steps.last?.reason.rawValue ?? "")）、仰角 8° 不在格子里（\(g.steps.last?.reason.rawValue ?? "")）")
    // 6. 每次开 2 帧、假定延迟 0 帧：判定提前
    var h = Run(trig: TorchTrigger(spec: TorchStrobeSpec(burst_frames: 2, assumed_delay_frames: 0)), t: 0, steps: [])
    run(40, &h) { _ in still }
    let hT = h.steps.firstIndex { $0.reason == .triggered } ?? -1
    let hEnd = h.steps.firstIndex { $0.events.contains { $0.name == "torch_burst_end" } } ?? -1
    check(h.steps.filter { $0.target }.count == 2 && hEnd - hT == 4 && h.trig.pairs[15] == 1,
          "每次开 2 帧、假定延迟 0 帧：计划为开 2 帧，触发后第 4 帧判定（2 + 0 + 2）")
    let sum = a.trig.summary()
    check(JSONSerialization.isValidJSONObject(sum) && (sum["pairs"] as? [Int])?.count == 32 && (sum["ring_sectors"] as? [Int]) == [12, 12, 8]
          && (sum["bursts_detail"] as? [[String: Any]])?.count == 1
          && JSONSerialization.isValidJSONObject(ev) && ends.allSatisfy { JSONSerialization.isValidJSONObject($0.detail) },
          "torch_strobe_stop 里的汇总与 torch_burst、torch_burst_end 事件都能写成 JSON；状态文字：\(a.trig.statusText)")
}

/// 闪光灯按位姿触发的亮度检查（2026-10-05）：构造的相机与模拟的闪光灯（画面第 j 帧的实际状态 = 第 j − 2 帧处理完时的命令，
/// 即 torch_check.py 定义的延迟 1 帧再加卷帘前的一帧），桨框亮度在亮着时乘 (1 + gain)，另可加每帧 drift 的单调变化（模拟拿稳后镜头慢移）。
/// 关灯值取触发前一帧与判定帧两者较亮的一个（两边比较）。亮度上升够：记到一对；不够：不算数、冷却后再触发、同一格最多 3 次；
/// 只有单调变化、没有闪光灯：不算数（只和触发前一帧比时会被当成亮了）；取不到亮度：不算数；min_flash_ratio = 0：不检查但记下比例。
/// 另查桨框矩形与 meanLuma 在构造的亮度平面上的结果、视频范围换算、旧的 sectors 整数解码、第 3 步提示文字。
func torchFlashChecks() {
    let loc = PropLocation(centre: SIMD3<Float>(0.1, -0.2, -0.1), axis: simd_normalize(SIMD3<Float>(1, 0, 0.2)), radius: 0.1397, detections: 10)
    let R: Float = 0.1397
    let dt = 1.0 / 30
    let still = lookAtCamera(loc, az: 100, el: 45, distance: 0.35)
    struct FlashRun { var trig: TorchTrigger; var steps: [TorchTrigger.Step] = []; var lumaCalls = 0; var lumaFrames: [Int] = [] }
    func runFlash(_ spec: TorchStrobeSpec, frames n: Int, gain: Double, base: Double = 60, drift: Double = 0, nilLuma: Bool = false) -> FlashRun {
        var r = FlashRun(trig: TorchTrigger(spec: spec))
        var cmd = [Bool]()          // 处理完第 j 帧时的命令
        var on = false
        var calls = 0, callFrames = [Int]()
        for j in 0..<n {
            let lit = j >= 2 && cmd[j - 2]
            let s = r.trig.step(t: Double(j) * dt, tracking: true, camera: still, location: loc, radius: R, luma: { rect in
                calls += 1; callFrames.append(j)
                if nilLuma || rect.area <= 0 { return nil }
                let v = base * (1 + drift * Double(j))
                return lit ? v * (1 + gain) : v
            })
            if let c = s.command { on = c }
            cmd.append(on)
            r.steps.append(s)
        }
        r.lumaCalls = calls; r.lumaFrames = callFrames
        return r
    }
    func ends(_ r: FlashRun) -> [[String: Any]] { r.steps.flatMap { $0.events }.filter { $0.name == "torch_burst_end" }.map { $0.detail } }
    let spec = TorchStrobeSpec()
    let judge = spec.burst_frames + spec.assumed_delay_frames + 2
    // 1. 亮度上升 60%：记到一对；只在触发前一帧、开灯窗口与判定帧取亮度
    let ok = runFlash(spec, frames: 90, gain: 0.6)
    let okEnd = ends(ok).first ?? [:]
    let okTrig = ok.steps.firstIndex { $0.reason == .triggered } ?? -1
    let ratio = okEnd["flash_ratio"] as? Double ?? -1
    check(spec.min_flash_ratio == 0.03 && ok.trig.pairs[15] == 1 && (okEnd["valid"] as? Bool) == true && (okEnd["flash_ok"] as? Bool) == true
          && abs(ratio - 0.6) < 1e-9 && ok.lumaCalls == judge + 1 && ok.lumaFrames.first == okTrig - 1 && ok.lumaFrames.last == okTrig + judge
          && !ok.lumaFrames.contains(okTrig) && (okEnd["luma_before_offset"] as? Int) == -1
          && (okEnd["luma_off"] as? Double) == 60 && (okEnd["luma_on_max"] as? Double) == 96,
          "亮度检查：上升 60%（门槛 3%）记到一对；比例 \(String(format: "%.2f", ratio))，取亮度 \(ok.lumaCalls) 次（第 \(ok.lumaFrames.first ?? -1) 帧即触发前一帧，"
          + "触发后第 1 到第 \(judge) 帧），最亮在触发后第 \(okEnd["luma_on_offset"] ?? "—") 帧")
    // 2. 亮度上升 2%：不算数；冷却后再触发，同一格最多 3 次，之后放弃
    let weak = runFlash(spec, frames: 400, gain: 0.02)
    let weakEnds = ends(weak)
    check(weak.trig.pairs[15] == 0 && weak.trig.triggers[15] == 3 && weakEnds.count == 3 && weak.trig.flashRejected == 3
          && weakEnds.allSatisfy { ($0["valid"] as? Bool) == false && ($0["why_invalid"] as? String) == "flash_weak" && ($0["flash_ok"] as? Bool) == false }
          && weak.steps.last?.reason == .cellGaveUp && weak.trig.statusText.contains("亮度不够没算数 3 次"),
          "亮度检查：上升 2% 不算数，这一格仍算缺，冷却后再触发，共 \(weak.trig.triggers[15]) 次后放弃（\(weak.steps.last?.reason.rawValue ?? "")）；状态文字：\(weak.trig.statusText)")
    // 3. 没有闪光灯、亮度每帧单调升 0.4%（拿稳后镜头慢移）：开灯窗口最亮一帧比触发前一帧高约 3.2%，只和前一帧比会算成亮了；
    //    关灯值取前后两边较亮的，比例为负，不算数。有闪光灯（升 10%）再加同样的单调变化：仍记到一对。
    let drift = runFlash(spec, frames: 90, gain: 0, drift: 0.004)
    let dEnd = ends(drift).first ?? [:]
    let dBefore = dEnd["luma_before"] as? Double ?? -1, dOn = dEnd["luma_on_max"] as? Double ?? -1
    let oneSided = (dOn - dBefore) / dBefore
    let driftFlash = runFlash(spec, frames: 90, gain: 0.1, drift: 0.004)
    check(drift.trig.pairs[15] == 0 && (dEnd["why_invalid"] as? String) == "flash_weak" && (dEnd["flash_ratio"] as? Double ?? 1) < 0
          && oneSided > spec.min_flash_ratio && driftFlash.trig.pairs[15] == 1,
          "亮度检查：只有单调变化时只和触发前一帧比得 \(String(format: "%.3f", oneSided))（会误判为亮），两边比较得 "
          + "\(String(format: "%.3f", dEnd["flash_ratio"] as? Double ?? .nan))，不算数；加上 10% 的闪光灯仍记到一对")
    // 4. 取不到亮度：不算数，原因 no_luma
    let none = runFlash(spec, frames: 90, gain: 0.6, nilLuma: true)
    let noneEnd = ends(none).first ?? [:]
    check(none.trig.pairs[15] == 0 && (noneEnd["why_invalid"] as? String) == "no_luma" && noneEnd["flash_ratio"] is NSNull,
          "亮度检查：取不到亮度时这一对不算数（why_invalid = \(noneEnd["why_invalid"] ?? "—")）")
    // 5. 门槛为 0：不检查，比例照记
    let off = runFlash(TorchStrobeSpec(min_flash_ratio: 0), frames: 90, gain: 0.01)
    let offEnd = ends(off).first ?? [:]
    check(off.trig.pairs[15] == 1 && offEnd["flash_ok"] is NSNull && abs((offEnd["flash_ratio"] as? Double ?? -1) - 0.01) < 1e-9,
          "min_flash_ratio = 0：不检查亮度，上升 1% 也记到一对，比例照记")
    let sum = weak.trig.summary()
    let det = sum["bursts_detail"] as? [[String: Any]] ?? []
    check(JSONSerialization.isValidJSONObject(sum) && det.count == 3 && det.allSatisfy { ($0["flash_ok"] as? Bool) == false }
          && sum["flash_rejected"] as? Int == 3 && sum["min_flash_ratio"] as? Double == 0.03
          && weakEnds.allSatisfy { JSONSerialization.isValidJSONObject($0) },
          "汇总（coverage.json 的 torch 一节）有每次开灯的亮度比例与是否通过，能写成 JSON")
    // 6. 桨框矩形与 meanLuma
    let rect = TorchTrigger.propRect(camera: still, location: loc, radius: R)
    let rectOK = rect.map { $0.x0 >= 0 && $0.y0 >= 0 && $0.x1 <= 3840 && $0.y1 <= 2160 && $0.area > 0 } ?? false
    var inside = true
    if let r = rect {
        for p in GuideLogic.boxCorners(loc, radius: R) {
            let q = still.project(p)!
            if q.u < Float(r.x0) || q.u > Float(r.x1) || q.v < Float(r.y0) || q.v > Float(r.y1) { inside = false }
        }
    }
    check(rectOK && inside, "桨框矩形：\(rect.map { "\($0.array)" } ?? "nil")，桨框 8 个角都在里面")
    // 构造 400 × 300 的亮度平面：左半 40、右半 200；矩形按 3840 × 2160 的坐标给，按比例换算
    let W = 400, H = 300, stride = 416
    var plane = [UInt8](repeating: 0, count: stride * H)
    for j in 0..<H { for i in 0..<W { plane[j * stride + i] = i < W / 2 ? 40 : 200 } }
    let half = TorchTrigger.PropRect(x0: 960, y0: 540, x1: 2880, y1: 1620, width: 3840, height: 2160)  // 中间一半：左右各占一半
    let right = TorchTrigger.PropRect(x0: 1920, y0: 0, x1: 3840, y1: 2160, width: 3840, height: 2160)
    let mHalf = plane.withUnsafeBufferPointer { TorchTrigger.meanLuma(y: $0.baseAddress!, yStride: stride, width: W, height: H, rect: half) }
    let mRight = plane.withUnsafeBufferPointer { TorchTrigger.meanLuma(y: $0.baseAddress!, yStride: stride, width: W, height: H, rect: right) }
    let mVideo = plane.withUnsafeBufferPointer { TorchTrigger.meanLuma(y: $0.baseAddress!, yStride: stride, width: W, height: H, rect: right, videoRange: true) }
    check(abs((mHalf ?? 0) - 120) < 1e-9 && mRight == 200 && abs((mVideo ?? 0) - (200 - 16) * 255 / 219) < 1e-9,
          "meanLuma：中间一半 \(mHalf ?? -1)（左 40、右 200 各半）、右半 \(mRight ?? -1)、视频范围换算后 \(String(format: "%.1f", mVideo ?? -1))")
    // 7. 格子编号（按环累加）与旧的 sectors 整数
    let cs = TorchCellsSpec()
    check(cs.cell(az: 10, el: 20) == 0 && cs.cell(az: 359, el: 20) == 11 && cs.cell(az: 100, el: 40) == 15 && cs.cell(az: -10, el: 40) == 23
          && cs.cell(az: 0, el: 60) == 24 && cs.cell(az: 359.9, el: 90) == 31 && cs.ring(ofCell: 11) == 0 && cs.ring(ofCell: 12) == 1
          && cs.ring(ofCell: 24) == 2 && cs.sector(ofCell: 30) == 6 && cs.name(30) == "高圈 方位 270°–315°" && cs.name(11) == "低圈 方位 330°–360°",
          "明暗格按环累加编号：低圈 0–11、中圈 12–23、高圈 24–31；\(cs.name(11))、\(cs.name(30))")
    let old = try? JSONDecoder().decode(TorchCellsSpec.self, from: Data(#"{"elevation_deg":[[12,35],[35,58],[58,90]],"ring_names":["低圈","中圈","高圈"],"sectors":8}"#.utf8))
    check(old?.ring_sectors == [8, 8, 8] && old?.cellCount == 24 && old?.cell(az: 100, el: 70) == 18 && old?.name(18) == "高圈 方位 90°–135°",
          "旧的 cells（sectors: 8）解码为每环 8 格、24 格，编号仍是环 × 8 + 扇区")
    // 8. 第 3 步的提示文字（闪光灯按位姿触发时）
    var lowGrid = CoverageGrid()
    let lowView = GuideLogic.assess(camera: lookAtCamera(loc, az: 100, el: 20, distance: 0.3), location: loc, radius: R, blurPx: 0)
    let hLow = GuideLogic.hint(grid: lowGrid, view: lowView, torch: true), hLowNo = GuideLogic.hint(grid: lowGrid, view: lowView)
    for (b, band) in CoverageGrid.bands.enumerated() where b == 1 {
        for k in 0..<band.sectors { for _ in 0..<3 { lowGrid.add(az: (Float(k) + 0.5) * 360 / Float(band.sectors), el: Float(band.targetEl)) } }
    }
    let midView = GuideLogic.assess(camera: lookAtCamera(loc, az: 100, el: 45, distance: 0.3), location: loc, radius: R, blurPx: 0)
    let hSwitch = GuideLogic.hint(grid: lowGrid, view: midView, torch: true)
    check(hLow.contains("低圈离桨约 25 cm") && !hLowNo.contains("25 cm") && hSwitch.contains("转 180°")
          && GuideLogic.torchLapHint.contains("转 180°") && GuideLogic.torchLapHint.contains("25 cm"),
          "第 3 步提示：低圈「\(hLow)」；中圈够了换圈「\(hSwitch)」；刚定下时加「\(GuideLogic.torchLapHint)」")
}

/// 定高检查直接构造相机和端点，不依赖真机数据或深度图。
func raiseChecks() {
    let range: ClosedRange<Float> = 0.20955...0.34925
    func sample(_ height: Float, _ index: Int, provisional: Float = 0.09, stationary: Bool = false,
                shift: Float = 0) -> (PropDetection, GuideCamera) {
        let loc = PropLocation(centre: SIMD3<Float>(shift, height, 0), axis: SIMD3<Float>(1, 0, 0), radius: 0.1397, detections: 1)
        let cam = lookAtCamera(loc, az: stationary ? 0 : Float(index) * 13, el: 55, distance: 0.55)
        let uv1 = cam.project(loc.centre + loc.radius * loc.axis)!
        let uv2 = cam.project(loc.centre - loc.radius * loc.axis)!
        let p1 = cam.hitTable(u: uv1.u, v: uv1.v, tableY: provisional)!
        let p2 = cam.hitTable(u: uv2.u, v: uv2.v, tableY: provisional)!
        var d = PropDetection(centre: 0.5 * (p1 + p2), end1: p1, end2: p2, areaCells: 100,
                              elongation: 8, solidity: 0.8, sTable: 100, sObject: 20)
        d.raise = provisional
        d.measuredRaise = provisional + 0.005
        return (d, cam)
    }
    func estimate(_ h: Float, count: Int = 35, provisional: Float = 0.09, stationary: Bool = false,
                  inconsistent: Bool = false) -> PropRaiseEstimator {
        var estimator = PropRaiseEstimator()
        for i in 0..<count {
            let (d, c) = sample(h, i, provisional: provisional, stationary: stationary,
                                shift: inconsistent ? Float(i % 3 - 1) * 0.15 : 0)
            estimator.add(d, camera: c, tableY: 0, lengthRange: range)
        }
        return estimator
    }
    let raised = estimate(0.117)
    check(abs((raised.height ?? -1) - 0.117) <= 0.001,
          "合成架桨 117 mm，LiDAR 暂用 90 mm，仍由视线求得 117 mm")
    check(estimate(0).height == 0 && estimate(0.019).height == 0, "贴桌与不足 20 mm 的高度都归为 0")
    check(estimate(0.117, count: 15).height == nil, "样本不足时不定高")
    check(estimate(0.117, stationary: true).height == nil, "在同一个位置反复拍摄不定高")
    check(estimate(0.117, inconsistent: true).height == nil, "各帧物体位置互相不一致时不定高")
    let biased = estimate(0.117, provisional: 0.20)
    check(abs((biased.height ?? -1) - 0.117) <= 0.001, "把 LiDAR 暂用值改为 200 mm，定高结果仍为 117 mm")
    check(estimate(0.300).height == nil, "最优值落在搜索上界时继续等待，不把超量程物体固定在上界")
    check(!raised.detections.isEmpty && raised.detections.allSatisfy { abs($0.centre.y - 0.117) <= 0.001 },
          "定高后交给定位的旧检测全部重投到同一个高度")
    var withoutDepth = PropRaiseEstimator(), unknownModel = PropRaiseEstimator()
    for i in 0..<35 {
        let (original, c) = sample(0.117, i, provisional: 0)
        var d = original
        d.measuredRaise = nil
        withoutDepth.add(d, camera: c, tableY: 0, lengthRange: range)
        unknownModel.add(d, camera: c, tableY: 0, lengthRange: 0.08...0.9)
    }
    check(abs((withoutDepth.height ?? -1) - 0.117) <= 0.001, "桨面没有 LiDAR 测量时仍可由视线定高")
    check(abs((unknownModel.height ?? -1) - 0.117) <= 0.001, "没有标称长度时仍可由多帧一致性定高")
    var recovering = estimate(0.117, stationary: true)
    for i in 0..<35 {
        let (d, c) = sample(0.117, i)
        recovering.add(d, camera: c, tableY: 0, lengthRange: range)
    }
    check(abs((recovering.height ?? -1) - 0.117) <= 0.001, "原地拍摄未定高后，补足不同位置的画面可以继续定高")
    var fixed = raised
    let (wrong, camera) = sample(0.20, 40)
    fixed.add(wrong, camera: camera, tableY: 0, lengthRange: range)
    check(fixed.height == raised.height, "已固定的高度不被后续单帧改写")
}

/// 专门检查定位更新：少数长块、半支桨和错误的大框都要覆盖。
func locatorChecks() {
    func detection(_ length: Float, _ centre: SIMD3<Float> = .zero, angle: Float = 8, solidity: Float = 0.9) -> PropDetection {
        let theta = angle * .pi / 180
        let v = 0.5 * length * SIMD3<Float>(cos(theta), 0, sin(theta))
        return PropDetection(centre: centre, end1: centre + v, end2: centre - v, areaCells: 200,
                             elongation: 10, solidity: solidity, sTable: 100, sObject: 10)
    }
    func feed(_ d: PropDetection, _ n: Int, _ locator: inout PropLocator) -> PropLocation? {
        var loc: PropLocation?
        for _ in 0..<n { locator.add(d); loc = locator.location() }
        return loc
    }
    let full = detection(0.28)
    let merged = detection(0.39, SIMD3(0.065, 0, 0.05), angle: 17, solidity: 0.58)
    var minority = PropLocator()
    _ = feed(merged, 3, &minority)
    let first = feed(full, 8, &minority)
    check(first != nil && abs(first!.radius - 0.14) < 0.001,
          "首次固定：三次过长、八次整桨，采用整桨")

    var expansion = PropLocator()
    _ = feed(full, 8, &expansion)
    let unchanged = feed(merged, 30, &expansion)
    check(unchanged != nil && abs(unchanged!.radius - 0.14) < 0.001 && expansion.reanchored == 0,
          "较长块没有沿原展向包含两端，即使连续出现也不替换整桨")

    var shrink = PropLocator()
    _ = feed(merged, 8, &shrink)
    let recovered = feed(full, 20, &shrink)
    check(recovered != nil && abs(recovered!.radius - 0.14) < 0.001 && shrink.reanchored == 1,
          "大框之后连续检测到更短且更实心的整桨，半径恢复为 140 mm")
    let theta = Float(8) * .pi / 180
    let half = detection(0.14, 0.07 * SIMD3<Float>(cos(theta), 0, sin(theta)))
    let afterHalf = feed(half, 40, &shrink)
    check(afterHalf != nil && abs(afterHalf!.radius - 0.14) < 0.001 && shrink.reanchored == 1,
          "恢复整桨后四十次半支检测不会把半径拉小")

    var growth = PropLocator()
    _ = feed(half, 8, &growth)
    let whole = feed(full, 8, &growth)
    check(whole != nil && abs(whole!.radius - 0.14) < 0.001 && growth.reanchored == 1,
          "先固定半支，再用八次完整检测恢复整桨")

    var stale = PropLocator()
    _ = feed(merged, 8, &stale)
    for _ in 0..<20 {
        _ = feed(full, 1, &stale)
        _ = feed(merged, 3, &stale)
    }
    check(stale.reanchored == 0, "零散的较短检测不能长期累积后替换当前位置")
}

/// 板模式的定高与定位，用构造的视线检查，不需要真机数据。
func boardLocatorChecks() {
    let py: Float = -0.35, h: Float = 0.090, e: Float = 0.004
    let c = SIMD2<Float>(0.02, -0.01)
    let a = simd_normalize(SIMD2<Float>(0.97, -0.24)), n = SIMD2<Float>(-a.y, a.x)
    let axisC = c + e * n
    func camera(_ az: Float, el: Float = 55, dist: Float = 0.45) -> SIMD3<Float> {
        let t = az * .pi / 180, u = el * .pi / 180
        return SIMD3(axisC.x + dist * cos(u) * cos(t), py + h + dist * sin(u), axisC.y + dist * cos(u) * sin(t))
    }
    func board(_ cam: SIMD3<Float>) -> BoardSighting {
        BoardSighting(camera: cam, centre: c, planeY: py, longDir: a, long: 0.230, short: 0.174, sizePlaneY: py,
                      hull: [], threshold: 0, fill: 0.4)
    }
    func line(_ cam: SIMD3<Float>) -> PropLineSighting {
        let p1 = SIMD3<Float>(axisC.x + 0.07 * a.x, py + h, axisC.y + 0.07 * a.y)
        let p2 = SIMD3<Float>(axisC.x - 0.07 * a.x, py + h, axisC.y - 0.07 * a.y)
        let t1 = SIMD3<Float>(axisC.x + 0.13 * a.x, py + h, axisC.y + 0.13 * a.y)
        let t2 = SIMD3<Float>(axisC.x - 0.12 * a.x, py + h, axisC.y - 0.12 * a.y)
        return PropLineSighting(camera: cam, ray1: p1 - cam, ray2: p2 - cam, tip1: t1 - cam, tip2: t2 - cam,
                                point: .zero, dir: .zero, lengthPx: 100, widthPx: 10, areaCells: 500)
    }
    func meas(_ view: LocateView, _ mid: Float, _ t: Double, width: Float = 0.024, el: Float = 15) -> ProfileMeasurement {
        ProfileMeasurement(view: view, time: t, el: el, top: mid + 0.006, bottom: mid - 0.006, mid: mid, spread: 0.001,
                           width: view == .end ? width : nil, lines: [], widthLine: nil, origin: .zero, along: .zero, normal: .zero)
    }
    // 正上方（仰角 70°）看 10 次：板定下、正上方通过，位置暂定；之后正前方 4 次、一端 3 次一致才定下
    var top = BoardPropLocator(nominalRadius: 0.1397)
    top.requireEnd = true       // 这组合成检查专门检查一端那一步（2026-10-04 起采集时默认不要求一端）
    for i in 0..<10 { let cam = camera(Float(i) * 30, el: 70); top.add(board: board(cam), line: line(cam), column: 0.100, time: Double(i) * 0.25) }
    check(top.topPassed && top.provisional && !top.settled && top.location != nil,
          "板模式合成：正上方看 10 次，正上方通过（第 \(top.topPassedAt.map { String(format: "%.2f", $0) } ?? "—") 秒），位置暂定、没有定下")
    var front = top
    for (i, m) in [0.0912, 0.0895, 0.0903, 0.0890].enumerated() { front.add(measurement: meas(.front, Float(m), 3 + Double(i) * 0.25)) }
    check(front.frontPassed && abs((front.frontHeight ?? 0) - 0.0903) < 0.0002 && !front.settled
          && abs(front.location!.centre.y - (py + front.frontHeight!)) < 1e-4,
          String(format: "板模式合成：正前方 4 次（最大最小差 2.2 mm）通过，中间高度取中位数 %.1f mm，暂定位置改用它；一端没看过，还没定下",
                 (front.frontHeight ?? 0) * 1000))
    var both = front
    for i in 0..<3 { both.add(measurement: meas(.end, 0.092 + Float(i) * 0.001, 6 + Double(i) * 0.25, width: 0.024 + Float(i) * 0.001)) }
    let bl = both.location
    let dc = bl.map { simd_length(SIMD2($0.centre.x, $0.centre.z) - axisC) } ?? 1
    let da = bl.map { acos(min(1, abs(simd_dot(SIMD2($0.axis.x, $0.axis.z), a)))) * 180 / .pi } ?? 90
    check(both.settled && abs((both.heightAboveBoard ?? 0) - (front.frontHeight ?? -1)) < 1e-5 && dc <= 0.001 && da <= 0.5
          && abs((both.endWidth ?? 0) - 0.025) < 1e-4,
          String(format: "板模式合成：一端 3 次后三个视角都通过、定下；中间高度用正前方的 %.1f mm，桨心偏 %.2f mm（中线在这个高度上的垂向偏移），展向差 %.2f°，一端宽 %.0f mm",
                 (both.heightAboveBoard ?? -1) * 1000, dc * 1000, da, (both.endWidth ?? 0) * 1000))
    // 一端一直量不成（2026-10-03 晚加）：正前方通过后在一端的位置上累计 15 秒就按正前方的结果定下；离开超过 1 秒的那一段不算
    var wait = front
    var t = 10.0, settledAt: Double?
    while t < 40, settledAt == nil {
        let away = t >= 15 && t < 20                       // 中间离开 5 秒
        wait.noteEndView(atEnd: !away, attempted: !away, time: t)
        if wait.settled { settledAt = t }
        t += 0.25
    }
    let ws = wait.summary()["views"] as? [String: Any] ?? [:]
    check(settledAt.map { abs($0 - 30.0) < 0.3 } ?? false && wait.endTimedOut && !wait.endPassed
          && abs((wait.heightAboveBoard ?? 0) - (front.frontHeight ?? -1)) < 1e-6
          && (ws["end_timed_out"] as? Bool) == true && (ws["end_attempts"] as? Int) == wait.endAttempts && wait.endAttempts >= 60,
          String(format: "板模式合成：一端一直量不成，在一端的位置上累计 15 秒（中间离开 5 秒不算）后第 %.2f 秒按正前方的 %.1f mm 定下，一端量了 %d 次；"
                 + "coverage.json 记 end_timed_out", settledAt ?? -1, (wait.heightAboveBoard ?? 0) * 1000, wait.endAttempts))
    var g3 = BoardGuide(board: .ipad13, nominalRadius: 0.1397)
    g3.locator = wait
    var st3 = BoardGuide.Step()
    st3.step = 3
    var g2b = BoardGuide(board: .ipad13, nominalRadius: 0.1397)
    var halfway = front
    for i in 0..<20 { halfway.noteEndView(atEnd: true, attempted: true, time: 10 + Double(i) * 0.25) }
    g2b.locator = halfway
    var st2 = BoardGuide.Step()
    st2.step = 2
    st2.profileFailure = .fewLines
    let hWait = g2b.hint(st2, above: 0.1, low: (az: 2, el: 10, distance: 0.4, view: .end))
    check(g3.hint(st3, above: 0.3, low: nil).hasPrefix("一端没量到，按正前方的结果定下，继续采集") && hWait.contains("再等约 11 秒")
          && !halfway.settled,
          "一端超时的提示：定下后「\(g3.hint(st3, above: 0.3, low: nil).prefix(24))…」；等待中「…\(hWait.suffix(36))」")
    // 一端在 15 秒内量到了：照旧按三个视角定下，不算超时
    var inTime = front
    for i in 0..<12 { inTime.noteEndView(atEnd: true, attempted: true, time: 10 + Double(i) * 0.25) }
    for i in 0..<3 { inTime.add(measurement: meas(.end, 0.091, 13 + Double(i) * 0.25)) }
    check(inTime.settled && inTime.endPassed && !inTime.endTimedOut, "板模式合成：一端在 15 秒内量到 3 次，照旧定下，不算超时")
    // 正前方不一致、或 4 次拖得太久，不通过
    var bad = top
    for (i, m) in [0.090, 0.098, 0.091, 0.097].enumerated() { bad.add(measurement: meas(.front, Float(m), 3 + Double(i) * 0.25)) }
    var slow = top
    for (i, m) in [0.090, 0.091, 0.090, 0.091].enumerated() { slow.add(measurement: meas(.front, Float(m), 3 + Double(i) * 8)) }
    var spread = top
    for (i, m) in [0.090, 0.091, 0.090, 0.091].enumerated() { spread.add(measurement: meas(.front, Float(m), 3 + Double(i) * 5)) }
    var tooHigh = top
    for (i, m) in [0.090, 0.091, 0.090, 0.091].enumerated() { tooHigh.add(measurement: meas(.front, Float(m), 3 + Double(i) * 0.25, el: 20)) }
    check(!bad.frontPassed && !slow.frontPassed && spread.frontPassed && !tooHigh.frontPassed && tooHigh.frontTooHigh == 4,
          "板模式合成（2026-10-03 改为 20 秒内累计）：正前方 4 次最大最小差 8 mm、或 4 次跨 24 秒，都不算通过；4 次跨 15 秒通过；仰角 20° 的 4 次不算")
    // 一端先看、正前方后看也能定下
    var endFirst = top
    for i in 0..<3 { endFirst.add(measurement: meas(.end, 0.092, 3 + Double(i) * 0.25)) }
    let endOnly = endFirst.endPassed && !endFirst.settled
    for i in 0..<4 { endFirst.add(measurement: meas(.front, 0.090, 8 + Double(i) * 0.25)) }
    check(endOnly && endFirst.settled && abs((endFirst.heightAboveBoard ?? 0) - 0.090) < 1e-5, "板模式合成：先看一端、再看正前方，也能定下，高度用正前方的")
    // 定下后的修正：仰角 16° 以下的正前方；2026-10-04 起最近 15 次（至少 9 次）里最大的一簇（±2 mm）占六成以上、
    // 其中位数与现在差 3 mm 以上才改；16° 以上的不用
    var ref = both
    let h0 = ref.location!.centre.y
    for i in 0..<9 { ref.refine(meas(.front, (both.heightAboveBoard ?? 0) + 0.002, 20 + Double(i), el: 12)) }
    let small = ref.location!.centre.y == h0 && ref.refineUpdates == 0
    for i in 0..<9 { ref.refine(meas(.front, (both.heightAboveBoard ?? 0) + 0.006, 30 + Double(i), el: 25)) }
    let high = ref.refineUpdates == 0
    var changed = false
    for i in 0..<10 { if ref.refine(meas(.front, (both.heightAboveBoard ?? 0) + 0.006, 40 + Double(i), el: 12)) { changed = true } }
    let dz = (ref.location!.centre.y - h0) * 1000
    check(small && high && changed && ref.refineUpdates == 1 && abs(dz - 6) < 1.5,
          String(format: "板模式定下后修正：差 2 mm 不改，仰角 25° 的不用，差 6 mm 改了 1 次（桨心升高 %.1f mm）", dz))
    // 2026-10-04：好的测量里夹着连续 5 次差 6 mm 的坏测量（10-04 会话里只在一片叶上找到、下沿找到镜中像的那种），不改
    var burst = both
    let hb = burst.location!.centre.y
    let seq: [Float] = [0, 0.0005, -0.0005, 0, 0.0005, -0.006, -0.0062, -0.0058, -0.006, -0.0061, 0, -0.0005, 0.0005, 0, 0.0003]
    for (i, d) in seq.enumerated() { burst.refine(meas(.front, (both.heightAboveBoard ?? 0) + d, 60 + Double(i) * 0.25, el: 6)) }
    check(burst.refineUpdates == 0 && burst.location!.centre.y == hb,
          "板模式定下后修正：好的测量里夹着连续 5 次低 6 mm 的，不改（修正 \(burst.refineUpdates) 次）")
    // 重新锚定（2026-10-04）：参照定住之后，板位姿说板平移了多少，桨的位置与板外形跟着平移；跳 20 mm 要第二次确认，
    // 单独一次解错的不用，法向斜 30° 的不用；有板位姿来源时修正只用 1 秒以内锚定过的测量
    var an = both
    an.anchorExpected = true
    let refB = SIMD3<Float>(an.centre!.x, an.planeY!, an.centre!.y), base0 = an.location!.centre
    func sight(_ d: SIMD3<Float>, _ t: Double, tiltDeg: Float = 0, rms: Float = 4) -> BoardAnchorSighting {
        let a = tiltDeg * .pi / 180
        return BoardAnchorSighting(time: t, origin: refB + d, xAxis: SIMD3(1, 0, 0), normal: SIMD3(sin(a), cos(a), 0), markers: 30, rmsPx: rms)
    }
    an.addAnchor(sight(SIMD3(0.002, 0.001, -0.001), 100))
    let smallOK = simd_length(an.location!.centre - base0 - SIMD3(0.002, 0.001, -0.001)) < 1e-5
    let jump = SIMD3<Float>(-0.036, -0.010, 0.068)
    an.addAnchor(sight(jump, 101))
    let waited = simd_length(an.location!.centre - base0 - SIMD3(0.002, 0.001, -0.001)) < 1e-5
    an.addAnchor(sight(jump + SIMD3(0.001, 0, 0), 101.25))
    let jumped = simd_length(an.location!.centre - base0 - jump) < 1.2e-3
    an.addAnchor(sight(jump + SIMD3(0.060, 0, 0), 101.5))            // 单独一次解错
    an.addAnchor(sight(jump, 101.75, tiltDeg: 30))                      // 法向斜 30°
    an.addAnchor(sight(jump + SIMD3(0.040, 0, 0), 102, rms: 40))       // RMS 太大
    let kept = simd_length(an.location!.centre - base0 - jump) < 1.2e-3
    var g4 = BoardGuide(board: .ipad13, nominalRadius: 0.1397)
    g4.locator = an
    let outlineMoved = g4.knownCorners().map { cs in simd_length(cs.reduce(SIMD3<Float>(repeating: 0), +) / 4 - (refB + an.shift)) < 1e-4 } ?? false
    let stale = an.refineStale
    an.refine(meas(.front, (an.heightAboveBoard ?? 0) + 0.006, 105, el: 6))       // 锚定是 3 秒前的：不用
    let staleCounted = an.refineStale == stale + 1
    check(smallOK && waited && jumped && kept && outlineMoved && staleCounted && an.anchorJumps == 1,
          String(format: "板模式重新锚定：小平移直接跟上，跳 77 mm 等第二次确认后跟上，单独解错、法向斜、RMS 太大的不用，板外形跟着平移，锚定旧了的修正测量不用（平移 %.1f, %.1f, %.1f mm）",
                 an.shift.x * 1000, an.shift.y * 1000, an.shift.z * 1000))
    // 覆盖统计：桨心高度变 6 mm 时按新位置重算（原来只按 10 mm 的总位移判断，6 mm 不重算）。相机水平离桨心 0.3 m、
    // 比旧桨心高 65.4 mm（仰角 12.3°，低圈）；桨心升高 6 mm 后仰角 11.2°，落到平视圈
    var tracker = CoverageTracker()
    tracker.raised = true
    let L0 = both.location!
    for k in 0..<5 {
        let dir = simd_normalize(L0.axis + Float(k) * 0.02 * L0.side)
        tracker.add(position: L0.centre + 0.3 * dir + SIMD3(0, 0.0654, 0), location: L0)
    }
    let lowBefore = tracker.grid.counts[0].reduce(0, +), levelBefore = tracker.grid.counts[3].reduce(0, +)
    var L1 = L0
    L1.centre.y += 0.006
    tracker.relocate(L1)
    check(lowBefore == 5 && levelBefore == 0 && tracker.grid.counts[0].reduce(0, +) == 0 && tracker.grid.counts[3].reduce(0, +) == 5,
          "覆盖统计：桨心高度变 6 mm（总位移不到 10 mm）时也按新位置重算，5 个位置由低圈移到平视圈")
    // 只从一个位置（斜看 40°）看：正上方不通过，位置暂定，方向取中线
    var still = BoardPropLocator(nominalRadius: 0.1397)
    var stillFirst = 0
    for i in 0..<60 {
        let cam = camera(90, el: 40)
        still.add(board: board(cam), line: line(cam), column: nil)
        if stillFirst == 0, still.location != nil { stillFirst = i + 1 }
    }
    let sl = still.location
    check(!still.topPassed && !still.settled && sl != nil && stillFirst == 4 && still.provisional && !still.directionFromBoard
          && sl!.centre.y == py && acos(min(1, abs(simd_dot(SIMD2(sl!.axis.x, sl!.axis.z), a)))) * 180 / .pi <= 0.5,
          "板模式合成：只从斜上方 40° 看时正上方不通过；板看到第 \(stillFirst) 次就给暂定位置，没有 LiDAR 高度时按贴着板面，方向取中线")
    var noLine = BoardPropLocator(nominalRadius: 0.1397)
    for i in 0..<60 { let cam = camera(Float(i) * 13, el: 70); noLine.add(board: board(cam), line: nil, column: 0.100) }
    let nl = noLine.location
    check(nl != nil && noLine.provisional && !noLine.topPassed && noLine.directionFromBoard && abs(nl!.centre.y - (py + 0.095)) <= 0.001
          && abs(abs(simd_dot(SIMD2(nl!.axis.x, nl!.axis.z), a)) - 1) < 1e-4,
          "板模式合成：分不出中线时正上方不通过，暂定位置按板的长边、高度按 LiDAR 减 5 mm")
    // 板完整看到 4 次后，只有投影的板外形里分出的中线（板没有完整进画面）也能让正上方通过
    var partial = BoardPropLocator(nominalRadius: 0.1397)
    for _ in 0..<4 { let cam = camera(90, el: 70); partial.add(board: board(cam), line: nil, column: 0.100) }
    for i in 0..<10 { let cam = camera(Float(i) * 30, el: 72); partial.add(board: nil, line: line(cam), column: 0.100) }
    check(partial.topPassed && partial.boardCount == 4 && partial.partialLineCount == 10,
          "板模式合成：板完整看到 4 次后，只有板外形范围里的中线（10 次）也能让正上方通过")
    // 板没有完整进画面时分出的中线：方向与已有中线相差 20° 以内才用
    var guide = BoardGuide(board: .ipad13, nominalRadius: 0.1397)
    for _ in 0..<4 { let cam = camera(90); guide.locator.add(board: board(cam), line: line(cam), column: nil) }
    func turned(_ deg: Float) -> PropLineSighting {
        let cam = camera(60)
        let t = deg * .pi / 180
        let d = SIMD2<Float>(cos(t) * a.x - sin(t) * a.y, sin(t) * a.x + cos(t) * a.y)
        let p1 = SIMD3<Float>(axisC.x + 0.07 * d.x, py, axisC.y + 0.07 * d.y)
        let p2 = SIMD3<Float>(axisC.x - 0.07 * d.x, py, axisC.y - 0.07 * d.y)
        return PropLineSighting(camera: cam, ray1: p1 - cam, ray2: p2 - cam, tip1: p1 - cam, tip2: p2 - cam,
                                point: .zero, dir: .zero, lengthPx: 100, widthPx: 10, areaCells: 500)
    }
    check(guide.acceptsPartial(turned(12)) && !guide.acceptsPartial(turned(30)) && !guide.acceptsPartial(turned(90)),
          "板外形范围里分出的中线：与已有中线差 12° 的采用，差 30°、90° 的（桌上的笔、线）不用")
    let corners = guide.knownCorners() ?? []
    let bw = corners.count == 4 ? simd_length(corners[1] - corners[0]) : 0
    let bh = corners.count == 4 ? simd_length(corners[3] - corners[0]) : 0
    check(corners.count == 4 && abs(bw - guide.detector.boardWidth) < 1e-4 && abs(bh - guide.detector.boardHeight) < 1e-4
          && corners.allSatisfy { abs($0.y - py) < 1e-6 },
          String(format: "已知的板外形：四个角在板面上，两边 %.1f × %.1f mm", bw * 1000, bh * 1000))
    // 第 2 步的提示：视角对了在量、太高、方位偏了
    var g2 = BoardGuide(board: .ipad13, nominalRadius: 0.1397)
    g2.locator = top
    var st = BoardGuide.Step()
    st.step = 2
    let hTop = g2.hint(st, above: 0.3, low: (az: 90, el: 45, distance: 0.35, view: nil))
    let hSide = g2.hint(st, above: 0.3, low: (az: 50, el: 15, distance: 0.35, view: nil))
    let hIn = g2.hint(st, above: 0.3, low: (az: 92, el: 15, distance: 0.35, view: .front))
    check(hTop.contains("太高") && hTop.contains("正前方") && hSide.contains("往右绕约 40°") && hIn.contains("正在量")
          && GuideStatus.stepTitle(2).hasPrefix("第 2 步（共 4 步）") && GuideStatus.stepTitle(1).hasPrefix("第 1 步（共 4 步）"),
          "第 2 步的提示：太高「\(hTop.prefix(40))…」；方位偏「\(hSide.prefix(30))…」；位置对了「\(hIn.suffix(40))」")
    profilerChecks()
}

/// 低角度测量用合成画面检查：板面上架着一支桨（长方体，半宽 12 mm、厚 8 mm），下面一根绿色的支撑柱，后面一堵浅色的墙。
/// 逐像素求视线最先碰到的东西，得到小图（320×240）与深度图（256×192），交给 PropProfiler；桨的中间高度是已知的。
func profilerChecks() {
    let py: Float = -0.30, h: Float = 0.090, R: Float = 0.1397
    let C = SIMD2<Float>(0.05, -0.02)
    let yaw: Float = 20 * .pi / 180
    let a2 = SIMD2<Float>(cos(yaw), sin(yaw)), n2 = SIMD2<Float>(-a2.y, a2.x)
    let A = SIMD3<Float>(a2.x, 0, a2.y), N = SIMD3<Float>(n2.x, 0, n2.y)
    // 桨系里的坐标：x 沿展向，s 横向，y 相对板面
    func local(_ p: SIMD3<Float>) -> SIMD3<Float> {
        let q = p - SIMD3(C.x, py, C.y)
        return SIMD3(simd_dot(q, A), q.y, simd_dot(q, N))
    }
    func boxHit(_ o: SIMD3<Float>, _ d: SIMD3<Float>, lo: SIMD3<Float>, hi: SIMD3<Float>) -> Float? {
        var t0: Float = 0, t1 = Float.greatestFiniteMagnitude
        for k in 0..<3 {
            if abs(d[k]) < 1e-9 { if o[k] < lo[k] || o[k] > hi[k] { return nil }; continue }
            var ta = (lo[k] - o[k]) / d[k], tb = (hi[k] - o[k]) / d[k]
            if ta > tb { swap(&ta, &tb) }
            t0 = max(t0, ta); t1 = min(t1, tb)
            if t0 > t1 { return nil }
        }
        return t0 > 1e-4 ? t0 : nil
    }
    func render(_ cam: GuideCamera, roll: Float = 0) -> (rgb: [UInt8], depth: [Float]) {
        let gw = 320, gh = 240, dw = 256, dh = 192
        let o = local(cam.position)
        func trace(_ worldDir: SIMD3<Float>) -> (SIMD3<Float>, Float) {
            let d = SIMD3(simd_dot(worldDir, A), worldDir.y, simd_dot(worldDir, N))
            var best: (Float, SIMD3<Float>) = (Float.greatestFiniteMagnitude, SIMD3(205, 200, 190))
            if let t = boxHit(o, d, lo: SIMD3(-R, h - 0.004, -0.012), hi: SIMD3(R, h + 0.004, 0.012)), t < best.0 { best = (t, SIMD3(125, 126, 130)) }
            if let t = boxHit(o, d, lo: SIMD3(-0.012, 0, -0.012), hi: SIMD3(0.012, h - 0.004, 0.012)), t < best.0 { best = (t, SIMD3(30, 150, 60)) }
            if d.y < 0 { let t = -o.y / d.y; if t < best.0 { best = (t, SIMD3(40, 40, 40)) } }
            // 墙：离桨心 0.6 m、对着相机的竖直平面
            let back = -simd_normalize(SIMD3(o.x, 0, o.z))
            let denom = simd_dot(d, back)
            if denom > 1e-6 { let t = (0.6 - simd_dot(o, back)) / denom; if t > 0, t < best.0 { best = (t, SIMD3(205, 200, 190)) } }
            return (best.1, best.0 * simd_dot(worldDir, cam.forward))      // 沿光轴的深度，与 ARKit 相同
        }
        let gc = cam.scaled(toWidth: gw, height: gh), dc = cam.scaled(toWidth: dw, height: dh)
        var rgb = [UInt8](repeating: 0, count: gw * gh * 3)
        for v in 0..<gh {
            for u in 0..<gw {
                // 每格 3×3 取样求平均，与 GuideColour.rgbGrid 相同
                var acc = SIMD3<Float>(0, 0, 0)
                for j in 0..<3 { for i in 0..<3 {
                    let ray = gc.ray(u: Float(u) - 0.5 + (Float(i) + 0.5) / 3, v: Float(v) - 0.5 + (Float(j) + 0.5) / 3)
                    acc += trace(ray).0
                } }
                acc /= 9
                rgb[3 * (v * gw + u)] = UInt8(acc.x); rgb[3 * (v * gw + u) + 1] = UInt8(acc.y); rgb[3 * (v * gw + u) + 2] = UInt8(acc.z)
            }
        }
        var depth = [Float](repeating: 0, count: dw * dh)
        for v in 0..<dh { for u in 0..<dw { depth[v * dw + u] = trace(dc.ray(u: Float(u), v: Float(v))).1 } }
        return (rgb, depth)
    }
    func look(az: Float, el: Float, dist: Float, roll: Float = 0) -> GuideCamera {
        let loc = PropLocation(centre: SIMD3(C.x, py + h, C.y), axis: A, radius: R, detections: 0)
        var cam = lookAtCamera(loc, az: az, el: el, distance: dist)
        cam = GuideCamera(transform: cam.transform, fx: 1450, fy: 1450, cx: 959.5, cy: 719.5, width: 1920, height: 1440)
        if roll != 0 {
            let r = roll * .pi / 180
            let c0 = cam.transform.columns.0, c1 = cam.transform.columns.1
            cam.transform.columns.0 = cos(r) * c0 + sin(r) * c1
            cam.transform.columns.1 = -sin(r) * c0 + cos(r) * c1
        }
        return cam
    }
    func run(_ view: LocateView, az: Float, el: Float, dist: Float, roll: Float = 0, centreErr: SIMD2<Float> = .zero)
        -> Result<ProfileMeasurement, ProfileFailure>? {
        let cam = look(az: az, el: el, dist: dist, roll: roll)
        let img = render(cam)
        guard let s = ProfileSampler(rgb: img.rgb, width: 320, height: 240, camera: cam, depth: img.depth, depthWidth: 256,
                                     depthHeight: 192, planeY: py) else { return nil }
        return view == .front ? PropProfiler.front(s, centre: C + centreErr, axis: a2, radius: R, prior: 0.10)
                              : PropProfiler.end(s, centre: C + centreErr, axis: a2, radius: R, prior: 0.10)
    }
    func desc(_ r: Result<ProfileMeasurement, ProfileFailure>?) -> String {
        switch r {
        case .success(let m)?:
            return String(format: "中间 %.1f、上沿 %.1f、下沿 %.1f mm，%d 条线", m.mid * 1000, m.top * 1000, m.bottom * 1000, m.lines.count)
                + (m.width.map { String(format: "，宽 %.1f mm", $0 * 1000) } ?? "")
        case .failure(let e)?: return "失败 \(e.rawValue)"
        case nil: return "没有结果"
        }
    }
    func mid(_ r: Result<ProfileMeasurement, ProfileFailure>?) -> Float? { if case .success(let m)? = r { return m.mid }; return nil }
    let f1 = run(.front, az: 90, el: 15, dist: 0.35)
    let f2 = run(.front, az: 265, el: 8, dist: 0.30, roll: 12)
    let f3 = run(.front, az: 100, el: 22, dist: 0.40, centreErr: SIMD2(0.004, -0.004))
    // 桨心在量的平面法向上偏 δ 时，中间高度偏 δ·tanθ（这里 δ 约 5.1 mm、θ 22°，约 2 mm）
    check([f1, f2].allSatisfy { mid($0).map { abs($0 - h) <= 0.0012 } ?? false } && (mid(f3).map { abs($0 - h) <= 0.003 } ?? false),
          "低角度合成画面，正前方：真值 90.0 mm。仰角 15°「\(desc(f1))」；对面仰角 8°、手机转 12°「\(desc(f2))」；仰角 22°、桨心偏 5.7 mm「\(desc(f3))」")
    let e1 = run(.end, az: 0, el: 12, dist: 0.35)
    let e2 = run(.end, az: 185, el: 15, dist: 0.40, roll: -8)
    func width(_ r: Result<ProfileMeasurement, ProfileFailure>?) -> Float? { if case .success(let m)? = r { return m.width }; return nil }
    check([e1, e2].allSatisfy { (mid($0).map { abs($0 - h) <= 0.002 } ?? false) && (width($0).map { abs($0 - 0.024) <= 0.003 } ?? false) },
          "低角度合成画面，一端：真值中间 90.0 mm、宽 24 mm。仰角 12°「\(desc(e1))」；对面一端仰角 15°、手机转 −8°「\(desc(e2))」")
}

/// 细柱、镜面支撑物与桨倾斜的合成检查（2026-10-03，Andy 定翻面时用镀铬笔帽架桨）。
/// 场景：板面上一根直径 12 mm、紧贴桨毂下方的镀铬圆柱（带一条 2.5 mm 厚的金属夹子），上面架着桨（长方体，半宽 12 mm、厚 8 mm）
/// 和毂（直径 20 mm、高 12 mm），桨的中间离板面 68 mm；板面画 iPad 的黑底和白板黑格，后面一堵浅色的墙。
/// 镀铬面按镜面反射取颜色：反射方向朝下取板面或桌面的颜色，朝上取墙的颜色，对着灯（上方一处）或对着相机（闪光灯）是白色高光。
/// LiDAR 在镀铬面上三种情况都试：量到表面、量到镜子里的东西（深度偏远）、没有返回；深度图做 5×5 平均，模拟 LiDAR 在边上把前后混在一起。
/// 桨可以绕弦向（一片叶尖高、一片低）或绕展向歪。
/// 覆盖图只认合格板位姿的判定（GuideLogic.boardGate，2026-10-25）：没解过、旧了、标记不够、残差超都不计入，边界值计入。
func boardGateChecks() {
    func g(_ s: BoardSight?, now: Double = 10) -> (ok: Bool, reason: String?) { GuideLogic.boardGate(sight: s, now: now) }
    check(!g(nil).ok && (g(nil).reason ?? "").contains("没有解出"), "板位姿判定：还没有解过板位姿时不计入，提示说没有解出")
    check(!g(BoardSight(time: 9.3, markers: 30, rmsPx: 3)).ok, "板位姿判定：最近一次解在 0.7 秒前（超过 0.6 秒）不计入")
    check(g(BoardSight(time: 9.5, markers: 30, rmsPx: 3)).ok, "板位姿判定：0.5 秒内解出 30 个标记、3 px 计入")
    let few = g(BoardSight(time: 10, markers: 3, rmsPx: 3))
    check(!few.ok && (few.reason ?? "").contains("足够的标记"), "板位姿判定：只有 3 个标记不计入，提示说看不到足够的标记")
    check(g(BoardSight(time: 10, markers: 4, rmsPx: 8)).ok, "板位姿判定：正好 4 个标记、8 px 计入（门槛含边界）")
    let bad = g(BoardSight(time: 10, markers: 20, rmsPx: 8.1))
    check(!bad.ok && (bad.reason ?? "").contains("不准"), "板位姿判定：残差 8.1 px 超门槛不计入，提示说位姿不准")
    check(!g(BoardSight(time: 10, markers: 0, rmsPx: .infinity)).ok, "板位姿判定：解不出（0 个标记、残差无穷大）不计入")
    check(GuideLogic.boardGate(sight: BoardSight(time: 10, markers: 5, rmsPx: 5), now: 10, minMarkers: 6, maxRmsPx: 4).ok == false
          && GuideLogic.boardGate(sight: BoardSight(time: 10, markers: 5, rmsPx: 5), now: 10, minMarkers: 5, maxRmsPx: 5).ok,
          "板位姿判定：门槛可调（6 个 / 4 px 不过，5 个 / 5 px 过）")
    var st = GuideStatus(); st.boardPoseOK = false
    if let d = try? JSONEncoder().encode(st), var obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] {
        obj["boardPoseOK"] = nil
        let old = (try? JSONSerialization.data(withJSONObject: obj)).flatMap { try? JSONDecoder().decode(GuideStatus.self, from: $0) }
        check(old != nil && old?.boardPoseOK == nil, "板位姿判定：状态里 boardPoseOK 可缺省（旧版手机发来的状态也能解码）")
    } else { check(false, "板位姿判定：状态能编码") }
}

/// board_gate_v1 的逐帧判定文件（2026-11-20）：Core/Tests/run_board_gate_replay.sh 或流水线 board_gate.py 的逐帧输出，frames[] 里
/// frame_index、ok、reason、n_markers、rms_px。返回 frame_index → 判定结果。
func loadBoardGateV1(_ path: String) throws -> [Int: BoardGateOutcome] {
    let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
    var out: [Int: BoardGateOutcome] = [:]
    for r in j["frames"] as! [[String: Any]] {
        guard let fi = (r["frame_index"] as? NSNumber)?.intValue, r["error"] == nil else { continue }
        let reason = (r["reason"] as? String).flatMap { BoardGateReason(rawValue: $0) }
        out[fi] = BoardGateOutcome(reason: reason, markers: (r["n_markers"] as? NSNumber)?.intValue ?? 0, rmsPx: (r["rms_px"] as? NSNumber)?.doubleValue)
    }
    return out
}

/// board_gate_v1 的提示与 meta.json（2026-11-20）：按原因给方向，残差超门槛不再说“离近一点”；板模式新会话的 meta.json 写 board_gate。
func boardGateV1Checks() {
    let few = GuideLogic.boardGateHint(BoardGateOutcome(reason: .fewMarkers, markers: 2, rmsPx: nil), el: 50)
    check(few.contains("2 个") && few.contains("多进画面") && !few.contains("镜头略朝下"), "board_gate_v1 提示：高仰角标记不够，让标记板多进画面")
    let fewLow = GuideLogic.boardGateHint(BoardGateOutcome(reason: .fewMarkers, markers: 0, rmsPx: nil), el: 15)
    check(fewLow.contains("镜头略朝下") && fewLow.contains("40 cm"), "board_gate_v1 提示：低仰角标记不够，说镜头略朝下、板在画面下部、离桨心约 40 cm")
    let below = GuideLogic.boardGateHint(BoardGateOutcome(reason: .fewMarkers, markers: 3, rmsPx: nil), el: 45, boardBelowFrame: true)
    check(below.contains("下沿以外") && below.contains("镜头略朝下"), "board_gate_v1 提示：板落到画面下沿以外时说出来")
    let rms = GuideLogic.boardGateHint(BoardGateOutcome(reason: .rmsExceeded, markers: 30, rmsPx: 5.2), el: 40)
    check(rms.contains("5.2") && rms.contains("门槛 4") && rms.contains("慢") && !rms.contains("离近"), "board_gate_v1 提示：残差超门槛说拿稳、慢一点，不说离近一点")
    check(GuideLogic.boardGateHint(BoardGateOutcome(reason: .cameraBelowBoard, markers: 30, rmsPx: 2), el: -3).contains("低于板面")
          && GuideLogic.boardGateHint(BoardGateOutcome(reason: .pnpFailed, markers: 6, rmsPx: nil), el: 40).contains("解不出"),
          "board_gate_v1 提示：相机在板下方、PnP 失败各有说法")
    check(GuideLogic.boardGateName == "board_gate_v1" && GuideLogic.boardGateMaxRmsPx == 4.0 && GuideLogic.boardGateMinMarkers == 4
          && BoardGateSpec.v1.inset_mm == 0.22, "board_gate_v1 常数：4.0 px、4 个标记、向内偏差 0.22 mm")
    let m = SessionMeta.make(propModel: "APC 11x5", route: .rear, notes: "", device: "d", osVersion: "o", poseSource: .board)
    let m0 = SessionMeta.make(propModel: "APC 11x5", route: .rear, notes: "", device: "d", osVersion: "o")
    if let d = try? JSONEncoder().encode(m), let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
       let d0 = try? JSONEncoder().encode(m0), let obj0 = try? JSONSerialization.jsonObject(with: d0) as? [String: Any],
       let back = try? JSONDecoder().decode(SessionMeta.self, from: d) {
        let g = obj["board_gate"] as? [String: Any]
        check(g?["name"] as? String == "board_gate_v1" && (g?["max_rms_px"] as? NSNumber)?.doubleValue == 4.0 && obj0["board_gate"] == nil
              && back.board_gate == .v1, "meta.json：板模式新会话写 board_gate（board_gate_v1），不用板的会话不写，解码后不变")
    } else { check(false, "meta.json：能编码解码") }
    let old = #"{"session_id":"x","pose_source":"board","setup":"tabletop"}"#
    check((try? JSONDecoder().decode(SessionMeta.self, from: Data(old.utf8)))?.board_gate == nil, "meta.json：旧会话没有 board_gate 也能解码")
}

func slenderSupportChecks() {
    let py: Float = -0.30, h: Float = 0.068, R: Float = 0.1397
    let C = SIMD2<Float>(0.05, -0.02)
    let yaw: Float = 20 * .pi / 180
    let a2 = SIMD2<Float>(cos(yaw), sin(yaw)), n2 = SIMD2<Float>(-a2.y, a2.x)
    let A = SIMD3<Float>(a2.x, 0, a2.y), N = SIMD3<Float>(n2.x, 0, n2.y)
    enum Lidar: String { case surface = "量到表面", mirror = "量到镜中像", none = "没有返回" }
    struct Scene { var chord: Float = 0; var span: Float = 0; var lidar: Lidar = .surface; var name = ""; var cap = true; var blur = true; var pattern = true }
    // 板系里的坐标：x 沿展向，y 相对板面，z 横向
    func local(_ v: SIMD3<Float>, point: Bool) -> SIMD3<Float> {
        let q = point ? v - SIMD3(C.x, py, C.y) : v
        return SIMD3(simd_dot(q, A), q.y, simd_dot(q, N))
    }
    func rot(_ sc: Scene) -> simd_float3x3 {
        // 先绕展向（x）转 span，再绕横向（z）转 chord：chord > 0 时 +x 那片叶尖高
        let c = sc.chord * .pi / 180, s = sc.span * .pi / 180
        let rz = simd_float3x3(columns: (SIMD3(cos(c), sin(c), 0), SIMD3(-sin(c), cos(c), 0), SIMD3(0, 0, 1)))
        let rx = simd_float3x3(columns: (SIMD3(1, 0, 0), SIMD3(0, cos(s), sin(s)), SIMD3(0, -sin(s), cos(s))))
        return rz * rx
    }
    func box(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ lo: SIMD3<Float>, _ hi: SIMD3<Float>) -> (Float, SIMD3<Float>)? {
        var t0: Float = 0, t1 = Float.greatestFiniteMagnitude, nrm = SIMD3<Float>(0, 1, 0)
        for k in 0..<3 {
            if abs(d[k]) < 1e-9 { if o[k] < lo[k] || o[k] > hi[k] { return nil }; continue }
            var ta = (lo[k] - o[k]) / d[k], tb = (hi[k] - o[k]) / d[k]
            var sgn: Float = -1
            if ta > tb { swap(&ta, &tb); sgn = 1 }
            if ta > t0 { t0 = ta; nrm = .zero; nrm[k] = sgn }
            t1 = min(t1, tb)
            if t0 > t1 { return nil }
        }
        return t0 > 1e-4 ? (t0, nrm) : nil
    }
    // 竖直（沿 y）圆柱，轴过原点
    func cyl(_ o: SIMD3<Float>, _ d: SIMD3<Float>, r: Float, y0: Float, y1: Float) -> (Float, SIMD3<Float>)? {
        var best: (Float, SIMD3<Float>)?
        let a = d.x * d.x + d.z * d.z, b = 2 * (o.x * d.x + o.z * d.z), c = o.x * o.x + o.z * o.z - r * r
        if a > 1e-12 {
            let disc = b * b - 4 * a * c
            if disc >= 0 {
                for t in [(-b - disc.squareRoot()) / (2 * a), (-b + disc.squareRoot()) / (2 * a)] where t > 1e-4 {
                    let p = o + t * d
                    if p.y >= y0, p.y <= y1 { best = (t, simd_normalize(SIMD3(p.x, 0, p.z))); break }
                }
            }
        }
        for (yc, ny) in [(y1, Float(1)), (y0, Float(-1))] where abs(d.y) > 1e-9 {
            let t = (yc - o.y) / d.y
            guard t > 1e-4 else { continue }
            let p = o + t * d
            if p.x * p.x + p.z * p.z <= r * r, best.map({ t < $0.0 }) ?? true { best = (t, SIMD3(0, ny, 0)) }
        }
        return best
    }
    // 板面：屏幕区（265 × 199 mm）黑底，中间 230 × 174 mm 白板，8 × 6 个 22 mm 黑格（间距 28 mm）；屏幕外是深灰的桌面
    func floorColour(_ q: SIMD3<Float>) -> SIMD3<Float> {
        guard abs(q.x) <= 0.1326, abs(q.z) <= 0.0996 else { return SIMD3(40, 40, 40) }
        guard abs(q.x) <= 0.115, abs(q.z) <= 0.087 else { return SIMD3(12, 12, 12) }
        let i = ((q.x / 0.028) + 4).rounded(.down), j = ((q.z / 0.028) + 3).rounded(.down)
        let xc = (i - 3.5) * 0.028, zc = (j - 2.5) * 0.028
        return abs(q.x - xc) <= 0.011 && abs(q.z - zc) <= 0.011 ? SIMD3(20, 20, 20) : SIMD3(235, 235, 235)
    }
    let lampDir = simd_normalize(SIMD3<Float>(0.3, 0.9, 0.25))
    func wallT(_ o: SIMD3<Float>, _ d: SIMD3<Float>, back: SIMD3<Float>) -> Float? {
        let denom = simd_dot(d, back)
        guard denom > 1e-6 else { return nil }
        let t = (0.6 - simd_dot(o, back)) / denom
        return t > 0 ? t : nil
    }
    /// 视线（板系）最先碰到的东西：颜色与沿视线的距离（LiDAR 用；没有返回时为 −1）。
    func trace(_ o: SIMD3<Float>, _ d: SIMD3<Float>, _ sc: Scene, back: SIMD3<Float>) -> (SIMD3<Float>, Float) {
        let Ri = rot(sc).transpose
        let pc = SIMD3<Float>(0, h, 0)
        let op = Ri * (o - pc), dp = Ri * d
        var bestT = Float.greatestFiniteMagnitude, bestCol = SIMD3<Float>(205, 200, 190)
        var chrome: SIMD3<Float>?
        if let (t, _) = box(op, dp, SIMD3(-R, -0.004, -0.012), SIMD3(R, 0.004, 0.012)), t < bestT { bestT = t; bestCol = SIMD3(125, 126, 130) }
        if let (t, _) = cyl(op, dp, r: 0.010, y0: -0.006, y1: 0.006), t < bestT { bestT = t; bestCol = SIMD3(118, 119, 123) }
        // 笔帽：直径 12 mm，从板面到毂底；夹子：横向 6 到 8.5 mm、宽 4 mm，毂下 12 到 50 mm
        if sc.cap, let (t, n) = cyl(o, d, r: 0.006, y0: 0, y1: h - 0.006), t < bestT { bestT = t; chrome = n }
        if sc.cap, let (t, n) = box(o, d, SIMD3(-0.002, h - 0.050, 0.006), SIMD3(0.002, h - 0.012, 0.0085)), t < bestT { bestT = t; chrome = n }
        if d.y < 0 { let t = -o.y / d.y; if t < bestT { bestT = t; bestCol = sc.pattern ? floorColour(o + t * d) : SIMD3(40, 40, 40); chrome = nil } }
        if let t = wallT(o, d, back: back), t < bestT { bestT = t; bestCol = SIMD3(205, 200, 190); chrome = nil }
        guard let n = chrome else { return (bestCol, bestT) }
        // 镀铬：镜面反射
        let p = o + bestT * d
        let r = d - 2 * simd_dot(d, n) * n
        var env = SIMD3<Float>(205, 200, 190), tEnv: Float = 3
        if simd_dot(r, -d) > cos(Float(6) * .pi / 180) { env = SIMD3(250, 250, 250) }          // 对着相机：闪光灯的高光
        else if simd_dot(r, lampDir) > cos(Float(10) * .pi / 180) { env = SIMD3(255, 255, 255) } // 灯的高光
        else if r.y < -1e-4 { tEnv = -p.y / r.y; env = floorColour(p + tEnv * r) }
        else if let t = wallT(p, r, back: back) { tEnv = t }
        let col = 0.82 * env + SIMD3<Float>(12, 12, 14)
        switch sc.lidar {
        case .surface: return (col, bestT)
        case .mirror: return (col, bestT + min(tEnv, 3))
        case .none: return (col, -1)
        }
    }
    func render(_ cam: GuideCamera, _ sc: Scene) -> (rgb: [UInt8], depth: [Float]) {
        let gw = 320, gh = 240, dw = 256, dh = 192
        let o = local(cam.position, point: true)
        let back = -simd_normalize(SIMD3(o.x, 0, o.z))
        let gc = cam.scaled(toWidth: gw, height: gh), dc = cam.scaled(toWidth: dw, height: dh)
        var rgb = [UInt8](repeating: 0, count: gw * gh * 3)
        for v in 0..<gh {
            for u in 0..<gw {
                var acc = SIMD3<Float>(0, 0, 0)
                for j in 0..<3 { for i in 0..<3 {
                    let ray = gc.ray(u: Float(u) - 0.5 + (Float(i) + 0.5) / 3, v: Float(v) - 0.5 + (Float(j) + 0.5) / 3)
                    acc += trace(o, local(ray, point: false), sc, back: back).0
                } }
                acc /= 9
                for c in 0..<3 { rgb[3 * (v * gw + u) + c] = UInt8(max(0, min(255, acc[c]))) }
            }
        }
        var raw = [Float](repeating: 0, count: dw * dh)
        for v in 0..<dh { for u in 0..<dw {
            let ray = dc.ray(u: Float(u), v: Float(v))
            let t = trace(o, local(ray, point: false), sc, back: back).1
            raw[v * dw + u] = t > 0 ? t * simd_dot(ray, cam.forward) : 0
        } }
        // 5×5 平均（只平均有返回的格）：LiDAR 在物体边上把前后的深度混在一起
        var depth = raw
        if sc.blur { for v in 0..<dh { for u in 0..<dw {
            var sum: Float = 0, cnt: Float = 0
            for y in max(0, v - 2)...min(dh - 1, v + 2) { for x in max(0, u - 2)...min(dw - 1, u + 2) where raw[y * dw + x] > 0 {
                sum += raw[y * dw + x]; cnt += 1
            } }
            depth[v * dw + u] = raw[v * dw + u] > 0 && cnt > 0 ? sum / cnt : 0
        } } }
        return (rgb, depth)
    }
    let truthLoc = PropLocation(centre: SIMD3(C.x, py + h, C.y), axis: A, radius: R, detections: 0)
    func look(az: Float, el: Float, dist: Float) -> GuideCamera {
        let cam = lookAtCamera(truthLoc, az: az, el: el, distance: dist)
        return GuideCamera(transform: cam.transform, fx: 1450, fy: 1450, cx: 959.5, cy: 719.5, width: 1920, height: 1440)
    }
    func profile(_ view: LocateView, az: Float, el: Float, dist: Float, _ sc: Scene, centre: SIMD2<Float>, axis: SIMD2<Float>,
                 prior: Float?) -> Result<ProfileMeasurement, ProfileFailure>? {
        let cam = look(az: az, el: el, dist: dist)
        let img = render(cam, sc)
        guard let s = ProfileSampler(rgb: img.rgb, width: 320, height: 240, camera: cam, depth: img.depth, depthWidth: 256,
                                     depthHeight: 192, planeY: py) else { return nil }
        return view == .front ? PropProfiler.front(s, centre: centre, axis: axis, radius: R, prior: prior)
                              : PropProfiler.end(s, centre: centre, axis: axis, radius: R, prior: prior)
    }
    func desc(_ r: Result<ProfileMeasurement, ProfileFailure>?) -> String {
        switch r {
        case .success(let m)?:
            return String(format: "%.1f mm（%d 条线%@）", m.mid * 1000, m.lines.count,
                          m.view == .front ? String(format: "，倾斜 %+.1f°", m.tiltDeg) : "")
        case .failure(let e)?: return "失败 \(e.rawValue)"
        case nil: return "没有结果"
        }
    }
    func mid(_ r: Result<ProfileMeasurement, ProfileFailure>?) -> Float? { if case .success(let m)? = r { return m.mid }; return nil }
    // 1. 单帧测量：正前方三处、一端两处，先验高度故意偏高 7 mm
    let fronts: [(Float, Float, Float)] = [(90, 12, 0.40), (268, 8, 0.36), (100, 20, 0.45)]
    let ends: [(Float, Float, Float)] = [(0, 10, 0.42), (182, 14, 0.45)]
    let scenes = [Scene(name: "不歪"), Scene(chord: 4, name: "绕弦向歪 4°"), Scene(span: 4, name: "绕展向歪 4°"),
                  Scene(chord: -4, span: 3, name: "绕弦向 −4°、绕展向 3°"), Scene(chord: 4, lidar: .mirror, name: "绕弦向歪 4°"),
                  Scene(chord: 4, lidar: .none, name: "绕弦向歪 4°"), Scene(chord: 6, name: "绕弦向歪 6°")]
    for sc in scenes {
        let fr = fronts.map { profile(.front, az: $0.0, el: $0.1, dist: $0.2, sc, centre: C, axis: a2, prior: h + 0.007) }
        let er = ends.map { profile(.end, az: $0.0, el: $0.1, dist: $0.2, sc, centre: C, axis: a2, prior: h + 0.007) }
        // 正前方每一处都要量成；一端的叶尖在画面里只有几个像素，单帧不一定量得成，要求至少一处量成、量成的都在 3 mm 以内
        let ok = fr.allSatisfy { mid($0).map { abs($0 - h) <= 0.003 } ?? false } && er.contains { mid($0) != nil }
            && er.allSatisfy { mid($0).map { abs($0 - h) <= 0.003 } ?? true }
        let text = "细柱镀铬支撑物合成画面（\(sc.name)，LiDAR \(sc.lidar.rawValue)），真值中间 68.0 mm：正前方 "
            + fr.map(desc).joined(separator: "；") + "；一端 " + er.map(desc).joined(separator: "；")
        // 歪 6° 只作记录：正前方量得成，一端两处单帧都量不成（远处叶尖比近处低 29 mm，见 DESIGN.md §13.36）
        if sc.chord >= 6 { print("记录  " + text) } else { check(ok, text) }
    }
    // 2. 整个定位：正上方（构造的板与中线）→ 正前方 4 次、一端 3 次（合成画面）→ 定下，中间高度误差不超过 3 mm
    let cb = C + 0.003 * n2
    func settle(_ sc: Scene) -> (BoardPropLocator, String) {
        var L = BoardPropLocator(nominalRadius: R)
        L.requireEnd = true     // 合成画面检查一端的量法（采集时默认不要求一端）
        for i in 0..<10 {
            let t = Float(i) * 36 * .pi / 180, u: Float = 70 * .pi / 180
            let cam = SIMD3<Float>(C.x + 0.45 * cos(u) * cos(t), py + h + 0.45 * sin(u), C.y + 0.45 * cos(u) * sin(t))
            let b = BoardSighting(camera: cam, centre: cb, planeY: py, longDir: a2, long: 0.230, short: 0.174, sizePlaneY: py,
                                  hull: [], threshold: 0, fill: 0.4)
            let y = py + h
            let p1 = SIMD3<Float>(C.x + 0.07 * a2.x, y, C.y + 0.07 * a2.y), p2 = SIMD3<Float>(C.x - 0.07 * a2.x, y, C.y - 0.07 * a2.y)
            let t1 = SIMD3<Float>(C.x + 0.13 * a2.x, y, C.y + 0.13 * a2.y), t2 = SIMD3<Float>(C.x - 0.13 * a2.x, y, C.y - 0.13 * a2.y)
            let l = PropLineSighting(camera: cam, ray1: p1 - cam, ray2: p2 - cam, tip1: t1 - cam, tip2: t2 - cam,
                                     point: .zero, dir: .zero, lengthPx: 100, widthPx: 10, areaCells: 500)
            L.add(board: b, line: l, column: h - 0.012, time: Double(i) * 0.25)     // LiDAR 在架高的桨上量得偏低
        }
        var log: [String] = []
        var t = 3.0
        for (az, el, dist) in [(90, 12, 0.40), (92, 14, 0.42), (88, 10, 0.38), (95, 16, 0.45)] as [(Float, Float, Float)] {
            guard let f = L.workingFrame() else { break }
            let r = profile(.front, az: az, el: el, dist: dist, sc, centre: f.centre, axis: f.axis, prior: f.height)
            log.append("正前方 " + desc(r))
            if case .success(var m)? = r { m.time = t; m.el = el; L.add(measurement: m) }
            t += 0.25
        }
        t = 6.0
        // 一端：在两端各站一会儿，每 0.25 秒一拍（手机上拿稳 2 秒有 8 拍）
        for (az, el, dist) in [(2, 10, 0.42), (178, 12, 0.45), (-5, 8, 0.40), (0, 11, 0.43), (181, 9, 0.41), (3, 13, 0.44)] as [(Float, Float, Float)] {
            guard let f = L.workingFrame() else { break }
            let r = profile(.end, az: az, el: el, dist: dist, sc, centre: f.centre, axis: f.axis, prior: f.height)
            log.append("一端 " + desc(r))
            if case .success(var m)? = r { m.time = t; m.el = el; L.add(measurement: m) }
            t += 0.25
        }
        return (L, log.joined(separator: "；"))
    }
    for sc in [Scene(name: "不歪"), Scene(chord: 4, name: "绕弦向歪 4°"), Scene(span: 4, name: "绕展向歪 4°"),
               Scene(chord: 4, lidar: .mirror, name: "绕弦向歪 4°"), Scene(chord: 4, lidar: .none, name: "绕弦向歪 4°")] {
        let (L, log) = settle(sc)
        let err = L.heightAboveBoard.map { abs($0 - h) * 1000 }
        let tilt = L.frontRecent.map { $0.tiltDeg }.sorted()
        check(L.settled && (err.map { $0 <= 3 } ?? false),
              String(format: "细柱镀铬支撑物合成定位（%@，LiDAR %@）：%@；定下的中间高度 %@，误差 %@；正前方量到的倾斜中位 %@",
                     sc.name, sc.lidar.rawValue, L.settled ? "定下" : "没有定下",
                     L.heightAboveBoard.map { String(format: "%.1f mm", $0 * 1000) } ?? "—", err.map { String(format: "%.1f mm", $0) } ?? "—",
                     tilt.isEmpty ? "—" : String(format: "%+.1f°", tilt[tilt.count / 2])) + "。逐次：" + log)
    }
}

/// 用真实回放保存的检测逐个检验定位，便于单独检查从错误位置恢复。
/// --locator-trace <JSON> --start-at <秒>：从该时刻开始交给定位；不重算高度或检测。
/// --expect-radius <最小毫米> <最大毫米> --expect-reanchors <次数>：明确验收范围。
func locatorTraceCheck(_ path: String) throws {
    let args = CommandLine.arguments
    func option(_ key: String) -> String? {
        guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
        return args[i + 1]
    }
    let start = Double(option("--start-at") ?? "0") ?? 0
    let rows = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [[String: Any]]
    var locator = PropLocator()
    var loc: PropLocation?
    func xyz(_ row: [String: Any], _ key: String) -> SIMD3<Float> {
        let v = (row[key] as! [NSNumber]).map { $0.floatValue }
        return SIMD3(v[0], v[1], v[2])
    }
    if let path = option("--seed-coverage") {
        // coverage 只有位置汇总，没有当时各次检测；这里只恢复它记录的线段，明确区分与原帧回放。
        let coverage = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
        let saved = coverage["location"] as! [String: Any]
        let c = xyz(saved, "centre_world_m"), axis = xyz(saved, "axis_world")
        let radius = (saved["radius_est_m"] as! NSNumber).floatValue
        let seed = PropDetection(centre: c, end1: c + radius * axis, end2: c - radius * axis,
                                 areaCells: 200, elongation: 10, solidity: 1, sTable: 0, sObject: 0)
        for _ in 0..<locator.minDetections { locator.add(seed) }
        loc = locator.location()
        print(String(format: "用 coverage 记录的线段初始化，半径 %.3f mm；这不是对原检测帧的重建", radius * 1000))
    }
    for row in rows where (row["t"] as! NSNumber).doubleValue >= start && row["decision"] as? String != "height_sampling" {
        let d = PropDetection(centre: xyz(row, "centre"), end1: xyz(row, "end1"), end2: xyz(row, "end2"), areaCells: 200,
                              elongation: (row["elongation"] as! NSNumber).floatValue,
                              solidity: (row["solidity"] as! NSNumber).floatValue, sTable: 0, sObject: 0)
        let oldAnchor = locator.anchor
        let changes = locator.reanchored
        locator.add(d)
        if let next = locator.location() {
            if oldAnchor == nil || changes != locator.reanchored {
                print(String(format: "检测记录定位事件 t=%.3f frame=%d %@ 半径=%.3f mm", (row["t"] as! NSNumber).doubleValue,
                             (row["frame"] as! NSNumber).intValue, oldAnchor == nil ? "lock" : "reanchor", next.radius * 1000))
            }
            loc = next
        }
    }
    check(loc != nil, "检测记录结束时已有位置")
    if let loc = loc { print(String(format: "检测记录最终半径 %.3f mm，重新固定 %d 次", loc.radius * 1000, locator.reanchored)) }
    if let i = args.firstIndex(of: "--expect-radius"), i + 2 < args.count,
       let lo = Float(args[i + 1]), let hi = Float(args[i + 2]) {
        check(loc != nil && loc!.radius * 1000 >= lo && loc!.radius * 1000 <= hi, "检测记录半径在 \(lo) 至 \(hi) mm 内")
    }
    if let value = option("--expect-reanchors"), let n = Int(value) {
        check(locator.reanchored == n, "重新固定次数应为 \(n)，实际 \(locator.reanchored)")
    }
}

/// 板模式回放：按 GuideEngine 的节奏（定位前与暂定位置时每 0.25 秒一次，定下后不再找）调用 BoardGuide.step。
func boardReplay(_ dir: URL) throws {
    let args = CommandLine.arguments
    func option(_ key: String) -> String? {
        guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
        return args[i + 1]
    }
    let frames = try loadFrames(dir)
    let rgb = try Data(contentsOf: dir.appendingPathComponent("rgb.bin"), options: .mappedIfSafe)
    let depthData = try Data(contentsOf: dir.appendingPathComponent("depth.bin"), options: .mappedIfSafe)
    let confData = try Data(contentsOf: dir.appendingPathComponent("conf.bin"), options: .mappedIfSafe)
    let ref = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("reference.json"))) as! [String: Any]
    let gw = frames[0].gridW, gh = frames[0].gridH, dw = frames[0].depthW, dh = frames[0].depthH
    var radius = (ref["R_nominal_m"] as? NSNumber)?.floatValue
    if let m = option("--prop-model") { radius = GuideLogic.nominalRadius(fromModel: m) }
    print("板模式回放 \(frames.count) 帧，小图 \(gw)×\(gh)，深度 \(dw)×\(dh)；标称半径 " + (radius.map { String(format: "%.1f mm", $0 * 1000) } ?? "未知"))
    func rgbGrid(_ k: Int) -> [UInt8] { [UInt8](rgb[(k * gw * gh * 3)..<((k + 1) * gw * gh * 3)]) }
    func depth(_ k: Int) -> [Float] {
        depthData.withUnsafeBytes { raw in
            Array(UnsafeBufferPointer(start: raw.baseAddress!.advanced(by: k * dw * dh * 4).assumingMemoryBound(to: Float.self), count: dw * dh))
        }
    }
    func conf(_ k: Int) -> [UInt8] { [UInt8](confData[(k * dw * dh)..<((k + 1) * dw * dh)]) }
    func xyz(_ p: SIMD3<Float>) -> [Float] { [p.x, p.y, p.z] }

    var guide = BoardGuide(board: .ipad13, nominalRadius: radius)
    // --no-end-view：旧会话拍摄时没有专门从一端看，作对照时不要求一端通过（采集时一直要求）
    // 2026-10-04 起采集时默认不要求一端（Andy 定只用正上方和正前方两步）；--require-end 打开一端作对照，--no-end-view 保留为无操作
    if args.contains("--require-end") { guide.locator.requireEnd = true; print("对照：定下要求一端通过（--require-end）") }
    if args.contains("--no-end-view") { print("--no-end-view：现在默认就不要求一端，这个选项不再起作用") }
    // --board-anchors 文件：每帧的 ArUco 板位姿（dump_guide_testdata.py --board-anchors 导出，与手机端 BoardAnchorSolver 同样在 1/4 灰度图上解），
    // 按手机的节奏交给 BoardGuide.step 重新锚定（2026-10-04）。不给时按没有求解器处理：用小图找到的整块板重新锚定。
    // --no-reanchor：对照，不重新锚定（改前的做法：定下后框固定在世界系里）。
    var anchorsBySource: [Int: BoardAnchorSighting] = [:]
    let noReanchor = args.contains("--no-reanchor")
    if let path = option("--board-anchors") {
        let arr = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [[String: Any]]
        func v3(_ a: Any?) -> SIMD3<Float> { let x = (a as! [NSNumber]).map { $0.floatValue }; return SIMD3(x[0], x[1], x[2]) }
        for a in arr {
            let k = (a["source_index"] as! NSNumber).intValue
            anchorsBySource[k] = BoardAnchorSighting(time: 0, origin: v3(a["origin"]), xAxis: v3(a["x_axis"]), normal: v3(a["normal"]),
                                                     markers: (a["markers"] as! NSNumber).intValue, rmsPx: (a["rms_px"] as! NSNumber).floatValue)
        }
        guide.locator.anchorExpected = true
        print("板位姿文件 \(arr.count) 帧（重新锚定用）")
    }
    if noReanchor { guide.locator.anchorNear = -1; guide.locator.anchorConfirmWindow = -1; print("对照：不重新锚定（--no-reanchor）") }
    // --plane-guess-offset 米：把投影平面的初值故意挪开，检验板面高度未知时按亮块大小反推的那一路
    let guessOffset = Float(option("--plane-guess-offset") ?? "0") ?? 0
    var table = TableHeightEstimator()
    var tracker = CoverageTracker()
    var location: PropLocation?
    var lastDetect = -1.0
    var firstAt: Double?, settledAt: Double?
    var settledLoc: PropLocation?
    var settledBase: PropLocation?      // 参照世界系里的（与板面高度同一个世界系，2026-10-04）
    var tried = 0, boardsSeen = 0, linesSeen = 0, partialLines = 0, linesAfterKnown = 0, linesRelaxed = 0
    var failuresByKind: [String: Int] = [:]
    var rows: [[String: Any]] = []
    var measurements: [[String: Any]] = []
    var refineEvents: [(t: Double, mid: Float)] = []
    var lastHint = ""
    var hintLog: [(t: Double, step: Int, hint: String)] = []
    func px(_ p: SIMD2<Float>) -> [Float] { [p.x, p.y] }
    func lineDict(_ l: ProfileLine) -> [String: Any] {
        ["offset": l.offset, "low": l.low, "high": l.high, "low_px": px(l.lowPx), "high_px": px(l.highPx),
         "from_px": px(l.fromPx), "to_px": px(l.toPx), "contrast": l.contrast, "colour_only": l.colourOnly]
    }
    let t0 = Date()
    var inputsAfterSettled = 0
    // 覆盖图只认合格板位姿（2026-10-25，Andy 定）：给了板位姿文件时与 GuideEngine 相同，一帧要在最近 0.6 秒内有一次解出 ≥ 4 个标记、RMS ≤ 8 px 的
    // 板位姿才计入；板位姿按手机的节奏（位置一出现起每 0.25 秒）查导出文件，查不到记 0 个标记。没给文件时照旧（没有依据可判）。
    // --no-board-gate：对照，不按板位姿判定（2026-10-25 之前的覆盖统计），用来比较改前改后各圈的覆盖
    let gateOn = guide.locator.anchorExpected && !args.contains("--no-board-gate")
    if guide.locator.anchorExpected, !gateOn { print("对照：覆盖统计不按板位姿判定（--no-board-gate，改前的做法）") }
    var lastSight: BoardSight?
    var gateCounted = 0, gateSkipped = 0, gateSkippedProvisional = 0
    var gateReasons: [String: Int] = [:]
    // --board-gate-v1 文件（2026-11-20）：按 board_gate_v1 逐帧判定，一帧本身判定合格才计入，代替上面 0.6 秒内就近的旧规则；
    // 与引擎相同，只判定按视角能计入的帧、两次至少隔 boardGateInterval（保存的帧约每秒 10 帧，基本每帧都判定）
    let v1Table = try option("--board-gate-v1").map { try loadBoardGateV1($0) } ?? [:]
    let v1On = !v1Table.isEmpty && !args.contains("--no-board-gate")
    if v1On { print("覆盖图按 board_gate_v1 逐帧判定：判定文件 \(v1Table.count) 帧") }
    var lastV1T = -Double.infinity, v1NotEvaluated = 0
    let v1BoardInterval = GuideEngine(propModel: "").boardGateInterval
    for (k, f) in frames.enumerated() where f.tracked {
        if let loc = location {
            let a = GuideLogic.assess(camera: f.camera, location: loc, radius: radius ?? loc.radius, blurPx: f.blurPx,
                                      raised: (guide.locator.usedHeight ?? 0) >= 0.02)
            tracker.raised = (guide.locator.usedHeight ?? 0) >= 0.02
            var gate = gateOn && !v1On ? GuideLogic.boardGate(sight: lastSight, now: f.t) : (ok: true, reason: nil)
            if v1On {
                if a.qualifies || a.countable, f.t - lastV1T >= v1BoardInterval - 1e-6, let o = v1Table[f.sourceIndex] {
                    lastV1T = f.t
                    gate = (o.ok, o.ok ? nil : GuideLogic.boardGateHint(o, el: a.el))
                } else {
                    gate = (false, "（没有轮到判定）")
                    if a.qualifies { v1NotEvaluated += 1 }
                }
            }
            // 覆盖统计按参照世界系（相机位置减去当时的平移、参照里的桨的位置），与 GuideEngine 相同（2026-10-04）
            if a.qualifies {
                if gate.ok {
                    tracker.add(position: f.camera.position - guide.locator.shift, location: guide.locator.baseLocation ?? loc)
                    gateCounted += 1
                } else {
                    gateSkipped += 1
                    if guide.locator.provisional { gateSkippedProvisional += 1 }
                    let key = gate.reason.map { String($0.prefix(12)) } ?? "?"
                    gateReasons[key, default: 0] += 1
                }
            }
            if !guide.locator.provisional { lastHint = gate.ok ? GuideLogic.hint(grid: tracker.grid, view: a) : (gate.reason ?? "") }   // 位置暂定时界面显示第 1、2 步的提示
        }
        // 与 GuideEngine 相同的节奏：定位前与暂定时每 0.25 秒；定下后相机仰角 22° 以下也是 0.25 秒（修正中间高度），否则 1 秒
        // 2026-10-03 起：定下后只有正前方、仰角低于 refineMaxEl 的帧才取小图与深度（每 0.25 秒），桌面高度直方图不再累计
        let low = location.map { $0.viewAngles(from: f.camera.position).el < 22 } ?? false
        let settledNow = guide.locator.settled
        // 2026-10-04：参照定住（正上方通过）以后每 0.25 秒一拍重新锚定，与 GuideEngine 相同
        let anchoring = guide.locator.referenceFrozen && !noReanchor
        let interval = location == nil || guide.locator.provisional || low || anchoring ? 0.25 : 1.0
        guard f.t - lastDetect >= interval else { continue }
        lastDetect = f.t
        var wantRGB = true
        if settledNow {     // 这一拍照样占掉，但不是低角度正前方就不取彩色小图（有板位姿来源时；没有时每拍都取，找整块板重新锚定）
            let lv = guide.lowView(camera: f.camera.position)
            wantRGB = (lv?.view == .front && (lv?.el ?? 90) < guide.locator.refineMaxEl) || (anchoring && !guide.locator.anchorExpected)
            if !wantRGB && !(anchoring && guide.locator.anchorExpected) { continue }
        }
        if settledNow, wantRGB { inputsAfterSettled += 1 }      // 定下后取小图与深度的次数（2026-10-03）
        if !settledNow { table.add(depth: depth(k), conf: conf(k), width: dw, height: dh, camera: f.camera) }
        if !guide.locator.settled { tried += 1 }
        let wasSettled = guide.locator.settled
        let guess = BoardGuide.planeGuess(depth: depth(k), width: dw, height: dh, camera: f.camera) + guessOffset
        var anchor: BoardAnchorSighting?
        if anchoring, var a = anchorsBySource[f.sourceIndex] { a.time = f.t; anchor = a }
        // 与 GuideEngine 相同：位置一出现就按拍解板位姿，记下这一次的结果给覆盖判定（2026-10-25）
        if gateOn, location != nil || anchoring {
            let a = anchorsBySource[f.sourceIndex]
            lastSight = BoardSight(time: f.t, markers: a?.markers ?? 0, rmsPx: a?.rmsPx ?? .infinity)
        }
        let baseBefore = guide.locator.baseLocation, provBefore = guide.locator.provisional
        let st = guide.step(rgb: wantRGB ? rgbGrid(k) : [], width: gw, height: gh, camera: f.camera, planeGuess: guess,
                            depth: depth(k), depthWidth: dw, depthHeight: dh, time: f.t, anchor: anchor)
        // 只是重新锚定（参照世界系里的位置没变、暂定与否没变）：不逐条打印
        let shiftOnly = guide.locator.baseLocation == baseBefore && guide.locator.provisional == provBefore
        if let m = st.measurement {
            var md: [String: Any] = ["frame": k, "source_index": f.sourceIndex, "t": f.t, "view": m.view.rawValue,
                                     "settled": wasSettled, "mid": m.mid, "top": m.top, "bottom": m.bottom,
                                     "spread": m.spread, "az": m.az, "el": m.el, "distance": m.distance, "tilt_deg": m.tiltDeg,
                                     "lines": m.lines.map(lineDict)]
            if let w = m.width { md["width"] = w }
            if let wl = m.widthLine { md["width_line"] = lineDict(wl) }
            measurements.append(md)
        }
        if settledAt != nil, guide.locator.refineUpdates > refineEvents.count, let loc = guide.locator.baseLocation {
            refineEvents.append((f.t, loc.centre.y - (guide.locator.planeY ?? 0)))
        }
        var row: [String: Any] = ["frame": k, "source_index": f.sourceIndex, "t": f.t, "hint": st.hint, "plane_guess": guess]
        if let v = st.view { row["view"] = v.rawValue }
        if let e = st.profileFailure { row["profile_failure"] = e.rawValue }
        if let e = st.failure { failuresByKind[e.rawValue, default: 0] += 1; row["failure"] = e.rawValue }
        if st.partial { partialLines += 1; row["partial"] = true }
        if st.line != nil, guide.locator.boardKnown { linesAfterKnown += 1 }
        if let o = st.outline { row["outline_world"] = o.map(xyz) }
        if let loc = guide.locator.location {
            row["box_corners"] = GuideLogic.boxCorners(loc, radius: radius ?? loc.radius).map(xyz)
            row["box_centre"] = xyz(loc.centre)
            row["box_provisional"] = guide.locator.provisional
        }
        row["shift"] = xyz(guide.locator.shift)
        if anchor != nil { row["anchor_given"] = true }
        if hintLog.last?.hint != st.hint { hintLog.append((f.t, st.step, st.hint)) }
        if let b = st.board {
            boardsSeen += 1
            row["board_centre_xz"] = [b.centre.x, b.centre.y]; row["board_plane_y_used"] = b.planeY
            row["board_long_short_m"] = [b.long, b.short]; row["threshold"] = b.threshold; row["fill"] = b.fill
            if let sy = b.sizePlaneY { row["board_plane_y_from_size"] = sy }
            row["hull_px"] = b.hull.map { [$0.x, $0.y] }
        }
        if let l = st.line {
            linesSeen += 1
            if l.satCap > guide.detector.maxPropSaturation { linesRelaxed += 1 }
            row["line_point_px"] = [l.point.x, l.point.y]; row["line_dir_px"] = [l.dir.x, l.dir.y]
            row["line_sat_cap"] = l.satCap
            row["line_length_px"] = l.lengthPx; row["line_width_px"] = l.widthPx
        }
        if let c = st.column { row["lidar_column_m"] = c }
        row["step"] = st.step
        if st.locationChanged, shiftOnly, let loc = guide.locator.location, location != nil {
            location = loc          // 只是重新锚定（平移变了）：不逐条打印，覆盖统计按参照世界系，不重算
        } else if st.locationChanged, let loc = guide.locator.location {
            if location == nil { firstAt = f.t }
            if !guide.locator.provisional, settledAt == nil { settledAt = f.t; settledLoc = loc; settledBase = guide.locator.baseLocation }
            print(String(format: "定位事件 t=%.2f frame=%d %@ 桨心 (%.1f, %.1f, %.1f) mm 半径 %.1f mm%@", f.t, k,
                         guide.locator.provisional ? "暂定" : "定下", loc.centre.x * 1000, loc.centre.y * 1000, loc.centre.z * 1000,
                         loc.radius * 1000, guide.locator.note.map { "；" + $0 } ?? ""))
            location = loc
            tracker.relocate(guide.locator.baseLocation ?? loc)
            row["event"] = guide.locator.provisional ? "provisional" : "settled"
        }
        if location == nil || guide.locator.provisional { lastHint = st.hint }
        rows.append(row)
    }
    let elapsed = Date().timeIntervalSince(t0)
    let L = guide.locator
    print(String(format: "回放用时 %.2f s；找了 %d 次，看到整块板 %d 次，分出桨的中线 %d 次（其中板没有完整进画面、在投影的板外形里分出 %d 次；暖光下放宽饱和度上限后分出 %d 次）",
                 elapsed, tried, boardsSeen, linesSeen, partialLines, linesRelaxed))
    let whyText = BoardDetectFailure.allCases.compactMap { e in failuresByKind[e.rawValue].map { "\(e.rawValue) \($0) 次" } }
    print("找板失败的原因：" + (whyText.isEmpty ? "没有失败" : whyText.joined(separator: "，"))
          + String(format: "；失败时手机离板面太近（<%.0f cm）%d 次、太远（>%.0f cm）%d 次", guide.closeLimit * 100, guide.tooCloseCount,
                   guide.farLimit * 100, guide.tooFarCount))
    print("板已知之后分出的中线 \(linesAfterKnown) 次；投影范围里找了 \(guide.partialAttempts) 次，方向与已有中线差 20° 以上没用的 \(guide.partialRejectedByDirection) 次；LiDAR 高度样本 \(guide.locator.columnCount) 个")
    func at(_ t: Double?) -> String { t.map { String(format: "%.1f", $0) } ?? "—" }
    print("三个视角：正上方通过在第 \(at(L.topPassedAt)) 秒，正前方第 \(at(L.frontPassedAt)) 秒，一端第 \(at(L.endPassedAt)) 秒；"
          + "低角度测量次数 \(guide.profileAttempts)，失败 \(guide.profileFailures)；有效：正前方 \(L.frontValid) 次、一端 \(L.endValid) 次")
    print(String(format: "一端等待：在一端的位置上累计 %.1f 秒、量了 %d 次；", L.endDwell, L.endAttempts)
          + (L.endTimedOut ? String(format: "第 %.1f 秒等满 %.0f 秒，一端没量到，按正前方的结果定下（中间高度 %.1f mm）", L.endTimedOutAt ?? -1, L.endTimeout,
                                    (L.heightAboveBoard ?? 0) * 1000) : "没有超时"))
    print("正前方各竖线失败的原因（每次 16 条）：\(guide.lineFailures.sorted { $0.key < $1.key })")
    let mm = { (v: Float?) -> String in v.map { String(format: "%.1f mm", $0 * 1000) } ?? "—" }
    print("正前方量到的中间高度 \(mm(L.frontHeight))（通过时最近 \(L.frontNeeded) 次：\(L.frontRecent.map { String(format: "%.1f", $0.mid * 1000) }.joined(separator: "、"))）；"
          + "一端中间高度 \(mm(L.endHeight))、宽度 \(mm(L.endWidth))"
          + (L.frontTilt.map { String(format: "；正前方量到桨绕弦向倾斜 %+.2f°", $0) } ?? ""))
    let fronts = measurements.filter { ($0["view"] as? String) == "front" && ($0["settled"] as? Bool) == false }
    if !fronts.isEmpty {
        let mids = fronts.compactMap { $0["mid"] as? Float }.sorted(), tops = fronts.compactMap { $0["top"] as? Float }.sorted()
        let bots = fronts.compactMap { $0["bottom"] as? Float }.sorted()
        print(String(format: "定下前所有有效的正前方测量 %d 次：中间高度中位 %.1f mm（一成 %.1f、九成 %.1f），上沿中位 %.1f、下沿中位 %.1f mm",
                     mids.count, mids[mids.count / 2] * 1000, mids[mids.count / 10] * 1000, mids[(mids.count * 9) / 10] * 1000,
                     tops[tops.count / 2] * 1000, bots[bots.count / 2] * 1000))
    }
    let refines = measurements.filter { ($0["settled"] as? Bool) == true }
    if !refines.isEmpty {
        let mids = refines.compactMap { $0["mid"] as? Float }.sorted()
        print(String(format: "定下后低角度（仰角 %.0f° 以下）的正前方测量 %d 次：中间高度中位 %.1f mm（一成 %.1f、九成 %.1f）；修正 %d 次",
                     L.refineMaxEl, mids.count, mids[mids.count / 2] * 1000, mids[mids.count / 10] * 1000, mids[(mids.count * 9) / 10] * 1000,
                     L.refineUpdates) + refineEvents.map { String(format: "（第 %.1f 秒改为 %.1f mm）", $0.t, $0.mid * 1000) }.joined())
    }
    print("提示的变化（秒、步骤、提示），共 \(hintLog.count) 次：")
    for (i, e) in hintLog.enumerated() where i < 14 || i >= hintLog.count - 4 {
        print(String(format: "  %5.1f  第 %d 步  ", e.t, e.step) + e.hint)
    }
    print("定下后取小图与深度 \(inputsAfterSettled) 次（与 GuideEngine 的节奏相同）")
    print(String(format: "重新锚定（%@）：板位姿 %d 次，接受 %d 次（其中跳变确认 %d 次），门槛不过 %d 次，离现在的平移太远、等确认 %d 次；最大平移 %.1f mm，结束时平移 (%.1f, %.1f, %.1f) mm；修正用了锚定 1 秒以内的测量，锚定旧了没用的 %d 次",
                 L.anchorExpected ? "ArUco 板位姿" : "小图找到的整块板", L.anchorSightings, L.anchorAccepted, L.anchorJumps, L.anchorRejectedGate,
                 L.anchorRejectedFar, L.anchorMaxShift * 1000, L.shift.x * 1000, L.shift.y * 1000, L.shift.z * 1000, L.refineStale))
    print("第一次定位在第 " + (firstAt.map { String(format: "%.1f", $0) } ?? "—") + " 秒，三个视角都通过、定下在第 "
          + (settledAt.map { String(format: "%.1f", $0) } ?? "—") + " 秒（时间从会话第一帧算起）")
    if let s0 = settledBase ?? settledLoc, let py = L.planeY {
        print(String(format: "定下时：桨心 (%.1f, %.1f, %.1f) mm，中间高度比板面高 %.1f mm", s0.centre.x * 1000, s0.centre.y * 1000,
                     s0.centre.z * 1000, (s0.centre.y - py) * 1000))
    }
    let tableY = table.height
    if let py = L.planeY { print(String(format: "板面高度（按板的尺寸）%.1f mm；LiDAR 桌面 %@，板面比它高 %@", py * 1000,
                                        tableY.map { String(format: "%.1f mm", $0 * 1000) } ?? "—",
                                        tableY.map { String(format: "%.1f mm", (py - $0) * 1000) } ?? "—")) }
    if let c = L.centre { print(String(format: "板中心 (%.1f, %.1f) mm（世界 x、z）", c.x * 1000, c.y * 1000)) }
    if let f = L.lastFit {
        print(String(format: "中线一致性（只作核对）：%.1f mm（相对板面），离散 %.2f mm，桨轴偏离板中心 %.1f mm，视线斜率范围 %.2f，与 20 mm 外候选相差 %.2f mm，用了 %d 条中线",
                     f.height * 1000, f.score * 1000, f.offset * 1000, f.viewSpread, f.separation * 1000, f.inliers))
    }
    if !L.columns.isEmpty {
        let s = L.columns.sorted()
        print(String(format: "LiDAR 在板中心上方量到的高度（相对板面，九成分位）：中位 %.1f mm，一成 %.1f、九成 %.1f，共 %d 次",
                     s[s.count / 2] * 1000, s[s.count / 10] * 1000, s[(s.count * 9) / 10] * 1000, s.count))
    }
    if let path = option("--board-trace") {
        func orNull(_ v: Any?) -> Any { v ?? NSNull() }
        var out: [String: Any] = ["rows": rows, "settled_at": orNull(settledAt), "first_at": orNull(firstAt),
                                  "board_plane_y": orNull(L.planeY), "table_y": orNull(tableY), "summary": guide.summary(),
                                  "measurements": measurements]
        if let loc = location {
            let r = radius ?? loc.radius
            out["location"] = ["centre": xyz(loc.centre), "axis": xyz(loc.axis), "radius": loc.radius,
                               "box_radius": r, "corners": GuideLogic.boxCorners(loc, radius: r).map(xyz)]
        }
        let data = try JSONSerialization.data(withJSONObject: out, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: URL(fileURLWithPath: path))
    }
    if let path = option("--profile-scan") {
        // 逐帧低角度测量（不经过多帧定位）：按回放结束时的板与桨（暂定或定下的位置），每一帧在正前方或一端的范围里就量一次，
        // 写成与 --board-trace 的 measurements 同样的格式，统计与画叠加图用。
        var g = guide
        var out: [[String: Any]] = []
        var stats: [String: Int] = [:]
        // --profile-dump 输出.json --dump-frames a,b,…：这几帧逐条竖线的取样点（画面位置、是否前景、颜色），画叠加图用
        var attempts: [[Any]] = []
        let dumpFrames = Set((option("--dump-frames") ?? "").split(separator: ",").compactMap { Int($0) })
        var dump: [[String: Any]] = []
        for (k, f) in frames.enumerated() where f.tracked {
            guard let lv = g.lowView(camera: f.camera.position), let view = lv.view else { continue }
            var samples: [[String: Any]] = []
            if dumpFrames.contains(k) {
                g.onSamples = { uv, fg, col in
                    samples.append(["uv": uv.map { [$0.x, $0.y] }, "fg": fg, "col": col.map { [$0.x, $0.y, $0.z] }])
                }
            } else { g.onSamples = nil }
            defer {
                if dumpFrames.contains(k) {
                    dump.append(["frame": k, "t": f.t, "view": view.rawValue, "el": lv.el, "az": lv.az, "samples": samples,
                                 "reasons": (g.lastDiagnostics?.reasons ?? [:]).map { [$0.key.rawValue, $0.value] }])
                }
            }
            guard let r = g.measure(view, rgb: rgbGrid(k), width: gw, height: gh, camera: f.camera, depth: depth(k), depthWidth: dw,
                                    depthHeight: dh, angles: (lv.az, lv.el, lv.distance), time: f.t) else { continue }
            switch r {
            case .success: attempts.append([f.t, view.rawValue, "ok", lv.el])
            case .failure(let e): attempts.append([f.t, view.rawValue, e.rawValue, lv.el])
            }
            switch r {
            case .success(let m):
                stats[view.rawValue + "_ok", default: 0] += 1
                var md: [String: Any] = ["frame": k, "source_index": f.sourceIndex, "t": f.t, "view": m.view.rawValue, "settled": false,
                                         "mid": m.mid, "top": m.top, "bottom": m.bottom, "spread": m.spread, "az": m.az, "el": m.el,
                                         "distance": m.distance, "blur": f.blurPx ?? -1, "tilt_deg": m.tiltDeg,
                                         "lines": m.lines.map(lineDict)]
                if let w = m.width { md["width"] = w }
                if let wl = m.widthLine { md["width_line"] = lineDict(wl) }
                out.append(md)
            case .failure(let e):
                stats[view.rawValue + "_" + e.rawValue, default: 0] += 1
            }
        }
        print("逐帧低角度测量：\(stats.sorted { $0.key < $1.key })")
        if let dp = option("--profile-dump") {
            try JSONSerialization.data(withJSONObject: dump).write(to: URL(fileURLWithPath: dp))
        }
        print("逐帧低角度测量里正前方各竖线失败的原因：\(g.lineFailures.sorted { $0.key < $1.key })")
        for v in ["front", "end"] {
            let mids = out.filter { ($0["view"] as! String) == v }.map { $0["mid"] as! Float }.sorted()
            if !mids.isEmpty {
                print(String(format: "  %@：%d 帧，中间高度中位 %.1f mm（一成 %.1f、九成 %.1f）", v, mids.count, mids[mids.count / 2] * 1000,
                             mids[mids.count / 10] * 1000, mids[(mids.count * 9) / 10] * 1000))
                if v == "front" {
                    let tl = out.filter { ($0["view"] as! String) == v }.map { $0["tilt_deg"] as! Float }.sorted()
                    print(String(format: "  front：各竖线中点拟合的桨绕弦向倾斜中位 %+.2f°（一成 %+.2f、九成 %+.2f）", tl[tl.count / 2],
                                 tl[tl.count / 10], tl[(tl.count * 9) / 10]))
                }
            }
        }
        var o: [String: Any] = ["measurements": out, "board_plane_y": L.planeY ?? 0, "summary": guide.summary()]
        o["attempts"] = attempts
        if let loc = location { o["location"] = ["centre": xyz(loc.centre), "axis": xyz(loc.axis), "radius": loc.radius] }
        try JSONSerialization.data(withJSONObject: o, options: [.sortedKeys]).write(to: URL(fileURLWithPath: path))
    }
    if args.contains("--board-scan") {
        // 逐帧找板与中线（不经过多帧定位），看每一帧找不找得到；有 --board-truth 时按真值板面量板中心的逐帧误差
        let truth = option("--board-truth").map { $0.split(separator: ",").compactMap { Float($0) } }
        let det = BoardDetector(board: .ipad13)
        var n = 0, nb = 0, nl = 0, np = 0, npOK = 0
        var errs: [Float] = []
        var missed: [Int] = []
        var why: [String: Int] = [:]
        var whyMarks: [String: [Int]] = [:]
        // --board-scan-dump 输出.json：逐帧找到的板（板中心、按尺寸反推的板面高度、长边方向），核对重新锚定用的板的精度（2026-10-04）
        let scanDumpPath = option("--board-scan-dump")
        var scanRows: [[String: Any]] = []
        for (k, f) in frames.enumerated() where f.tracked {
            n += 1
            let py = truth.flatMap { $0.count == 3 ? $0[1] : nil } ?? L.planeY ?? tableY ?? -0.3
            let luma = BoardDetector.luma(rgbGrid(k), count: gw * gh)
            let (found, marks) = det.detectBoardDiagnosed(luma: luma, width: gw, height: gh, camera: f.camera, planeY: py)
            guard case .success(let b) = found else {
                missed.append(f.sourceIndex)
                if case .failure(let e) = found { why[e.rawValue, default: 0] += 1; whyMarks[e.rawValue, default: []].append(marks) }
                // 板已知（回放结束时的板中心、板面与长边方向）：投影的板外形里能不能分出中线、方向能不能通过
                if let region = guide.projectedBoard(f.camera, gw, gh) {
                    np += 1
                    if let l = det.detectPropLine(rgb: rgbGrid(k), luma: luma, width: gw, height: gh, camera: f.camera, region: region),
                       guide.acceptsPartial(l) { npOK += 1 }
                }
                continue
            }
            nb += 1
            if scanDumpPath != nil {
                var r: [String: Any] = ["frame": k, "source_index": f.sourceIndex, "t": f.t, "camera": xyz(f.camera.position),
                                        "plane_y_used": b.planeY, "centre_xz": [b.centre.x, b.centre.y], "long_dir": [b.longDir.x, b.longDir.y],
                                        "long": b.long, "short": b.short]
                if let sy = b.sizePlaneY { r["size_plane_y"] = sy; let c = b.centre(atY: sy); r["centre_xz_at_size_plane"] = [c.x, c.y] }
                scanRows.append(r)
            }
            if det.detectPropLine(rgb: rgbGrid(k), luma: luma, width: gw, height: gh, camera: f.camera, board: b) != nil { nl += 1 }
            if let t = truth, t.count == 3 { errs.append(simd_length(b.centre - SIMD2(t[0], t[2])) * 1000) }
        }
        print(String(format: "逐帧：追踪正常的 %d 帧里找到板 %d 帧（%.0f%%），分出中线 %d 帧", n, nb, 100 * Float(nb) / Float(max(n, 1)), nl))
        for (k, v) in whyMarks.sorted(by: { $0.key < $1.key }) where v.contains(where: { $0 >= 0 }) {
            let m = v.filter { $0 >= 0 }.sorted()
            print("  \(k)：亮块里像标记的暗块数 最少 \(m.first!)、一成 \(m[m.count / 10])、中位 \(m[m.count / 2])、九成 \(m[(m.count * 9) / 10])、最多 \(m.last!)（\(m.count) 帧）")
        }
        print("逐帧没找到板的原因：\(why)；其中按回放结束时已知的板投影、在板外形范围里分出方向相符的中线 \(npOK)/\(np) 帧")
        if !errs.isEmpty {
            let e = errs.sorted()
            print(String(format: "逐帧板中心与真值（按真值板面投影）：中位 %.1f mm，九成 %.1f mm，最大 %.1f mm", e[e.count / 2], e[(e.count * 9) / 10], e.last!))
        }
        if !missed.isEmpty { print("没找到板的帧（原帧号）：" + missed.prefix(40).map(String.init).joined(separator: ",")) }
        if let p = scanDumpPath {
            try JSONSerialization.data(withJSONObject: scanRows, options: [.sortedKeys]).write(to: URL(fileURLWithPath: p))
        }
    }
    if option("--expect-no-board") != nil || args.contains("--expect-no-board") {
        // 画面里没有板的会话：一次都不能认成板，也不能定位
        check(location == nil && boardsSeen == 0, "没有板的会话：没有定位，看到板 \(boardsSeen) 次（找了 \(tried) 次）")
        return
    }
    if let v = option("--expect-provisional-by"), let lim = Double(v) {
        check(firstAt != nil && firstAt! <= lim, "第一次暂定位置不晚于第 \(v) 秒（" + (firstAt.map { String(format: "%.1f", $0) } ?? "—") + "）")
    }
    if let v = option("--expect-settled-by"), let lim = Double(v) {
        check(settledAt != nil && settledAt! <= lim, "三个视角都通过、定下不晚于第 \(v) 秒（" + (settledAt.map { String(format: "%.1f", $0) } ?? "—") + "）")
    }
    guard let loc = location else {
        print("最后一句提示：" + lastHint)
        check(false, "板模式回放结束时没有定位")
        return
    }
    let raise = tableY.map { (L.baseLocation ?? loc).centre.y - $0 }
    print(String(format: "桨的位置：桨心 (%.1f, %.1f, %.1f) mm，比板面高 %.1f mm、比 LiDAR 桌面高 %@，展向与世界 X 轴夹角 %.1f°，半径 %.1f mm，%@",
                 loc.centre.x * 1000, loc.centre.y * 1000, loc.centre.z * 1000, (L.usedHeight ?? -1) * 1000,
                 raise.map { String(format: "%.1f mm", $0 * 1000) } ?? "—", atan2(loc.axis.z, loc.axis.x) * 180 / .pi,
                 loc.radius * 1000, L.provisional ? "暂定" : "三个视角都通过、已定下"))
    // 验收（2026-10-03）：定下时的中间高度、水平位置，与离线按掩码求的值、旧版手机定的位置比
    if let v = option("--expect-mid-mm"), let e = Float(v) {
        let tol = Float(option("--mid-tol-mm") ?? "5") ?? 5
        let got = (settledBase ?? settledLoc).flatMap { s0 in L.planeY.map { (s0.centre.y - $0) * 1000 } }
        check(got.map { abs($0 - e) <= tol } ?? false,
              String(format: "定下时的中间高度与 %.1f mm 相差不超过 %.0f mm（%@）", e, tol, got.map { String(format: "%.1f mm", $0) } ?? "没有定下"))
        let fin = ((L.baseLocation ?? loc).centre.y - (L.planeY ?? 0)) * 1000
        print(String(format: "结束时的中间高度 %.1f mm，与 %.1f mm 差 %.1f mm", fin, e, fin - e))
    }
    if let v = option("--expect-xz-mm") {
        let t = v.split(separator: ",").compactMap { Float($0) }
        let tol = Float(option("--xz-tol-mm") ?? "5") ?? 5
        if t.count == 2, let s0 = settledBase ?? settledLoc {
            let d = simd_length(SIMD2(s0.centre.x * 1000, s0.centre.z * 1000) - SIMD2(t[0], t[1]))
            check(d <= tol, String(format: "定下时的水平位置与 (%.1f, %.1f) mm 相差不超过 %.0f mm（%.1f mm）", t[0], t[1], tol, d))
        } else {
            check(false, "定下时的水平位置：没有定下")
        }
    }
    if let v = option("--board-truth") {
        let t = v.split(separator: ",").compactMap { Float($0) }
        if t.count == 3, let c = L.centre, let py = L.planeY {
            let dBoard = simd_length(c - SIMD2(t[0], t[2])) * 1000
            let dProp = simd_length(SIMD2(loc.centre.x, loc.centre.z) - SIMD2(t[0], t[2])) * 1000
            print(String(format: "与 ArUco 真值比：板中心相差 %.1f mm（水平），桨心相差 %.1f mm，板面高度相差 %.1f mm", dBoard, dProp, (py - t[1]) * 1000))
            let maxErr = Float(option("--max-centre-err-mm") ?? "10") ?? 10
            check(dBoard <= maxErr, String(format: "板中心与 ArUco 解出的板中心相差不超过 %.0f mm（%.1f mm）", maxErr, dBoard))
            check(abs(py - t[1]) <= 0.005, String(format: "板面高度与 ArUco 解出的相差不超过 5 mm（%.1f mm）", (py - t[1]) * 1000))
        }
    }
    if let v = option("--expected-raise-mm"), let e = Float(v), let r = raise {
        check(abs(r * 1000 - e) <= 10, String(format: "桨比桌面高 %.0f ± 10 mm，得到 %.1f mm", e, r * 1000))
    }
    if args.contains("--allow-provisional") {
        print(L.provisional ? "位置仍是暂定（这次按 --allow-provisional 不算失败）" : "三个视角都通过、已定下")
    } else {
        check(!L.provisional, "三个视角都通过、位置已定下（不是暂定）")
    }
    let gateTotal = gateCounted + gateSkipped
    if v1On {
        print(String(format: "覆盖图按 board_gate_v1 逐帧判定：按视角本可计入的 %d 帧里计入 %d 帧、不计入 %d 帧（%.1f%%；其中没轮到判定 %d、位置暂定时 %d 帧）；不计入的原因：%@",
                     gateTotal, gateCounted, gateSkipped, 100 * Double(gateSkipped) / Double(max(gateTotal, 1)), v1NotEvaluated, gateSkippedProvisional,
                     gateReasons.sorted { $0.value > $1.value }.map { "\($0.key)… \($0.value)" }.joined(separator: "，")))
    } else if gateOn {
        print(String(format: "覆盖图只认合格板位姿：按视角本可计入的 %d 帧里计入 %d 帧、不计入 %d 帧（%.1f%%；其中位置暂定时 %d 帧）；不计入的原因：%@",
                     gateTotal, gateCounted, gateSkipped, 100 * Double(gateSkipped) / Double(max(gateTotal, 1)), gateSkippedProvisional,
                     gateReasons.sorted { $0.value > $1.value }.map { "\($0.key)… \($0.value)" }.joined(separator: "，")))
    } else if !guide.locator.anchorExpected {
        print("没有给板位姿文件（--board-anchors），覆盖统计没有按板位姿判定，与改前相同")
    }
    print("结束时各圈各格的帧数（顺序同覆盖图，一格要 \(tracker.grid.minFrames) 帧）：" + zip(CoverageGrid.bands, tracker.grid.counts).map { "\($0.name) \($1)" }.joined(separator: "；"))
    if let v = option("--max-board-skipped-frac"), let lim = Double(v) {
        let frac = Double(gateSkipped) / Double(max(gateTotal, 1))
        check((gateOn || v1On) && frac <= lim, String(format: "因没有合格板位姿不计入覆盖的帧不超过 %.0f%%（%.1f%%，%d/%d）", 100 * lim, 100 * frac, gateSkipped, gateTotal))
    }
    if args.contains("--expect-rings-full") {
        let missing = tracker.grid.requiredBands.filter { tracker.grid.missingDegrees(band: $0) > 0 }
        check(missing.isEmpty, "结束时要求的各圈方位 360° 都有计入的帧（" + tracker.grid.summaryText + "）")
    }
    print("结束时：" + tracker.grid.summaryText + "（模糊≤5 像素）")
    print("最后一句提示：" + lastHint)
}

/// 板模式经过 GuideEngine 整个走一遍（手机端与 Mac 端实时接收用的就是它）：检查发出的状态里有步骤、提示和板外形，
/// 结束时的 summary（写进 coverage.json）里有各种失败原因的次数和两侧视角。找桨在引擎自己的队列上做，这里每帧之后等它做完。
/// --board-engine [--prop-model 型号]
func boardEngineReplay(_ dir: URL) throws {
    let args = CommandLine.arguments
    let frames = try loadFrames(dir)
    let rgb = try Data(contentsOf: dir.appendingPathComponent("rgb.bin"), options: .mappedIfSafe)
    let depthData = try Data(contentsOf: dir.appendingPathComponent("depth.bin"), options: .mappedIfSafe)
    let confData = try Data(contentsOf: dir.appendingPathComponent("conf.bin"), options: .mappedIfSafe)
    let gw = frames[0].gridW, gh = frames[0].gridH, dw = frames[0].depthW, dh = frames[0].depthH
    let model = args.firstIndex(of: "--prop-model").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil } ?? "APC 11x5"
    let engine = GuideEngine(propModel: model, board: .ipad13)
    let initial = engine.initialStatus()
    check(initial.step == 1 && initial.hint == BoardGuide.startHint, "引擎：开始时的状态是第 1 步：「\(initial.hint)」")
    let lock = NSLock()
    var statuses: [(t: Double, st: GuideStatus)] = []
    var now = 0.0
    engine.onStatus = { st in lock.lock(); statuses.append((now, st)); lock.unlock() }
    var located: PropLocation?
    engine.onLocated = { loc in located = loc }
    // --board-anchors：引擎设上求解器（按这一帧的时刻查 Python 导出的 ArUco 板位姿，代替 App 里在灰度图上解），检查引擎按拍要灰度图、
    // 只在低角度正前方要彩色小图、重新锚定后状态里的桨心跟着板走（2026-10-04）
    var anchorsByTime: [Double: BoardAnchorSighting] = [:]
    var reanchorEvents = 0
    if let i = args.firstIndex(of: "--board-anchors"), i + 1 < args.count {
        let arr = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: args[i + 1]))) as! [[String: Any]]
        let tOf = Dictionary(uniqueKeysWithValues: frames.map { ($0.sourceIndex, $0.t) })
        func v3(_ a: Any?) -> SIMD3<Float> { let x = (a as! [NSNumber]).map { $0.floatValue }; return SIMD3(x[0], x[1], x[2]) }
        for a in arr {
            guard let t = tOf[(a["source_index"] as! NSNumber).intValue] else { continue }
            anchorsByTime[t] = BoardAnchorSighting(time: t, origin: v3(a["origin"]), xAxis: v3(a["x_axis"]), normal: v3(a["normal"]),
                                                   markers: (a["markers"] as! NSNumber).intValue, rmsPx: (a["rms_px"] as! NSNumber).floatValue)
        }
        let table = anchorsByTime
        engine.boardAnchorSolver = { _, _, _, _, t in table[t] }
        engine.onReanchor = { _, _ in reanchorEvents += 1 }
    }
    // --board-gate-v1（2026-11-20）：引擎设上 board_gate_v1 判定（按帧号查逐帧判定文件，代替 App 里在原图上判定），检查只有本身判定合格的帧计入
    let v1Table = try args.firstIndex(of: "--board-gate-v1").flatMap { $0 + 1 < args.count ? args[$0 + 1] : nil }.map { try loadBoardGateV1($0) } ?? [:]
    var v1Calls = 0
    if !v1Table.isEmpty {
        engine.boardGateSolver = { _, fi, _, _ in lock.lock(); v1Calls += 1; lock.unlock(); return v1Table[fi] }    // 宽度一栏传的是帧号（见下面 fullLuma）
    }
    var rgbRequests = 0, lumaRequests = 0
    for (k, f) in frames.enumerated() {
        now = f.t
        let fi = f.sourceIndex
        engine.process(camera: f.camera, timestamp: f.t, tracking: f.tracked, blurPx: f.blurPx.map(Double.init), saved: true, inputsFor: { req in
            let d = depthData.withUnsafeBytes { raw in
                Array(UnsafeBufferPointer(start: raw.baseAddress!.advanced(by: k * dw * dh * 4).assumingMemoryBound(to: Float.self), count: dw * dh))
            }
            if req.rgb { rgbRequests += 1 }
            if req.luma { lumaRequests += 1 }
            var inp = GuideInputs(rgb: req.rgb ? [UInt8](rgb[(k * gw * gh * 3)..<((k + 1) * gw * gh * 3)]) : [], gridW: req.rgb ? gw : 0,
                                  gridH: req.rgb ? gh : 0, depth: d,
                                  conf: [UInt8](confData[(k * dw * dh)..<((k + 1) * dw * dh)]), depthW: dw, depthH: dh)
            if req.luma { inp.luma = [0]; inp.lumaW = 1; inp.lumaH = 1 }       // 求解器按时刻查表，不看图
            return inp
        }, fullLuma: v1Table.isEmpty ? nil : { ([0], fi, 1) })                  // 判定按帧号查表，不看图
        usleep(15000)          // 让引擎队列上的这次找桨做完，节奏与手机上相同（每 0.25 秒一次）
    }
    if !anchorsByTime.isEmpty {
        let sum = engine.summary()
        let an = (sum["board"] as? [String: Any])?["anchor"] as? [String: Any]
        let cur = sum["location_current"] as? [String: Any]
        let maxShift = (an?["max_shift_m"] as? NSNumber)?.doubleValue ?? 0
        check(an?["source"] as? String == "aruco" && lumaRequests > 0 && rgbRequests > 0 && cur != nil && maxShift > 0.005 && reanchorEvents > 0,
              String(format: "引擎重新锚定：取彩色小图 %d 次、灰度图 %d 次，平移变 5 mm 以上的事件 %d 次，最大平移 %.1f mm，coverage.json 有 location_current",
                     rgbRequests, lumaRequests, reanchorEvents, maxShift * 1000))
    }
    usleep(100000)
    lock.lock(); let all = statuses; lock.unlock()
    let byStep = Dictionary(grouping: all, by: { $0.st.step ?? 0 }).mapValues { $0.count }
    let firstStep2 = all.first { $0.st.step == 2 }?.t, firstStep3 = all.first { $0.st.step == 3 }?.t
    let withOutline = all.filter { $0.st.boardOutline != nil }.count
    print("引擎发出状态 \(all.count) 次，按步骤：\(byStep.sorted { $0.key < $1.key })；带板外形的 \(withOutline) 次；"
          + "第一次第 2 步在第 " + (firstStep2.map { String(format: "%.1f", $0) } ?? "—") + " 秒，第一次第 3 步在第 "
          + (firstStep3.map { String(format: "%.1f", $0) } ?? "—") + " 秒")
    var seen = Set<String>()
    for e in all where !seen.contains(e.st.hint) {
        seen.insert(e.st.hint)
        print(String(format: "  %5.1f  第 %@ 步  ", e.t, e.st.step.map(String.init) ?? "—") + e.st.hint)
    }
    // 状态能编码、旧版解码不出错（旧版没有 step、boardOutline 两个键）
    if let last = all.last {
        let data = try JSONEncoder().encode(last.st)
        let back = try JSONDecoder().decode(GuideStatus.self, from: data)
        var obj = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        obj["step"] = nil; obj["boardOutline"] = nil
        let old = try JSONDecoder().decode(GuideStatus.self, from: JSONSerialization.data(withJSONObject: obj))
        check(back == last.st && old.step == nil && old.boardOutline == nil,
              "引擎：状态编码后解码不变；去掉新加的两个键（旧版手机发来的）也能解码")
    }
    let sum = engine.summary()
    // 测厚度的格子（2026-09-28）：定位之后的状态都带段数，coverage.json 有 thickness 一节
    let locatedStatuses = all.filter { $0.st.located }
    let thickSum = sum["thickness"] as? [String: Any]
    check(!locatedStatuses.isEmpty && locatedStatuses.allSatisfy { $0.st.thickPasses?.count == ThicknessGrid.cellCount }
          && (thickSum?["cells"] as? [[String: Any]])?.count == ThicknessGrid.cellCount && JSONSerialization.isValidJSONObject(sum),
          "引擎：定位后的 \(locatedStatuses.count) 次状态都带测厚度的段数，coverage.json 有 thickness 一节（够的格 \(thickSum?["cells_done"] ?? "—")）")
    if let last = locatedStatuses.last { print("最后一次状态：第 \(last.st.step.map(String.init) ?? "—") 步；\(last.st.summary)；提示「\(last.st.hint)」") }
    let board = sum["board"] as? [String: Any] ?? [:]
    // 覆盖图只认合格板位姿（2026-10-25；2026-11-20 起按 board_gate_v1 逐帧判定）：有判定时 coverage.json 的 board.coverage_gate 按四种原因分开记，
    // 计入的帧不超过判定合格的帧，定位后的状态都带 boardPoseOK
    if !v1Table.isEmpty {
        let cg = board["coverage_gate"] as? [String: Any] ?? [:]
        func n(_ k: String) -> Int { (cg[k] as? Int) ?? 0 }
        let skipped = n("skipped_few_markers") + n("skipped_pnp_failed") + n("skipped_rms") + n("skipped_camera_below")
        let keysOK = ["skipped_few_markers", "skipped_pnp_failed", "skipped_rms", "skipped_camera_below", "not_evaluated", "evaluated", "evaluated_ok"]
            .allSatisfy { cg[$0] != nil }
        check(cg["enabled"] as? Bool == true && cg["rule"] as? String == "board_gate_v1" && keysOK && n("counted") > 0
              && n("counted") <= n("evaluated_ok") && n("evaluated") <= v1Calls && n("counted") + skipped <= n("evaluated")
              && locatedStatuses.allSatisfy { $0.st.boardPoseOK != nil },
              "引擎：覆盖图按 board_gate_v1 逐帧判定，判定 \(n("evaluated")) 帧（合格 \(n("evaluated_ok"))），按视角本可计入的里计入 \(n("counted"))、"
              + "不计入 \(skipped)（标记不够 \(n("skipped_few_markers"))、PnP 失败 \(n("skipped_pnp_failed"))、残差超 \(n("skipped_rms"))、相机在板下 \(n("skipped_camera_below"))），"
              + "没轮到判定 \(n("not_evaluated"))；定位后的状态都带 boardPoseOK")
        let notOK = locatedStatuses.filter { $0.st.boardPoseOK == false }
        check(notOK.allSatisfy { $0.st.qualifies == false }, "引擎：最近一次判定不合格的 \(notOK.count) 次状态都不算合格（框不画绿）")
        if let e = notOK.first(where: { $0.st.step ?? 0 >= 3 }) { print(String(format: "  例：第 %.1f 秒，提示「%@」", e.t, e.st.hint)) }
        let fewMarkerHints = notOK.filter { $0.st.hint.contains("标记不够") || $0.st.hint.contains("标记的数") }.count
        let rmsHints = notOK.filter { $0.st.hint.contains("不准") }
        check(rmsHints.allSatisfy { !$0.st.hint.contains("离近") }, "引擎：残差超门槛的提示 \(rmsHints.count) 次都不说“离近一点”（标记不够的提示 \(fewMarkerHints) 次）")
    } else {
        let cg = board["coverage_gate"] as? [String: Any] ?? [:]
        check(cg["enabled"] as? Bool == false, "引擎：没有板位姿判定时 coverage_gate.enabled 为 false，覆盖统计与 2026-10-25 之前相同")
    }
    let keys = ["board_failures", "board_sightings", "prop_line_sightings", "partial_line_sightings", "lidar_column_samples", "provisional_at_s"]
    check(keys.allSatisfy { board[$0] != nil } && all.contains { $0.st.step == 2 } && withOutline > 0,
          "引擎：状态里有第 2 步和板外形，coverage.json 的 board 一节有 \(keys.joined(separator: "、"))")
    if let d = try? JSONSerialization.data(withJSONObject: board, options: [.prettyPrinted, .sortedKeys]), let t = String(data: d, encoding: .utf8) {
        print("coverage.json 的 board 一节：\n" + t)
    }
    print("onLocated：" + (located.map { String(format: "桨心 (%.1f, %.1f, %.1f) mm", $0.centre.x * 1000, $0.centre.y * 1000, $0.centre.z * 1000) } ?? "没有调用"))
}

/// 只用位姿回放闪光灯按位姿触发（2026-10-03）：与手机相同，原始记录的每一帧都喂给 TorchTrigger.step；追踪正常持续 warmup_s 秒后“开始”
/// （手机在这时锁定曝光），桨的位置从手机给出位置的那一秒起才有（located_at_s，与 --all-frames 无关）。
/// 报告 24 格各自的帧数分布（在格里、拿稳、可触发即拿稳且整支桨在画面里）、触发次数与估计记到的对数，并检查：
/// 每次开灯计划为开的帧数等于 burst_frames；开、关命令交替且每次开灯都下了关灯命令；同一格触发不超过上限、记到后不再触发；
/// 两次触发之间离上一次关灯不少于冷却时间；触发的那一帧追踪正常、拿稳、整支桨在画面里。
/// 选项：--torch-burst N、--torch-delay D、--torch-stable-mm 毫米每秒、--torch-stable-deg 度每秒、--torch-stable-frames 帧 改参数；
///       --torch-sectors 12,12,8 改各环的方位格数（2026-10-05 起默认 12,12,8；8,8,8 即之前的 24 格）；
///       只有位姿、没有画面，亮度检查（min_flash_ratio）在回放里不做，每次开灯只按位姿判定；
///       --torch-csv 输出.csv 逐帧写触发状态；--expect-torch-cells n、--expect-torch-bursts m 作验收（与上次记下的结果相同）；
///       --prop-centre-track coverage.json 按帧时间取重新锚定后的桨心（2026-10-08，见 poseReplay）。
///       10-04 18:09 会话按 12,12,8：全程用导出文件的桨心 --expect-torch-cells 28 --expect-torch-bursts 31（与任务 C 的"手机当时的桨心"逐次相同）；
///       加 --prop-centre-track（板模式回放的 coverage.json，451 条平移）--expect-torch-cells 25 --expect-torch-bursts 29（与任务 C 的"重新锚定的桨心"逐次相同）。
final class TorchReplay {
    let spec: TorchStrobeSpec
    var trig: TorchTrigger
    let locatedAt: Double
    var started = false
    var normalSince: Double?
    var inCell: [Int], stableIn: [Int], eligible: [Int]
    var reasons: [String: Int] = [:]
    var frames = 0, targetOn = 0, startT: Double?
    var cmds: [(k: Int, t: Double, on: Bool)] = []
    var burstTargets: [Int: Int] = [:]
    var triggerRows: [(k: Int, t: Double, cell: Int, ok: Bool, pairsBefore: Int, triggersBefore: Int)] = []
    var csv = "t_s,tracked,torch_k,reason,cell,burst,target,command,az_deg,el_deg,speed_mm_s,rot_deg_s,stable,in_view\n"

    init(spec: TorchStrobeSpec, locatedAt: Double) {
        self.spec = spec
        trig = TorchTrigger(spec: spec)
        self.locatedAt = locatedAt
        inCell = [Int](repeating: 0, count: spec.cells.cellCount)
        stableIn = inCell; eligible = inCell
    }

    func feed(t: Double, tRel: Double, tracked: Bool, camera: GuideCamera, location: PropLocation, radius: Float) {
        if !started {
            if tracked { normalSince = normalSince ?? t } else { normalSince = nil }
            guard let s = normalSince, t - s >= spec.warmup_s else {
                csv += String(format: "%.3f,%d,,waiting,,,0,,,,,,,\n", tRel, tracked ? 1 : 0)
                return
            }
            started = true
            startT = tRel
        }
        let loc: PropLocation? = tRel >= locatedAt ? location : nil
        let pairsBefore = trig.pairs, triggersBefore = trig.triggers
        let s = trig.step(t: t, tracking: tracked, camera: camera, location: loc, radius: radius)
        frames += 1
        reasons[s.reason.rawValue, default: 0] += 1
        var inView = false
        if let loc {
            let v = GuideLogic.assess(camera: camera, location: loc, radius: radius, blurPx: nil)
            inView = v.wholePropInFrame && !v.tooFar
        }
        if tracked, let c = s.cellID {
            inCell[c] += 1
            if s.stable { stableIn[c] += 1; if inView { eligible[c] += 1 } }
        }
        if s.target { targetOn += 1; if let b = s.burstID { burstTargets[b, default: 0] += 1 } }
        if let cmd = s.command { cmds.append((trig.k, t, cmd)) }
        if s.reason == .triggered, let c = s.cellID {
            triggerRows.append((trig.k, t, c, tracked && s.stable && inView, pairsBefore[c], triggersBefore[c]))
        }
        csv += String(format: "%.3f,%d,%d,%@,%@,%@,%d,%@,%@,%@,%@,%@,%d,%d\n", tRel, tracked ? 1 : 0, trig.k, s.reason.rawValue,
                      s.cellID.map { "\($0)" } ?? "", s.burstID.map { "\($0)" } ?? "", s.target ? 1 : 0,
                      s.command.map { $0 ? "1" : "0" } ?? "", s.az.map { String(format: "%.2f", $0) } ?? "",
                      s.el.map { String(format: "%.2f", $0) } ?? "", s.speedMMs.map { String(format: "%.1f", $0) } ?? "",
                      s.speedDegs.map { String(format: "%.2f", $0) } ?? "", s.stable ? 1 : 0, inView ? 1 : 0)
    }

    func report(option: (String) -> String?) throws {
        let cs = spec.cells
        print("闪光灯按位姿触发（明暗格各环 \(cs.ring_sectors.map(String.init).joined(separator: "、")) 格共 \(cs.cellCount) 格；回放没有画面，不做亮度检查；"
              + "每次开 \(spec.burst_frames) 帧、假定延迟 \(spec.assumed_delay_frames) 帧、冷却 \(spec.cooldown_s) 秒、每格最多 \(spec.max_triggers_per_cell) 次；"
              + "拿稳：< \(spec.stable_mm_s) mm/s 且 < \(spec.stable_deg_s)°/s 连续 \(spec.stable_frames) 帧）：")
        print(String(format: "  第 %.1f 秒开始（锁定），之后 %d 帧；桨的位置从第 %.1f 秒起", startT ?? -1, frames, locatedAt))
        for c in 0..<cs.cellCount {
            print(String(format: "  %2d %@：在格里 %5d 帧，拿稳 %4d，可触发 %4d；触发 %d 次，记到 %d 对", c, cs.name(c),
                         inCell[c], stableIn[c], eligible[c], trig.triggers[c], trig.pairs[c]))
        }
        let tot = inCell.reduce(0, +), st = stableIn.reduce(0, +), el = eligible.reduce(0, +)
        print("  合计：在格里 \(tot) 帧，拿稳 \(st) 帧（\(tot > 0 ? 100 * st / tot : 0)%），可触发 \(el) 帧；触发 \(trig.bursts) 次，估计记到 \(trig.validBursts) 次；"
              + "明暗格 已有 \(trig.cellsDone)/\(cs.cellCount)；计划为开的帧 \(targetOn)（占开始后帧数 \(String(format: "%.1f", frames > 0 ? 100 * Double(targetOn) / Double(frames) : 0))%）")
        let noTrig = (0..<cs.cellCount).filter { eligible[$0] == 0 }.map { "\($0)" }
        print("  没有一帧可触发的格：" + (noTrig.isEmpty ? "无" : noTrig.joined(separator: "、")))
        print("  各原因的帧数：" + reasons.sorted { $0.value > $1.value }.map { "\($0.key) \($0.value)" }.joined(separator: "，"))
        // 检查
        let ids = Set(burstTargets.keys)
        check(trig.bursts == 0 || (ids.count == trig.bursts && burstTargets.values.allSatisfy { $0 == spec.burst_frames }),
              "回放：每次开灯计划为开的帧数都是 \(spec.burst_frames)（\(trig.bursts) 次）")
        var alt = true
        for (i, c) in cmds.enumerated() where c.on != (i % 2 == 0) { alt = false }
        let offs = cmds.filter { !$0.on }.count, ons = cmds.filter { $0.on }.count
        check(alt && ons == trig.bursts && (offs == ons || (offs == ons - 1 && trig.active != nil)),
              "回放：开、关命令交替，开 \(ons) 次、关 \(offs) 次，每次开灯都下了关灯命令")
        check(trig.triggers.allSatisfy { $0 <= spec.max_triggers_per_cell } && triggerRows.allSatisfy { $0.pairsBefore < spec.min_pairs_per_cell },
              "回放：同一格触发不超过 \(spec.max_triggers_per_cell) 次，记到一对的格不再触发")
        var gapOK = true, minGap = Double.infinity
        let offTimes = cmds.filter { !$0.on }.map { $0.t }
        for r in triggerRows {
            if let prevOff = offTimes.last(where: { $0 < r.t }) { minGap = min(minGap, r.t - prevOff); if r.t - prevOff < spec.cooldown_s - 1e-6 { gapOK = false } }
        }
        check(gapOK, "回放：触发离上一次关灯不少于 \(spec.cooldown_s) 秒（最短 \(minGap.isFinite ? String(format: "%.2f", minGap) : "—") 秒）")
        check(triggerRows.allSatisfy { $0.ok }, "回放：触发的 \(triggerRows.count) 帧都是追踪正常、拿稳、整支桨在画面里")
        if let v = option("--expect-torch-cells").flatMap(Int.init) {
            check(trig.cellsDone == v, "回放：明暗格 已有 \(trig.cellsDone)/\(cs.cellCount)，与预期 \(v) 相同")
        }
        if let v = option("--expect-torch-bursts").flatMap(Int.init) {
            check(trig.bursts == v, "回放：触发 \(trig.bursts) 次，与预期 \(v) 相同")
        }
        if let out = option("--torch-csv") { try csv.write(toFile: out, atomically: true, encoding: .utf8) }
    }
}

/// 只用位姿回放覆盖统计（2026-09-28）：数据由 pipeline/tools/dump_pose_replay.py 导出（原始记录每一帧的位姿，桨的位置取手机定下的）。
/// 按手机上的做法逐帧估计运动模糊（GuideLogic.motionBlur，桨上三点）、判断能否计入，喂给 CoverageTracker（四环与测厚度的格子）。
/// 选项：--saved-only 只用 frames/ 里保存的帧（与流水线 coverage_report 同一批帧）；--no-blur 不按模糊筛选；--blur-limit 像素；
///       --all-frames 从第一帧就开始统计（默认从手机给出位置的那一秒起，与手机相同）；--per-frame 输出.csv 逐帧写方位、仰角、格子、段号；
///       --min-passes、--frames-per-pass 改测厚度格子的阈值；--no-whole-prop 只作对照：测厚度的格子不要求整支桨在画面里。
///       --min-el-span 度 改测厚度一段要竖向抬过的仰角范围（2026-10-08，默认 4°，0 即之前的做法）；
///       闪光灯按位姿触发的回放与选项见 TorchReplay（2026-10-03）；--prop-centre-track coverage.json 让闪光灯回放按帧时间取重新锚定后的桨心（2026-10-08）。
/// 同时给 --saved-only --no-blur --all-frames 时，与导出文件里流水线在同一批帧上的结果逐格比较（四环各格帧数、测厚度各格帧数与段数）。
func poseReplay(_ path: String) throws {
    let args = CommandLine.arguments
    func option(_ key: String) -> String? {
        guard let i = args.firstIndex(of: key), i + 1 < args.count else { return nil }
        return args[i + 1]
    }
    let obj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: path))) as! [String: Any]
    let c = (obj["centre_world_m"] as! [NSNumber]).map { $0.floatValue }
    let ax = (obj["axis_world"] as! [NSNumber]).map { $0.floatValue }
    let R = (obj["radius_m"] as! NSNumber).floatValue
    let loc = PropLocation(centre: SIMD3(c[0], c[1], c[2]), axis: simd_normalize(SIMD3(ax[0], 0, ax[2])), radius: R, detections: 0)
    let raised = (obj["raised"] as? Bool) ?? false
    let savedOnly = args.contains("--saved-only"), noBlur = args.contains("--no-blur"), allFrames = args.contains("--all-frames")
    let noWhole = args.contains("--no-whole-prop")
    let blurLimit = option("--blur-limit").flatMap(Float.init) ?? GuideLogic.blurLimitPx
    let rows = obj["frames"] as! [[NSNumber]]
    let t0 = rows.first.map { $0[0].doubleValue } ?? 0
    let locatedAt = allFrames ? 0 : ((obj["located_at_s"] as? NSNumber)?.doubleValue ?? 0)
    var tracker = CoverageTracker()
    tracker.raised = raised
    var thick = ThicknessGrid()
    if let v = option("--min-passes").flatMap(Int.init) { thick.minPasses = v }
    if let v = option("--frames-per-pass").flatMap(Int.init) { thick.minFramesPerPass = v }
    // 2026-10-08：--min-el-span 度 改一段要竖向抬过的仰角范围（默认 4°；0 即之前只看位置数的做法）。CoverageTracker 里的格子不受这个选项影响
    if let v = option("--min-el-span").flatMap(Float.init) { thick.minElSpan = v }
    var prev: (cam: GuideCamera, t: Double)?
    var opened = [Int](repeating: 0, count: ThicknessGrid.cellCount)
    var csv = "t_s,frames_index,tracked,az_deg,el_deg,dist_m,blur_px,countable,qualifies,whole_in_frame,too_far,blur_ok,cell,pass_id,pass_frames,pass_el_span,pass_credited\n"
    var nTracked = 0, nCountable = 0, nBlurKnown = 0
    // 闪光灯按位姿触发（2026-10-03）
    var tspec = TorchStrobeSpec()
    if let v = option("--torch-burst").flatMap(Int.init) { tspec.burst_frames = v }
    if let v = option("--torch-delay").flatMap(Int.init) { tspec.assumed_delay_frames = v }
    if let v = option("--torch-stable-mm").flatMap(Double.init) { tspec.stable_mm_s = v }
    if let v = option("--torch-stable-deg").flatMap(Double.init) { tspec.stable_deg_s = v }
    if let v = option("--torch-stable-frames").flatMap(Int.init) { tspec.stable_frames = v }
    if let v = option("--torch-sectors") {
        let list = v.split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        if !list.isEmpty { tspec.cells = TorchCellsSpec(ring_sectors: list) }
    }
    let torch = TorchReplay(spec: tspec, locatedAt: (obj["located_at_s"] as? NSNumber)?.doubleValue ?? 0)
    // 2026-10-08（任务 H）：--prop-centre-track 文件 让闪光灯回放按帧时间取当时的桨心。文件是 coverage.json 的格式：location 一节给桨心与展向，
    // board.anchor.history 给重新锚定的平移（每条 [时间, x, y, z]，米）；一帧用时间不晚于它的最后一条平移，之前没有平移时用 location 本身。
    // history 的时间比第一帧早 1000 秒以上时按"从第一帧算起的秒数"理解（GuideReplay 板模式回放的 trace 是这样记的）。
    // 不给这个选项时与原来相同，全程用导出文件里的桨心。只影响闪光灯回放；四环与测厚度的格子仍用导出文件的桨心。
    var track: (base: PropLocation, t: [Double], shift: [SIMD3<Float>])?
    if let tp = option("--prop-centre-track") {
        let tj = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: tp))) as! [String: Any]
        let tl = tj["location"] as! [String: Any]
        let tc = (tl["centre_world_m"] as! [NSNumber]).map { $0.floatValue }, ta = (tl["axis_world"] as! [NSNumber]).map { $0.floatValue }
        let base = PropLocation(centre: SIMD3(tc[0], tc[1], tc[2]), axis: simd_normalize(SIMD3(ta[0], 0, ta[2])), radius: R, detections: 0)
        let hist = ((((tj["board"] as? [String: Any])?["anchor"] as? [String: Any])?["history"] as? [[NSNumber]]) ?? [])
            .map { (t: $0[0].doubleValue, d: SIMD3($0[1].floatValue, $0[2].floatValue, $0[3].floatValue)) }.sorted { $0.t < $1.t }
        let relative = (hist.first?.t ?? t0) < t0 - 1000
        track = (base, hist.map { relative ? $0.t + t0 : $0.t }, hist.map { $0.d })
        let maxShift = hist.map { simd_length($0.d) }.max() ?? 0
        print(String(format: "闪光灯回放按帧取桨心：%@，起点桨心 (%.1f, %.1f, %.1f) mm，重新锚定的平移 %d 条（时间按%@），最大平移 %.1f mm；"
                     + "与导出文件的桨心差 %.1f mm", tp, base.centre.x * 1000, base.centre.y * 1000, base.centre.z * 1000, hist.count,
                     relative ? "从第一帧算起的秒数" : "原始时间戳", maxShift * 1000, simd_length(base.centre - loc.centre) * 1000))
    }
    var trackIdx = -1
    // 2026-10-25：--board-anchors 文件（dump_guide_testdata.py --board-anchors 导出）：覆盖图只认合格板位姿。按手机的节奏（位置给出后每 0.25 秒一拍、
    // 落在保存的帧上）取该帧在 1/4 灰度图上解的 ArUco 板位姿当作这一拍的解算结果，之后每一帧能否计入按最近一次判定（GuideLogic.boardGate，
    // 与 GuideEngine 相同）。不给时与改前相同。
    var anchorsByFi: [Int: (markers: Int, rms: Float)] = [:]
    if let ap = option("--board-anchors") {
        let arr = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: ap))) as! [[String: Any]]
        for a in arr { anchorsByFi[(a["source_index"] as! NSNumber).intValue] = ((a["markers"] as! NSNumber).intValue, (a["rms_px"] as! NSNumber).floatValue) }
        print("覆盖图只认合格板位姿：板位姿文件 \(arr.count) 帧（\(ap)）")
    }
    // 2026-11-20：--board-gate-v1 文件（逐帧 board_gate_v1 判定，只有保存到 frames/ 的帧有）：与引擎相同，一帧本身判定合格才计入，
    // 只判定按视角能计入的帧、两次至少隔 boardGateInterval（0.03 秒）；
    // 给了它就不用上面 0.6 秒就近的旧规则
    let v1Table = try option("--board-gate-v1").map { try loadBoardGateV1($0) } ?? [:]
    let v1On = !v1Table.isEmpty
    if v1On { print("覆盖图按 board_gate_v1 逐帧判定：判定文件 \(v1Table.count) 帧") }
    var lastV1T = -Double.infinity, v1NotEvaluated = 0, v1Proxy = 0
    // 手机上任何一帧都能判定，判定文件只有保存到 frames/ 的帧（约每 3 帧一帧）：原始帧没有自己的判定时，取 0.05 秒内最近的保存帧的判定
    // 当作它的（只为估计手机上的计入帧数；--board-gate-v1-own-only 时只用自己的判定）
    let v1OwnOnly = args.contains("--board-gate-v1-own-only")
    // 两次判定的最小间隔（秒），默认与引擎 boardGateInterval 相同
    let v1Interval = option("--board-gate-v1-interval").flatMap(Double.init) ?? GuideEngine(propModel: "").boardGateInterval
    var savedOutcomes: [(t: Double, o: BoardGateOutcome)] = []
    if v1On {
        for r in rows where r[25].intValue >= 0 { if let o = v1Table[r[25].intValue] { savedOutcomes.append((r[0].doubleValue, o)) } }
        savedOutcomes.sort { $0.t < $1.t }
    }
    func nearestOutcome(_ t: Double) -> BoardGateOutcome? {
        var lo = 0, hi = savedOutcomes.count
        while lo < hi { let m = (lo + hi) / 2; if savedOutcomes[m].t < t { lo = m + 1 } else { hi = m } }
        var best: (Double, BoardGateOutcome)?
        for j in [lo - 1, lo] where j >= 0 && j < savedOutcomes.count {
            let d = abs(savedOutcomes[j].t - t)
            if d <= 0.05, best == nil || d < best!.0 { best = (d, savedOutcomes[j].o) }
        }
        return best?.1
    }
    let gateOn = !anchorsByFi.isEmpty || v1On
    var lastSight: BoardSight?, lastSolveT = -Double.infinity
    var gateCounted = 0, gateSkipped = 0
    var gateReasons: [String: Int] = [:]
    for r in rows {
        let t = r[0].doubleValue, tracked = r[1].intValue == 1, exposure = r[2].doubleValue
        let p = (9..<25).map { r[$0].floatValue }
        let fi = r[25].intValue
        let T = simd_float4x4(columns: (SIMD4(p[0], p[1], p[2], p[3]), SIMD4(p[4], p[5], p[6], p[7]),
                                        SIMD4(p[8], p[9], p[10], p[11]), SIMD4(p[12], p[13], p[14], p[15])))
        let cam = GuideCamera(transform: T, fx: r[3].floatValue, fy: r[4].floatValue, cx: r[5].floatValue, cy: r[6].floatValue,
                              width: r[7].intValue, height: r[8].intValue)
        // 模糊按原始记录的相邻两帧算（手机上也是逐帧算），与是否只用保存的帧无关
        var blur: Double?
        if let q = prev { blur = GuideLogic.motionBlur(previous: q.cam, current: cam, dt: t - q.t, exposure: exposure, location: loc, radius: R) }
        prev = (cam, t)
        // 闪光灯触发与手机一样每个原始帧都走一遍，与是否只用保存的帧无关
        var torchLoc = loc
        if let tr = track {
            while trackIdx + 1 < tr.t.count, tr.t[trackIdx + 1] <= t { trackIdx += 1 }
            torchLoc = tr.base
            if trackIdx >= 0 { torchLoc.centre += tr.shift[trackIdx] }
        }
        torch.feed(t: t, tRel: t - t0, tracked: tracked, camera: cam, location: torchLoc, radius: R)
        if savedOnly && fi < 0 { continue }
        guard tracked, t - t0 >= locatedAt else { continue }
        nTracked += 1
        if blur != nil { nBlurKnown += 1 }
        let view = GuideLogic.assess(camera: cam, location: loc, radius: R, blurPx: noBlur ? nil : Float(blur ?? .infinity),
                                     maxBlurPx: blurLimit, raised: raised)
        if gateOn, !v1On, fi >= 0, t - lastSolveT >= 0.25 - 1e-6 {        // 这一拍解板位姿（手机：每 0.25 秒一次）
            lastSolveT = t
            let an = anchorsByFi[fi]
            lastSight = BoardSight(time: t, markers: an?.markers ?? 0, rmsPx: an?.rms ?? .infinity)
        }
        var gate = gateOn && !v1On ? GuideLogic.boardGate(sight: lastSight, now: t) : (ok: true, reason: nil)
        if v1On {
            // 与引擎相同：只判定按视角能计入的帧，两次至少隔 boardGateInterval
            let own = fi >= 0 ? v1Table[fi] : nil
            let o = own ?? (v1OwnOnly ? nil : nearestOutcome(t))
            if view.qualifies || view.countable, t - lastV1T >= v1Interval - 1e-6, let o {
                lastV1T = t
                if own == nil { v1Proxy += 1 }
                gate = (o.ok, o.reason.map { $0.rawValue })
            } else {
                gate = (false, "not_evaluated")
                if view.qualifies { v1NotEvaluated += 1 }
            }
        }
        if view.qualifies {
            if gate.ok { tracker.add(position: cam.position, location: loc); gateCounted += 1 }
            else { gateSkipped += 1; gateReasons[String((gate.reason ?? "?").prefix(12)), default: 0] += 1 }
        }
        let before = thick.frames
        let a = loc.viewAngles(from: cam.position)
        // --no-whole-prop：只作对照，看"整支桨在画面里"这一条去掉后测厚度的格子会怎样（手机上不这样算）
        let countable = (noWhole ? (view.blurOK && !view.tooFar) : view.countable) && gate.ok
        thick.observe(az: a.az, el: a.el, position: cam.position, counted: countable)
        tracker.observe(position: cam.position, location: loc, counted: countable)
        if countable { nCountable += 1 }
        var cell = -1, pid = 0, pf = 0, pspan: Float = 0, pcred = 0
        if let cc = ThicknessGrid.cell(az: a.az, el: a.el), thick.frames[cc] > before[cc] {
            if thick.currentFrames(cc) == 1 { opened[cc] += 1 }
            cell = cc; pid = opened[cc]; pf = thick.currentFrames(cc); pspan = thick.currentElSpan(cc); pcred = thick.currentCredited(cc) ? 1 : 0
        }
        csv += String(format: "%.3f,%d,%d,%.2f,%.2f,%.4f,%@,%d,%d,%d,%d,%d,%d,%d,%d,%.2f,%d\n", t - t0, fi, tracked ? 1 : 0, a.az, a.el, a.distance,
                      blur.map { String(format: "%.2f", $0) } ?? "", view.countable ? 1 : 0, view.qualifies ? 1 : 0,
                      view.wholePropInFrame ? 1 : 0, view.tooFar ? 1 : 0, view.blurOK ? 1 : 0, cell, pid, pf, pspan, pcred)
    }
    let name = (obj["session"] as? String) ?? path
    print("位姿回放：\(name)，\(rows.count) 帧" + (savedOnly ? "（只用 frames/ 里保存的帧）" : "") + String(format: "，从第 %.1f 秒起统计", locatedAt)
          + "；追踪正常 \(nTracked) 帧，可计入（不看仰角）\(nCountable) 帧；" + (noBlur ? "不按模糊筛选" : String(format: "模糊上限 %.0f 像素", blurLimit))
          + (noWhole ? "；对照：不要求整支桨在画面里" : "")
          + "；桨" + (raised ? "垫高" : "贴桌"))
    print("四环：" + tracker.grid.summaryText)
    print("四环各格帧数（一格要 \(tracker.grid.minFrames) 帧）：" + zip(CoverageGrid.bands, tracker.grid.counts).map { "\($0.name) \($1)" }.joined(separator: "；"))
    if gateOn {
        let tot = gateCounted + gateSkipped
        print(String(format: "覆盖图只认合格板位姿%@：按视角本可计入的 %d 帧里计入 %d 帧、不计入 %d 帧（%.1f%%）；不计入的原因：%@", v1On ? "（board_gate_v1 逐帧）" : "", tot, gateCounted, gateSkipped,
                     100 * Double(gateSkipped) / Double(max(tot, 1)), gateReasons.sorted { $0.value > $1.value }.map { "\($0.key)… \($0.value)" }.joined(separator: "，")))
        if v1On {
            let evaluated = tot - v1NotEvaluated
            print(String(format: "  其中判定过的 %d 帧（%d 帧借用 0.05 秒内保存帧的判定）里不计入 %d 帧（%.1f%%）；没轮到判定 %d 帧", evaluated, v1Proxy,
                         gateSkipped - v1NotEvaluated, 100 * Double(gateSkipped - v1NotEvaluated) / Double(max(evaluated, 1)), v1NotEvaluated))
        }
        if let v = option("--max-board-skipped-frac"), let lim = Double(v) {
            let frac = Double(gateSkipped) / Double(max(tot, 1))
            check(frac <= lim, String(format: "因没有合格板位姿不计入覆盖的帧不超过 %.0f%%（%.1f%%，%d/%d）", 100 * lim, 100 * frac, gateSkipped, tot))
        }
        if args.contains("--expect-rings-full") {
            let missing = tracker.grid.requiredBands.filter { tracker.grid.missingDegrees(band: $0) > 0 }
            check(missing.isEmpty, "结束时要求的各圈方位 360° 都有计入的帧（" + tracker.grid.summaryText + "）")
        }
    }
    print("测厚度的格子（一格要 \(thick.minPasses) 段、每段 \(thick.minFramesPerPass) 个位置、仰角范围至少 \(thick.minElSpan)°）：")
    print("  侧  方位        仰角       位置数  够数的段  进入次数  不计数的段  状态")
    for cc in 0..<ThicknessGrid.cellCount {
        let sd = ThicknessGrid.side(ofCell: cc), b = ThicknessGrid.bands[ThicknessGrid.band(ofCell: cc)]
        let az0 = Int(ThicknessGrid.sideCentres[sd] - ThicknessGrid.halfWidth), az1 = Int(ThicknessGrid.sideCentres[sd] + ThicknessGrid.halfWidth)
        print(String(format: "  %d   %3d°–%3d°   %2d°–%2d°   %5d   %6d   %7d   %8d    %@", sd, az0, az1, Int(b.elMin), Int(b.elMax),
                     thick.frames[cc], thick.passes[cc], opened[cc], thick.rejected[cc], thick.done(cc) ? "够" : "灰"))
    }
    print("  够的格 \(thick.cellsDone)/\(ThicknessGrid.cellCount)")
    if thick.minElSpan == ThicknessGrid().minElSpan {
        check(tracker.thickness.passes == thick.passes && tracker.thickness.frames == thick.frames && tracker.thickness.rejected == thick.rejected,
              "CoverageTracker 里的测厚度格子与直接调用 ThicknessGrid 的结果相同")
    }
    if let out = option("--per-frame") { try csv.write(toFile: out, atomically: true, encoding: .utf8) }
    try torch.report(option: option)
    if savedOnly && noBlur && allFrames, let ref = (obj["reference"] as? [String: Any])?["no_blur_limit"] as? [String: Any] {
        let bands = ref["bands"] as! [[String: Any]]
        let pyCounts = bands.map { ($0["counts"] as! [NSNumber]).map { $0.intValue } }
        let th = ref["thickness"] as! [String: Any]
        let cells = th["cells"] as! [[String: Any]]
        let pyFrames = cells.map { ($0["frames"] as! NSNumber).intValue }, pyPasses = cells.map { ($0["passes"] as! NSNumber).intValue }
        print("流水线（同一批帧、不按模糊筛选）：测厚度各格位置数 \(pyFrames)，段数 \(pyPasses)")
        print("手机端算法：                          测厚度各格位置数 \(thick.frames)，段数 \(thick.passes)")
        let ringDiff = zip(pyCounts, tracker.grid.counts).map { zip($0, $1).map { abs($0 - $1) }.reduce(0, +) }
        print("四环各格帧数与流水线之差（每圈各格绝对差之和）：\(ringDiff)")
        let fd = zip(pyFrames, thick.frames).map { abs($0 - $1) }, pd = zip(pyPasses, thick.passes).map { abs($0 - $1) }
        check(zip(fd, pyFrames).allSatisfy { $0 <= max(2, $1 / 20) } && pd.allSatisfy { $0 <= 1 },
              "测厚度各格与流水线：位置数差 \(fd)，段数差 \(pd)（容许位置数差 2 或 5%、段数差 1）")
    }
}

@main
struct GuideReplay {
    static func main() throws {
        syntheticChecks()
        thicknessChecks()
        torchTriggerChecks()
        torchFlashChecks()
        raiseChecks()
        locatorChecks()
        boardLocatorChecks()
        slenderSupportChecks()
        boardGateChecks()
        boardGateV1Checks()
        if let i = CommandLine.arguments.firstIndex(of: "--locator-trace"), i + 1 < CommandLine.arguments.count {
            try locatorTraceCheck(CommandLine.arguments[i + 1])
            exit(failures == 0 ? 0 : 1)
        }
        guard CommandLine.arguments.count >= 2 else {
            print("没有给回放数据目录，只做了不需要数据的检查。用法：GuideReplay <回放数据目录> [--expected-raise-mm 117] [--verbose]")
            exit(failures == 0 ? 0 : 1)
        }
        if let i = CommandLine.arguments.firstIndex(of: "--poses"), i + 1 < CommandLine.arguments.count {
            try poseReplay(CommandLine.arguments[i + 1])
            exit(failures == 0 ? 0 : 1)
        }
        let dir = URL(fileURLWithPath: CommandLine.arguments[1])
        if CommandLine.arguments.contains("--board-engine") {
            try boardEngineReplay(dir)
            exit(failures == 0 ? 0 : 1)
        }
        if CommandLine.arguments.contains("--board") {
            try boardReplay(dir)
            exit(failures == 0 ? 0 : 1)
        }
        let verbose = CommandLine.arguments.contains("--verbose")          // 逐次列出找桨的结果
        // --lower-table <米>：把估计出的桌面高度往下挪，用贴着桌面采的数据模拟"桨垫高了"（翻面采集、下面垫着罐子）。
        var lowerTable: Float = 0
        if let i = CommandLine.arguments.firstIndex(of: "--lower-table"), i + 1 < CommandLine.arguments.count {
            lowerTable = Float(CommandLine.arguments[i + 1]) ?? 0
        }
        // 真正架高的数据须显式给验收真值，不能从 LiDAR 或流水线结果自动选答案。
        var expectedRaiseMM: Float?
        if let i = CommandLine.arguments.firstIndex(of: "--expected-raise-mm"), i + 1 < CommandLine.arguments.count {
            guard let value = Float(CommandLine.arguments[i + 1]), value.isFinite, value >= 0 else {
                print("--expected-raise-mm 需要非负毫米数"); exit(2)
            }
            expectedRaiseMM = value
        }
        let frames = try loadFrames(dir)
        let rgb = try Data(contentsOf: dir.appendingPathComponent("rgb.bin"), options: .mappedIfSafe)
        let depthData = try Data(contentsOf: dir.appendingPathComponent("depth.bin"), options: .mappedIfSafe)
        let confData = try Data(contentsOf: dir.appendingPathComponent("conf.bin"), options: .mappedIfSafe)
        let ref = try JSONSerialization.jsonObject(with: Data(contentsOf: dir.appendingPathComponent("reference.json"))) as! [String: Any]
        let gw = frames[0].gridW, gh = frames[0].gridH, dw = frames[0].depthW, dh = frames[0].depthH
        print("回放 \(frames.count) 帧，小图 \(gw)×\(gh)，深度 \(dw)×\(dh)")

        func saturation(_ k: Int) -> [UInt8] {
            let base = k * gw * gh * 3
            var out = [UInt8](repeating: 0, count: gw * gh)
            rgb.withUnsafeBytes { raw in
                for i in 0..<(gw * gh) {
                    out[i] = GuideColour.saturation(r: Int(raw[base + 3 * i]), g: Int(raw[base + 3 * i + 1]), b: Int(raw[base + 3 * i + 2]))
                }
            }
            return out
        }
        func rgbGrid(_ k: Int) -> [UInt8] { [UInt8](rgb[(k * gw * gh * 3)..<((k + 1) * gw * gh * 3)]) }
        func depth(_ k: Int) -> [Float] {
            depthData.withUnsafeBytes { raw in
                Array(UnsafeBufferPointer(start: raw.baseAddress!.advanced(by: k * dw * dh * 4).assumingMemoryBound(to: Float.self), count: dw * dh))
            }
        }
        func conf(_ k: Int) -> [UInt8] { [UInt8](confData[(k * dw * dh)..<((k + 1) * dw * dh)]) }

        // 1. 饱和度公式
        let sat0 = [UInt8](try Data(contentsOf: dir.appendingPathComponent("sat0.bin")))
        let mine = saturation(0)
        var maxDiff = 0
        for i in 0..<sat0.count { maxDiff = max(maxDiff, abs(Int(sat0[i]) - Int(mine[i]))) }
        check(maxDiff <= 1, "饱和度与 OpenCV 逐格相差最多 \(maxDiff)")

        // 型号 → 标称半径
        let r11 = GuideLogic.nominalRadius(fromModel: "APC 11x5 Sport")
        check(r11 != nil && abs(r11! - 0.1397) < 1e-4 && GuideLogic.nominalRadius(fromModel: "未填") == nil
              && GuideLogic.nominalRadius(fromModel: "GWS 4.5×3") != nil, "从型号读标称半径：APC 11x5 Sport → 139.7 mm，读不出时为空")

        // 按手机上的节奏回放
        let refR = (ref["R_nominal_m"] as? NSNumber)?.floatValue
        var table = TableHeightEstimator()
        var locator = PropLocator()
        var detector = PropDetector()
        if let r = refR { detector.lengthRange = (2 * r * 0.75)...(2 * r * 1.25) }
        var tracker = CoverageTracker()
        var trackerBlur = CoverageTracker()
        var location: PropLocation?
        var lastDetect = -1.0
        var lockedAt: Double?
        var nDetect = 0, nTried = 0
        var failuresByKind: [String: Int] = [:]
        var byCriterion: [String: Int] = [:]
        var tableReadyAt: Double?
        var lastHint = ""
        // 与 GuideEngine.detect 相同：先由多帧一致性定高，把有效检测统一重投后交给定位。
        var raiseEstimator = PropRaiseEstimator()
        var raiseFixed: Float?
        var measuredRaises: [Float] = []
        var trace: [[String: Any]] = []
        var seen: [(Int, PropDetection)] = []
        func xyz(_ p: SIMD3<Float>) -> [Float] { [p.x, p.y, p.z] }
        let t0 = Date()
        for (k, f) in frames.enumerated() where f.tracked {
            if let loc = location {
                let radius = refR ?? loc.radius
                let raised = (raiseFixed ?? 0) > 0
                tracker.raised = raised; trackerBlur.raised = raised
                let a = GuideLogic.assess(camera: f.camera, location: loc, radius: radius, blurPx: nil, raised: raised)
                if a.qualifies { tracker.add(position: f.camera.position, location: loc) }
                let ab = GuideLogic.assess(camera: f.camera, location: loc, radius: radius, blurPx: f.blurPx, raised: raised)
                if ab.qualifies { trackerBlur.add(position: f.camera.position, location: loc) }
                lastHint = GuideLogic.hint(grid: trackerBlur.grid, view: ab)
            }
            let interval = location == nil ? 0.25 : 1.0
            guard f.t - lastDetect >= interval else { continue }
            lastDetect = f.t
            table.add(depth: depth(k), conf: conf(k), width: dw, height: dh, camera: f.camera)
            guard let yTable = table.height else { continue }
            let y = yTable - lowerTable
            if tableReadyAt == nil { tableReadyAt = f.t }
            nTried += 1
            switch detector.detect(rgb: rgbGrid(k), width: gw, height: gh, camera: f.camera, tableY: y,
                                   depth: depth(k), depthWidth: dw, depthHeight: dh, fixedRaise: raiseFixed) {
            case .success(let d):
                nDetect += 1
                byCriterion[d.criterion.rawValue, default: 0] += 1
                if let m = d.measuredRaise { measuredRaises.append(m) }
                var row: [String: Any] = ["frame": k, "source_index": f.sourceIndex, "t": f.t,
                    "length_m": d.lengthM, "centre": xyz(d.centre), "end1": xyz(d.end1), "end2": xyz(d.end2),
                    "elongation": d.elongation, "solidity": d.solidity, "criterion": d.criterion.rawValue,
                    "raise_m": d.raise, "table_y": y, "camera_y": f.camera.position.y]
                if raiseFixed == nil {
                    row["decision"] = "height_sampling"
                    trace.append(row)
                    raiseFixed = raiseEstimator.add(d, camera: f.camera, tableY: y, lengthRange: detector.lengthRange)
                    if verbose {
                        print(String(format: "  t=%5.1f  定高样本 %d  候选 %.1f mm  离散 %.1f mm  固定 %@", f.t,
                                     raiseEstimator.sampleCount, (raiseEstimator.candidate ?? -1) * 1000,
                                     (raiseEstimator.spread ?? -1) * 1000,
                                     raiseFixed.map { String(format: "%.1f mm", $0 * 1000) } ?? "未定"))
                    }
                    guard raiseFixed != nil else { continue }
                    // 高度定下来的这一帧：把定高期间攒下的检测重投到同一高度后交给定位，本帧本身也在其中。
                    for detection in raiseEstimator.detections { seen.append((k, detection)); locator.add(detection) }
                    if let loc = locator.location() {
                        if location == nil { lockedAt = f.t }
                        print(String(format: "定位事件 t=%.3f frame=%d lock 半径=%.3f mm（定高后一次交给定位 %d 次检测）", f.t, k,
                                     loc.radius * 1000, raiseEstimator.detections.count))
                        location = loc
                        tracker.relocate(loc)
                        trackerBlur.relocate(loc)
                    }
                    continue
                }
                if verbose {
                    print(String(format: "  t=%5.1f  %@  长 %3.0f mm  中心 (%6.1f, %6.1f) mm  细长比 %.1f  实心度 %.2f", f.t, d.criterion.rawValue,
                                 d.lengthM * 1000, d.centre.x * 1000, d.centre.z * 1000, d.elongation, d.solidity))
                }
                let oldAnchor = locator.anchor
                let oldRejected = locator.rejectedAfterLock
                let oldReanchored = locator.reanchored
                if let a = oldAnchor {
                    row["anchor_radius_m"] = a.radius
                    row["length_ok"] = abs(d.lengthM - 2 * a.radius) <= 0.15 * 2 * a.radius
                    row["centre_distance_m"] = simd_length(SIMD3<Float>(d.centre.x - a.centre.x, 0, d.centre.z - a.centre.z))
                }
                seen.append((k, d))
                locator.add(d)
                row["decision"] = locator.rejectedAfterLock > oldRejected ? "rejected" : "accepted"
                if let loc = locator.location() {
                    if location == nil { lockedAt = f.t }
                    row["radius_m"] = loc.radius
                    row["location_centre"] = xyz(loc.centre)
                    row["reanchored"] = locator.reanchored
                    if oldAnchor == nil || locator.reanchored != oldReanchored {
                        row["event"] = oldAnchor == nil ? "lock" : "reanchor"
                        row["kept_frames"] = seen.filter { item in locator.kept.contains { $0.end1 == item.1.end1 && $0.end2 == item.1.end2 } }.map { $0.0 }
                        print(String(format: "定位事件 t=%.3f frame=%d %@ 半径=%.3f mm 采用帧=%@", f.t, k,
                                     row["event"] as! String, loc.radius * 1000, "\(row["kept_frames"]!)"))
                    }
                    location = loc
                    tracker.relocate(loc)
                    trackerBlur.relocate(loc)
                }
                trace.append(row)
            case .failure(let e):
                if verbose { print(String(format: "  t=%5.1f  没找到：%@", f.t, e.rawValue)) }
                failuresByKind[e.rawValue, default: 0] += 1
            }
        }
        if let i = CommandLine.arguments.firstIndex(of: "--trace"), i + 1 < CommandLine.arguments.count {
            let data = try JSONSerialization.data(withJSONObject: trace, options: [.prettyPrinted, .sortedKeys])
            try data.write(to: URL(fileURLWithPath: CommandLine.arguments[i + 1]))
        }
        let elapsed = Date().timeIntervalSince(t0)
        print(String(format: "回放用时 %.2f s；找桨 %d 次，成功 %d 次；失败原因 %@；成功时用的判据 %@", elapsed, nTried, nDetect, "\(failuresByKind)", "\(byCriterion)"))
        print("桌面高度在第 " + (tableReadyAt.map { String(format: "%.1f", $0) } ?? "—") + " 秒可用；桨的位置在第 "
              + (lockedAt.map { String(format: "%.1f", $0) } ?? "—") + " 秒固定（时间从会话第一帧算起）")

        if !measuredRaises.isEmpty {
            let m = measuredRaises.sorted()
            print(String(format: "桨心附近的表面比桌面高：中位 %.1f mm，一成分位 %.1f mm，九成分位 %.1f mm，共 %d 次；定下来的桨的高度 %@",
                         m[m.count / 2] * 1000, m[m.count / 10] * 1000, m[(m.count * 9) / 10] * 1000, m.count,
                         raiseFixed.map { String(format: "%.1f mm", $0 * 1000) } ?? "未定"))
        }
        guard let loc = location, let tableY = table.height else {
            check(false, "回放结束时没有固定桨的位置")
            exit(1)
        }
        if let expected = expectedRaiseMM {
            check(raiseFixed != nil && abs(raiseFixed! * 1000 - expected) <= 10,
                  String(format: "架桨高度应为 %.0f ± 10 mm，得到 %.1f mm", expected, (raiseFixed ?? -1) * 1000))
        } else if lowerTable > 0 {
            let expect = lowerTable
            check(raiseFixed != nil && abs(raiseFixed! - expect) <= 0.015,
                  String(format: "桌面往下挪了 %.0f mm，定下来的桨的高度 %.1f mm", lowerTable * 1000, (raiseFixed ?? -1) * 1000))
        } else {
            check(raiseFixed == 0, String(format: "贴着桌面的数据，定下来的桨的高度应为 0，得到 %.1f mm", (raiseFixed ?? -1) * 1000))
        }
        if ref["no_reference"] != nil {
            print(String(format: "  手机端算法：桨心 (%.1f, %.1f) mm，估计半径 %.1f mm，用了 %d 次检测。流水线没有找到桨，不做对照",
                         loc.centre.x * 1000, loc.centre.z * 1000, loc.radius * 1000, loc.detections))
            exit(failures == 0 ? 0 : 1)
        }

        // 2. 桌面高度
        let n = (ref["table_normal_world"] as! [NSNumber]).map { $0.floatValue }
        let p0 = (ref["table_point_world_m"] as! [NSNumber]).map { $0.floatValue }
        let c = (ref["centre_world_m"] as! [NSNumber]).map { $0.floatValue }
        // 平面 n·(p − p0) = 0 在桨心 (cx, ·, cz) 处的高度
        let yRef = p0[1] - (n[0] * (c[0] - p0[0]) + n[2] * (c[2] - p0[2])) / n[1]
        check(abs(tableY - yRef) <= 0.005, String(format: "桌面高度 %.4f m，流水线 %.4f m，相差 %.1f mm", tableY, yRef, (tableY - yRef) * 1000))

        // 3. 桨的位置
        print(String(format: "  手机端算法：桨心 (%.1f, %.1f) mm，展向与世界 X 轴夹角 %.1f°，用了 %d 次检测",
                     loc.centre.x * 1000, loc.centre.z * 1000, atan2(loc.axis.z, loc.axis.x) * 180 / .pi, loc.detections))
        let cRef = SIMD3<Float>(c[0], c[1], c[2])
        let aRef = (ref["span_dir_world"] as! [NSNumber]).map { $0.floatValue }
        let dC = simd_length(SIMD3<Float>(loc.centre.x - cRef.x, 0, loc.centre.z - cRef.z)) * 1000
        let cosA = abs(simd_dot(loc.axis, simd_normalize(SIMD3<Float>(aRef[0], 0, aRef[2]))))
        let dA = acos(min(1, cosA)) * 180 / .pi
        let rRef = (ref["R_est_m"] as! NSNumber).floatValue
        check(dC <= 15, String(format: "桨心与流水线相差 %.1f mm（水平）", dC))
        check(dA <= 5, String(format: "展向与流水线相差 %.2f°", dA))
        check(abs(loc.radius - rRef) * 1000 <= 10, String(format: "估计半径 %.1f mm，流水线 %.1f mm，标称 %.1f mm", loc.radius * 1000, rRef * 1000, (refR ?? 0) * 1000))

        // 4. 同一批帧的覆盖统计
        for (key, useBlur) in [("coverage_no_blur_limit", false), ("coverage_blur5", true)] {
            var full = CoverageTracker()
            for f in frames where f.tracked {
                let a = GuideLogic.assess(camera: f.camera, location: loc, radius: refR ?? loc.radius, blurPx: useBlur ? (f.blurPx ?? .infinity) : nil)
                if a.qualifies { full.add(position: f.camera.position, location: loc) }
            }
            let bands = (ref[key] as! [String: Any])["bands"] as! [[String: Any]]
            for b in 0..<min(CoverageGrid.bands.count, bands.count) {     // 旧的回放数据只有三圈
                let py = (bands[b]["covered_deg"] as! NSNumber).intValue
                let sw = full.grid.coveredDegrees(band: b)
                let step = 360 / CoverageGrid.bands[b].sectors
                check(abs(py - sw) <= 2 * step, "\(useBlur ? "模糊≤5 像素" : "不按模糊筛选")，\(CoverageGrid.bands[b].name)：已覆盖 \(sw)°，流水线 \(py)°")
            }
        }

        print("按手机上的节奏回放，结束时：")
        print("  不按模糊筛选  " + tracker.grid.summaryText)
        print("  模糊≤5 像素   " + trackerBlur.grid.summaryText)
        print("  最后一句提示：" + lastHint)
        for b in tracker.grid.requiredBands.sorted(by: { CoverageGrid.bands[$0].elMin > CoverageGrid.bands[$1].elMin }) {
            let r = tracker.grid.missingRanges(band: b).map { "\($0.from)°–\($0.to)°" }.joined(separator: "、")
            print("  \(CoverageGrid.bands[b].name)还缺（不按模糊筛选）：" + (r.isEmpty ? "无" : r))
        }
        print(failures == 0 ? "全部通过" : "有 \(failures) 项未通过")
        exit(failures == 0 ? 0 : 1)
    }
}
