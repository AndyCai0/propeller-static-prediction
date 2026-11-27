import SwiftUI
import PropScanCore

/// 视角覆盖图：从正上方往下看的示意。中心是桨（白线沿展向），由内到外四环是高圈、中圈、低圈、平视圈；
/// 绿色的格子已有足够的可用画面，灰色的还缺，浅绿的是已经计入了一部分（还不到要求的数目）。
/// 2026-10-10（Andy 定）：闪光灯按位姿触发时，一格位置够了但这一格的明暗格还没记到开关帧对，画成黄色，不算完成；记到了才绿。
/// 四环的一格按方位中点对应到明暗格（低、中圈 15° 对 30°，高圈 30° 对 45°）。黄点是手机现在的位置，始终画在正下方，
/// 所以图上在左边的缺口就在操作者的左手边。
/// 最外的平视圈只在桨垫高时要求；桨贴着桌面时它画成虚线圈，表示这次不要求。更低的角度桌面挡着拍不到，不画。
/// 2026-09-28 起四环外面另有两段青色弧，是测厚度的格子（ThicknessGrid）：桨两侧、与桨垂直的方向各一段，
/// 每段由外到内六层是仰角由低到高的六段（2026-10-05 由四段加到六段，5° 到 47°）；青色已够，淡青是已有几段、还不够，暗的还没有。状态里没有这组格子（旧版手机）时不画，四环照旧占满。
/// 这个文件两个 App 共用：iPhone 的采集画面和 Mac 的实时接收页。
struct CoverageDialView: View {
    let state: GuideStatus

    var body: some View {
        Canvas { ctx, size in
            let centre = CGPoint(x: size.width / 2, y: size.height / 2)
            let rOuter = min(size.width, size.height) / 2 - 2
            let thick = state.thickPasses.flatMap { $0.count == ThicknessGrid.cellCount ? $0 : nil }
            // 有测厚度的格子时四环缩到外半径的 0.68，外面留给青色弧（2026-10-05 六层，原来四层时是 0.76）
            let rRings = thick == nil ? rOuter : rOuter * 0.68
            let bands = CoverageGrid.bands
            let elLow = bands.map { $0.elMin }.min()!
            let elHigh = bands.map { $0.elMin }.max()!
            func radius(_ el: Float) -> CGFloat { rRings * CGFloat((90 - min(el, 90)) / (90 - elLow)) }
            // 手机现在的方位画在正下方：屏幕角 φ = 方位角 − 手机方位角 − 90°，逆时针为正。
            let azCam = Double(state.az ?? 90)
            func point(_ az: Double, _ r: CGFloat) -> CGPoint {
                let phi = (az - azCam - 90) * .pi / 180
                return CGPoint(x: centre.x + r * CGFloat(cos(phi)), y: centre.y - r * CGFloat(sin(phi)))
            }
            let current: (band: Int, sector: Int)? = {
                guard let az = state.az, let el = state.el, let b = CoverageGrid.band(forElevation: el) else { return nil }
                return (b, CoverageGrid.sector(forAzimuth: az, band: b))
            }()
            for (b, band) in bands.enumerated() {
                let r0 = radius(band.elMax) + 1, r1 = radius(band.elMin) - 1
                let step = 360.0 / Double(band.sectors)
                let required = state.raised || b != CoverageGrid.levelBand
                if !required {
                    // 不要求的圈：只画一个虚线圆，不分格。
                    let rm = 0.5 * (r0 + r1)
                    let ring = Path(ellipseIn: CGRect(x: centre.x - rm, y: centre.y - rm, width: 2 * rm, height: 2 * rm))
                    ctx.stroke(ring, with: .color(.white.opacity(0.35)), style: StrokeStyle(lineWidth: 1, dash: [3, 3]))
                    continue
                }
                for s in 0..<band.sectors {
                    let a0 = Double(s) * step + 0.8, a1 = Double(s + 1) * step - 0.8
                    var path = Path()
                    let n = 5
                    for i in 0...n { let p = point(a0 + (a1 - a0) * Double(i) / Double(n), r1); i == 0 ? path.move(to: p) : path.addLine(to: p) }
                    for i in (0...n).reversed() { path.addLine(to: point(a0 + (a1 - a0) * Double(i) / Double(n), r0)) }
                    path.closeSubpath()
                    let done = state.covered(band: b, sector: s)
                    let complete = state.sectorComplete(band: b, sector: s)      // 位置够且（有明暗格时）闪光灯已记到
                    let got = b < state.counts.count && s < state.counts[b].count ? state.counts[b][s] : 0
                    let partial = Double(got) / Double(max(1, state.minFrames))
                    ctx.fill(path, with: .color(complete ? Color.green.opacity(0.85)
                                                : done ? Color.yellow.opacity(0.7)
                                                : got > 0 ? Color.green.opacity(0.18 + 0.30 * partial) : Color.white.opacity(0.16)))
                    if let cur = current, cur.band == b, cur.sector == s {
                        ctx.stroke(path, with: .color(.yellow), lineWidth: 1.5)
                    }
                }
            }
            // 测厚度的格子：两侧各一段弧，由外到内是仰角由低到高的六段；层间各留 0.3 pt（四层时是 0.6 pt）
            if let passes = thick {
                let nb = ThicknessGrid.bands.count
                let rIn = rRings + rOuter * 0.04, bandW = (rOuter - rIn) / CGFloat(nb)
                let need = Double(max(1, state.thickMinPasses ?? 5))
                let cur: Int? = {
                    guard let az = state.az, let el = state.el else { return nil }
                    return ThicknessGrid.cell(az: az, el: el)
                }()
                for c in 0..<ThicknessGrid.cellCount {
                    let sd = ThicknessGrid.side(ofCell: c), b = ThicknessGrid.band(ofCell: c)
                    let r1 = rIn + CGFloat(nb - b) * bandW - 0.3, r0 = rIn + CGFloat(nb - 1 - b) * bandW + 0.3
                    let a0 = Double(ThicknessGrid.sideCentres[sd] - ThicknessGrid.halfWidth), a1 = Double(ThicknessGrid.sideCentres[sd] + ThicknessGrid.halfWidth)
                    var path = Path()
                    let n = 12
                    for i in 0...n { let p = point(a0 + (a1 - a0) * Double(i) / Double(n), r1); i == 0 ? path.move(to: p) : path.addLine(to: p) }
                    for i in (0...n).reversed() { path.addLine(to: point(a0 + (a1 - a0) * Double(i) / Double(n), r0)) }
                    path.closeSubpath()
                    let got = Double(passes[c])
                    ctx.fill(path, with: .color(got >= need ? Color.cyan.opacity(0.85)
                                                : got > 0 ? Color.cyan.opacity(0.22 + 0.35 * got / need) : Color.cyan.opacity(0.10)))
                    if cur == c { ctx.stroke(path, with: .color(.yellow), lineWidth: 1.5) }
                }
            }
            // 桨：沿展向的一条线
            var prop = Path()
            let rp = radius(elHigh) * 0.55
            prop.move(to: point(0, rp))
            prop.addLine(to: point(180, rp))
            ctx.stroke(prop, with: .color(.white), style: StrokeStyle(lineWidth: 3, lineCap: .round))
            // 手机现在的位置
            if let el = state.el {
                let p = point(azCam, radius(max(el, elLow)))
                let dot = Path(ellipseIn: CGRect(x: p.x - 4, y: p.y - 4, width: 8, height: 8))
                ctx.fill(dot, with: .color(state.qualifies ? .yellow : .orange))
                ctx.stroke(dot, with: .color(.black), lineWidth: 1)
            }
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityLabel(state.summary)
    }
}
