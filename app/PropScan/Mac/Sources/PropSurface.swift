import Foundation
import PropScanCore
import SceneKit
import simd

/// 三维预览的场景（2026-10-11 加）：量到的点 + 按截面补出的桨面。
///
/// 量到的：每站每叶弦线两端点与外包轮廓（sections_3d.json），本次一种颜色，另一面（换到本次坐标系后）另一种颜色，两端之间连一条细线。
/// 外包轮廓是各视角剪影在截面平面上的公共部分，只能比实物大，画不出凹面；采集时朝下的一面看不全，那一侧偏厚。
/// 补出的（半透明灰色）：
///   - 每站按截面表（合并时是合并值，单次时是这一次的主结果）的弦长 c 与桨叶角 β 放一个截面：弦线中点取量到的两端点中点
///     （两次都有时取平均），弦线朝向取量到的那条弦线的斜向（只用它的正负，角度用 β），截面形状用 Clark Y；
///   - 相邻两站之间用直纹面连起来；毂画成一个圆柱。
///
/// Clark Y：坐标取自 UIUC Airfoil Coordinates Database（Selig）的 clarky.dat，项目里的副本在
/// notes/workflow_lab/2026-09-24_bemt_v2/pe0_thickness/airfoils/clarky.dat（不进 git），这里取表里的 20 个弦向位置，
/// 另加 x/c = 0.005 一点（由表中 0.004、0.008 两点线性插值），共 21 个。
/// 选它的理由：下表面近似平直，是小型螺旋桨常用的低速翼型；项目的叶素动量计算（2026-09-24 bemt_v2）与 9-28 的截面厚度试验
/// （notes/workflow_lab/2026-09-28_convex_section/reselect/REPORT.md：设计截面取“按 PE0 厚度比缩放的 Clark-Y”）都用它，口径一致。
/// 原始最大厚度约为弦长的 11.7%，这里按假设的厚度比整体缩放上下表面（只缩厚度方向）。
///
/// 厚度比（假设，没有量）：r/R ≤ 0.20 取 0.24，0.40 取 0.18，0.60 取 0.15，0.80 取 0.135，1.00 取 0.125，中间线性插值。
/// 取值是按 APC 11x5、11x9 两个 PE0 文件 THICKNESS RATIO 一列的走势取整的（两支桨这一列几乎相同），只用于画图，不进入任何计算。
///
/// 正反面与翼型朝向：正面朝上时前缘是两端里高的一端（X 大）、吸力面（拱起的一面）朝上；反面朝上时都反过来（9-28 截面试验的同一约定）。
/// 毂（假设）：半径 0.07 R、高 0.08 R 的圆柱，轴沿推力轴，中心在桨的中间平面。
///
/// 坐标：场景 (x, y, z) = 桨系 (Z, X, Y)，即展向朝右、推力轴朝上；单位 mm。
enum PropSurface {
    // Clark Y（x/c、上表面、下表面），前缘到后缘
    static let clarkY: [(x: Double, yu: Double, yl: Double)] = [
        (0.0000, 0.0000000, 0.0000000), (0.0050, 0.0101266, -0.0114560),
        (0.0120, 0.0178581, -0.0169733), (0.0300, 0.0330215, -0.0226056), (0.0500, 0.0442753, -0.0260452),
        (0.0800, 0.0564308, -0.0284595), (0.1200, 0.0686204, -0.0299633), (0.1600, 0.0775707, -0.0302546),
        (0.2000, 0.0839202, -0.0296656), (0.2600, 0.0890840, -0.0278164), (0.3200, 0.0911857, -0.0255565),
        (0.3800, 0.0915212, -0.0233606), (0.4400, 0.0897175, -0.0211708), (0.5000, 0.0858772, -0.0189619),
        (0.5800, 0.0781451, -0.0160232), (0.6600, 0.0676046, -0.0130862), (0.7400, 0.0547675, -0.0101478),
        (0.8200, 0.0400245, -0.0072098), (0.9000, 0.0235025, -0.0042718), (0.9600, 0.0100232, -0.0020683),
        (1.0000, 0.0005993, -0.0005993)]
    static let clarkYThickness = 0.1170

    /// 假设的厚度比分布（见上）
    static let thicknessRatio: [(rR: Double, tc: Double)] = [(0.20, 0.24), (0.40, 0.18), (0.60, 0.15), (0.80, 0.135), (1.00, 0.125)]
    static let hubRadiusFrac = 0.07, hubHeightFrac = 0.08

    static func tc(_ s: Double) -> Double {
        let t = thicknessRatio
        if s <= t[0].rR { return t[0].tc }
        for i in 0..<(t.count - 1) where s <= t[i + 1].rR {
            let f = (s - t[i].rR) / (t[i + 1].rR - t[i].rR)
            return t[i].tc + f * (t[i + 1].tc - t[i].tc)
        }
        return t[t.count - 1].tc
    }

    @inline(__always) static func sv(_ p: SIMD3<Double>) -> SCNVector3 { SCNVector3(CGFloat(p.z), CGFloat(p.x), CGFloat(p.y)) }

    // MARK: - 输入

    /// 一个截面的放置：中点（X、Y）、斜向正负、所在的 Z
    struct Placement {
        var mid: SIMD2<Double>
        var slopeSign: Double          // 量到的弦线 ΔX·ΔY 的正负
    }

    struct Input {
        var primary: Sections3D?
        var other: Sections3D?
        var otherToPrimary: Rigid3?    // 另一面坐标 → 本次坐标
        var table: MergedSections
        var RMM: Double
        var primaryIsBack: Bool
        var midPlaneX: Double
    }

    /// 某站某叶（本次坐标系里的叶名）的放置：两次都有就取平均。
    static func placement(_ inp: Input, _ s: Double, _ blade: String) -> Placement? {
        var mids = [SIMD2<Double>](), slope: Double? = nil
        if let e = inp.primary?.end(s, blade) {
            mids.append(SIMD2(0.5 * (e.P[0] + e.Q[0]), 0.5 * (e.P[1] + e.Q[1])))
            slope = (e.Q[0] - e.P[0]) * (e.Q[1] - e.P[1])
        }
        if let o = inp.other, let T = inp.otherToPrimary {
            for e in o.ends where abs(e.r_R - s) < 1e-6 {
                let p = T.apply(e.p), q = T.apply(e.q)
                guard (p.z >= 0 ? "A" : "B") == blade else { continue }
                mids.append(SIMD2(0.5 * (p.x + q.x), 0.5 * (p.y + q.y)))
                if slope == nil { slope = (q.x - p.x) * (q.y - p.y) }
            }
        }
        guard !mids.isEmpty, let sl = slope else { return nil }
        return Placement(mid: mids.reduce(.zero, +) / Double(mids.count), slopeSign: sl >= 0 ? 1 : -1)
    }

    /// 一个截面的轮廓点（桨系），上表面从后缘到前缘，再下表面从前缘到后缘。
    static func sectionLoop(_ inp: Input, s: Double, blade: String, cR: Double, betaDeg: Double) -> [SIMD3<Double>]? {
        guard let pl = placement(inp, s, blade) else { return nil }
        let c = cR * inp.RMM
        let b = betaDeg * .pi / 180
        // 弦向单位向量，X 分量为正（指向高的一端）
        let eUp = SIMD2(sin(b), cos(b) * pl.slopeSign)
        let back = inp.primaryIsBack
        let le = pl.mid + (back ? -0.5 : 0.5) * c * eUp
        let te = pl.mid - (back ? -0.5 : 0.5) * c * eUp
        let eLT = (te - le) / max(c, 1e-9)
        // 吸力面的法向：正面朝上时 X 分量为正，反面朝上时为负
        var n = SIMD2(-eLT.y, eLT.x)
        if (n.x > 0) == back { n = -n }
        let k = tc(s) / clarkYThickness
        let z = (blade == "A" ? 1.0 : -1.0) * min(s * inp.RMM, inp.RMM)
        var pts = [SIMD3<Double>]()
        for a in clarkY.reversed() {
            let p = le + a.x * c * eLT + k * a.yu * c * n
            pts.append(SIMD3(p.x, p.y, z))
        }
        for a in clarkY.dropFirst() {
            let p = le + a.x * c * eLT + k * a.yl * c * n
            pts.append(SIMD3(p.x, p.y, z))
        }
        return pts
    }

    // MARK: - 场景

    static let primaryColour = NSColor(calibratedRed: 0.93, green: 0.45, blue: 0.10, alpha: 1)   // 橙
    static let otherColour = NSColor(calibratedRed: 0.12, green: 0.45, blue: 0.90, alpha: 1)     // 蓝
    static let surfaceColour = NSColor(calibratedWhite: 0.62, alpha: 1)
    static let selectColour = NSColor(calibratedRed: 0.98, green: 0.82, blue: 0.10, alpha: 1)

    static func material(_ c: NSColor, transparency: CGFloat = 1, lit: Bool = true) -> SCNMaterial {
        let m = SCNMaterial()
        m.diffuse.contents = c
        m.transparency = transparency
        m.isDoubleSided = true
        m.lightingModel = lit ? .blinn : .constant
        if transparency < 1 { m.writesToDepthBuffer = false; m.blendMode = .alpha }
        return m
    }

    /// 整个场景。返回根节点；可点的节点名：
    ///   "pt|<r/R>|<叶>|primary|other"（端点小球）、"surf|<叶>"（补出的桨面，点到哪一站按 Z 换算）
    static func build(_ inp: Input) -> SCNNode {
        let top = SCNNode()
        // 三组可分别开关：补出的桨面与毂、量到的端点、量到的外包轮廓
        let root = SCNNode(); root.name = "group|surface"
        let ptsGroup = SCNNode(); ptsGroup.name = "group|points"
        let ctGroup = SCNNode(); ctGroup.name = "group|contours"
        top.addChildNode(root); top.addChildNode(ptsGroup); top.addChildNode(ctGroup)
        // 补出的桨面
        let surfMat = material(surfaceColour, transparency: 0.42)
        for blade in ["A", "B"] {
            var loops = [(Double, [SIMD3<Double>])]()
            // 弦长几乎为零的站（毂区被支撑物挡住、外包区域只剩一点）不放截面，否则桨面在根部收成一个尖
            for st in inp.table.table where st.rR >= 0.15 - 1e-9 && st.cR >= 0.03 {
                if let l = sectionLoop(inp, s: st.rR, blade: blade, cR: st.cR, betaDeg: st.betaDeg) { loops.append((st.rR, l)) }
            }
            if loops.count >= 2, let g = loft(loops.map { $0.1 }) {
                g.materials = [surfMat]
                let n = SCNNode(geometry: g)
                n.name = "surf|\(blade)"
                n.renderingOrder = 10
                root.addChildNode(n)
            }
        }
        // 毂（假设尺寸）
        let hub = SCNCylinder(radius: CGFloat(hubRadiusFrac * inp.RMM), height: CGFloat(hubHeightFrac * inp.RMM))
        hub.radialSegmentCount = 48
        hub.materials = [material(surfaceColour, transparency: 0.42)]
        let hn = SCNNode(geometry: hub)
        hn.position = sv(SIMD3(inp.midPlaneX, 0, 0))
        hn.renderingOrder = 10
        root.addChildNode(hn)
        // 推力轴（细线，只作方向参考）
        root.addChildNode(lineNode([SIMD3(inp.midPlaneX - 40, 0, 0), SIMD3(inp.midPlaneX + 40, 0, 0)], NSColor(calibratedWhite: 0.45, alpha: 1)))
        // 量到的点与外包轮廓
        if let p = inp.primary {
            addPoints(ptsGroup, p, nil, "primary", primaryColour, inp.RMM)
            addContours(ctGroup, p, nil, primaryColour)
        }
        if let o = inp.other, let T = inp.otherToPrimary {
            addPoints(ptsGroup, o, T, "other", otherColour, inp.RMM)
            addContours(ctGroup, o, T, otherColour)
        }
        return top
    }

    /// 各站各叶的外包轮廓（闭合折线）。外包区域碰到取样范围边的站画淡色。
    static func addContours(_ root: SCNNode, _ s: Sections3D, _ T: Rigid3?, _ colour: NSColor) {
        var strong = [SIMD3<Double>](), faint = [SIMD3<Double>]()
        for e in s.ends {
            let c = e.contour3D.map { T?.apply($0) ?? $0 }
            guard c.count >= 3 else { continue }
            for i in 0..<c.count {
                let a = c[i], b = c[(i + 1) % c.count]
                if e.open { faint.append(a); faint.append(b) } else { strong.append(a); strong.append(b) }
            }
        }
        if !strong.isEmpty { root.addChildNode(lineNode(strong, colour.withAlphaComponent(0.9), pairs: true)) }
        if !faint.isEmpty { root.addChildNode(lineNode(faint, colour.withAlphaComponent(0.35), pairs: true)) }
    }

    static func addPoints(_ root: SCNNode, _ s: Sections3D, _ T: Rigid3?, _ tag: String, _ colour: NSColor, _ R: Double) {
        let solid = material(colour, lit: true)
        let faint = material(colour, transparency: 0.45)
        let r = CGFloat(max(0.9, 0.0085 * R))
        let ball = SCNSphere(radius: r); ball.segmentCount = 12; ball.materials = [solid]
        let ballFaint = SCNSphere(radius: r * 0.75); ballFaint.segmentCount = 10; ballFaint.materials = [faint]
        var segs = [SIMD3<Double>]()
        for e in s.ends {
            let p = T?.apply(e.p) ?? e.p, q = T?.apply(e.q) ?? e.q
            let blade = p.z >= 0 ? "A" : "B"
            // 边界线求出的端点画实心；退回外包区域两端的、或外包区域碰边的画小一号、半透明
            let good = e.fromEdges && !e.open
            for x in [p, q] {
                let n = SCNNode(geometry: good ? ball : ballFaint)
                n.position = sv(x)
                n.name = String(format: "pt|%.2f|%@|%@", e.r_R, blade, tag)
                root.addChildNode(n)
            }
            segs.append(p); segs.append(q)
        }
        root.addChildNode(lineNode(segs, colour, pairs: true))
    }

    /// 线段（pairs = true：每两点一段；否则折线）
    static func lineNode(_ pts: [SIMD3<Double>], _ colour: NSColor, pairs: Bool = false, closed: Bool = false) -> SCNNode {
        let v = pts.map(sv)
        var idx = [Int32]()
        if pairs {
            idx = (0..<Int32(v.count)).map { $0 }
        } else {
            for i in 0..<max(0, v.count - 1) { idx.append(Int32(i)); idx.append(Int32(i + 1)) }
            if closed && v.count > 2 { idx.append(Int32(v.count - 1)); idx.append(0) }
        }
        let g = SCNGeometry(sources: [SCNGeometrySource(vertices: v)], elements: [SCNGeometryElement(indices: idx, primitiveType: .line)])
        g.materials = [material(colour, lit: false)]
        return SCNNode(geometry: g)
    }

    /// 相邻截面（点数相同）之间连成三角面，两端各封一个面。
    static func loft(_ loops: [[SIMD3<Double>]]) -> SCNGeometry? {
        guard let m = loops.first?.count, m >= 3, loops.allSatisfy({ $0.count == m }) else { return nil }
        var verts = [SCNVector3]()
        for l in loops { verts.append(contentsOf: l.map(sv)) }
        var idx = [Int32]()
        for i in 0..<(loops.count - 1) {
            for j in 0..<m {
                let j2 = (j + 1) % m
                let a = Int32(i * m + j), b = Int32(i * m + j2), c = Int32((i + 1) * m + j), d = Int32((i + 1) * m + j2)
                idx += [a, c, b, b, c, d]
            }
        }
        // 两端封口：每个截面的中心点加扇形
        for (li, l) in [(0, loops[0]), (loops.count - 1, loops[loops.count - 1])] {
            let cen = l.reduce(SIMD3<Double>.zero, +) / Double(m)
            let ci = Int32(verts.count)
            verts.append(sv(cen))
            for j in 0..<m { idx += [ci, Int32(li * m + j), Int32(li * m + (j + 1) % m)] }
        }
        let src = SCNGeometrySource(vertices: verts)
        let el = SCNGeometryElement(indices: idx, primitiveType: .triangles)
        let g = SCNGeometry(sources: [src, normals(verts, idx)], elements: [el])
        return g
    }

    /// 逐点法向（相邻三角形法向平均），让半透明面有明暗
    static func normals(_ v: [SCNVector3], _ idx: [Int32]) -> SCNGeometrySource {
        var n = [SIMD3<Double>](repeating: .zero, count: v.count)
        func d(_ p: SCNVector3) -> SIMD3<Double> { SIMD3(Double(p.x), Double(p.y), Double(p.z)) }
        var i = 0
        while i + 2 < idx.count {
            let a = Int(idx[i]), b = Int(idx[i + 1]), c = Int(idx[i + 2])
            let f = simd_cross(d(v[b]) - d(v[a]), d(v[c]) - d(v[a]))
            n[a] += f; n[b] += f; n[c] += f
            i += 3
        }
        let out = n.map { x -> SCNVector3 in
            let l = simd_length(x)
            let u = l > 0 ? x / l : SIMD3(0, 1, 0)
            return SCNVector3(CGFloat(u.x), CGFloat(u.y), CGFloat(u.z))
        }
        return SCNGeometrySource(normals: out)
    }

    /// 选中某站时的高亮：本次与另一面的弦线（粗一些的黄色线）与补出截面的轮廓。
    static func highlight(_ inp: Input, s: Double) -> SCNNode {
        let root = SCNNode()
        for blade in ["A", "B"] {
            if let st = inp.table.station(s), let c = st.cR, let b = st.betaDeg,
               let l = sectionLoop(inp, s: s, blade: blade, cR: c, betaDeg: b) {
                root.addChildNode(lineNode(l, selectColour, closed: true))
            }
        }
        let ring = SCNTorus(ringRadius: CGFloat(max(1.5, 0.012 * inp.RMM)), pipeRadius: 0.25)
        ring.materials = [material(selectColour, lit: false)]
        for blade in ["A", "B"] {
            guard let pl = placement(inp, s, blade) else { continue }
            let z = (blade == "A" ? 1.0 : -1.0) * min(s * inp.RMM, inp.RMM)
            let n = SCNNode(geometry: ring)
            n.position = sv(SIMD3(pl.mid.x, pl.mid.y, z))
            n.eulerAngles = SCNVector3(0, 0, CGFloat.pi / 2)      // 圆环面与截面平面重合（法向沿展向）
            root.addChildNode(n)
        }
        return root
    }
}
