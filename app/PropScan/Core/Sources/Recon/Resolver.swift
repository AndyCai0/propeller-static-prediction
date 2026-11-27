import Foundation

// 一次重解（步骤 5、6 与验收数）的入口（2026-09-25，第二阶段第一批）。
// 调用顺序与 tools/incremental_reconstruct.py 的 output() 末尾（建距离图）加 solve_5_to_8 相同，
// 即 reconstruct_tabletop.py 第 342–447 行。这一批只在 Mac 上用回放数据运行（Core/Tests/run_resolve_replay.sh），
// 还没有接进 App 的界面与实时接收。

/// 这次重解的全局几何（由全局规则在"到目前为止的帧"上定出，见 incremental_reconstruct.output）。
public struct ResolveGeometry {
    public var Ttw: Mat4                  // T_table_from_world（T_tw2）
    public var Rcov: Double               // 展向线筛选用的半径（标称半径，没有时用估计值）
    public var zMid: Double               // 展向线的高度（桌面坐标系）
    public var halfLen: Double            // 粗外形范围（沿展向半长）
    public var halfWid: Double            // 粗外形范围（横向半宽）
    public var hHull: Double              // 粗外形高度上限
    public var support: SupportCylinder?  // 垫在桨下面的支撑物（桨高 > 0 时）
    public var Rnom: Double?              // 标称半径（mm）
    public init(Ttw: Mat4, Rcov: Double, zMid: Double, halfLen: Double, halfWid: Double, hHull: Double, support: SupportCylinder?, Rnom: Double?) {
        self.Ttw = Ttw; self.Rcov = Rcov; self.zMid = zMid; self.halfLen = halfLen; self.halfWid = halfWid; self.hHull = hHull
        self.support = support; self.Rnom = Rnom
    }
}

public struct ResolveParams {
    public var silStepMM = 0.1
    public var silOutlierFrac = 0.05
    public var silTolPx = 1.0
    public var measuredRadius = false
    public init() {}
}

public struct ResolveResult {
    public enum Stage: String { case sections, tooFewViewsAfterFilters = "too_few_views_after_filters", coarseHullEmpty = "coarse_hull_empty" }
    public var stage: Stage
    public var viewsAfterArea: [Int] = []
    public var viewsAfterSpan: [Int] = []
    public var coarseHullPoints: [(Double, Double, Double)] = []
    public var hullTolPx = 1.0
    public var align: ReconAlign?
    public var tips: ReconTipResult?
    public var TpwAligned: Mat4?          // align_from_hull 给的桨系
    public var Tpw: Mat4?                 // 叶尖定准之后
    public var Rmeasured: Double?
    public var Rused: Double?
    public var hubOffsetBeforeMM: Double?
    public var nRecentred = 0
    public var nSupportMasked = 0
    public var rows: [SectionRow] = []
    /// 各站各叶最后采用的弦线两端点（桨坐标系，2026-10-11 加，写 sections_3d.json 用）
    public var ends: [SectionEnd] = []
    public var tiltDeg: Double?
    /// 各步用时（秒）：build、filters、coarse_hull、tips_and_frame、recentre_support、sections（其中 carve、chord、contour）、compare
    public var timings = [(String, Double)]()
    public var diameterIn: Double? { Rmeasured.map { 2 * $0 / 25.4 } }
}

public final class Resolver {
    public let gpu: ReconGPU
    public var params = ResolveParams()
    public var trace: SectionTrace?
    /// 检查点（只供回放核对）：每一步做完后调用，参数是步名与当前视角
    public var checkpoint: ((String, [ReconView]) throws -> Void)?
    /// 最近一次重解叶尖定准之后的桨坐标系（只供核对）
    public private(set) var lastTpw: Mat4?

    public init(gpu: ReconGPU) { self.gpu = gpu }

    @inline(__always) static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    /// 建距离图加步骤 5、6。inputs 是这次选中的视角（缓存条目），顺序与 Python 相同。
    public func solve(_ inputs: [ReconViewInput], geometry g: ResolveGeometry, pe0: ReferenceTable?, uiuc: ReferenceTable?,
                      existing: [Int: ReconGPUView] = [:]) throws -> (ResolveResult, [ReconView], ReconReport.Summary?) {
        var T = [(String, Double)]()
        var t = Resolver.now()
        func lap(_ name: String) { let n = Resolver.now(); T.append((name, Double(n - t) / 1e9)); t = n }
        // 检查点的用时不计入各步
        func check(_ name: String, _ vs: [ReconView]) throws {
            guard let cp = checkpoint else { return }
            let c0 = Resolver.now()
            try cp(name, vs)
            t += Resolver.now() - c0
        }
        var views = try ReconSteps.buildViews(inputs, gpu: gpu, Ttw: g.Ttw, support: g.support, existing: existing)
        lap("build_views")
        try check("build", views)
        var res = ResolveResult(stage: .sections)
        views = ReconSteps.filterByArea(views, Ttw: g.Ttw)
        res.viewsAfterArea = views.map { $0.key }
        views = ReconSteps.filterBySpan(views, Ttw: g.Ttw, R: g.Rcov, zMid: g.zMid)
        res.viewsAfterSpan = views.map { $0.key }
        lap("step5_filters")
        if views.count < 12 { res.stage = .tooFewViewsAfterFilters; res.timings = T; return (res, views, nil) }
        var pts = try ReconSteps.coarseHull(views, gpu: gpu, Ttw: g.Ttw, halfLength: g.halfLen, halfWidth: g.halfWid, hMax: g.hHull, voxel: 1.0)
        var hullTol = 1.0
        for (tol, frac) in [(4.0, 0.12), (8.0, 0.15), (16.0, 0.20)] {
            if pts.count >= 200 { break }
            pts = try ReconSteps.coarseHull(views, gpu: gpu, Ttw: g.Ttw, halfLength: g.halfLen, halfWidth: g.halfWid, hMax: g.hHull, voxel: 1.0,
                                            outlierFrac: frac, tolPx: tol)
            hullTol = tol
        }
        res.coarseHullPoints = pts
        res.hullTolPx = hullTol
        lap("step5_coarse_hull")
        if pts.count < 200 { res.stage = .coarseHullEmpty; res.timings = T; return (res, views, nil) }
        let al = ReconSteps.alignFromHull(pts, Ttw: g.Ttw)
        res.align = al
        res.TpwAligned = al.Tpw
        var Tpw = al.Tpw
        var Rmm = al.R
        if g.support != nil { res.nSupportMasked = try ReconSteps.applySupportMask(views, gpu: gpu) }
        try check("apply_support_mask", views)
        let tips = try ReconSteps.refineTips(views, gpu: gpu, Ttw: g.Ttw, tipA: al.apexA, tipB: al.apexB, heightMM: al.hTip)
        res.tips = tips
        let (Tpw2, Rref) = ReconSteps.shiftPropFrame(Ttw: g.Ttw, tipA: tips.tipA, tipB: tips.tipB)
        Tpw = Tpw2
        Rmm = Rref
        res.Tpw = Tpw
        lastTpw = Tpw
        lap("step5_tips_and_frame")
        let Rmeasured = Rmm
        if let rn = g.Rnom, !params.measuredRadius { Rmm = rn }
        res.Rmeasured = Rmeasured
        res.Rused = Rmm
        if let sup = g.support {
            let M = g.Ttw * Tpw.inverse()
            let hub = (M[0, 3], M[1, 3])
            res.hubOffsetBeforeMM = (hub.0 * hub.0 + hub.1 * hub.1).squareRoot()
            res.nRecentred = try ReconSteps.recentreSupport(views, gpu: gpu, Ttw: g.Ttw, hubXY: hub, support: sup)
        }
        lap("step5_recentre_support")
        try check("recentre_support", views)
        let h95 = al.hullHeightP95
        let kth = max(1, PY.round(params.silOutlierFrac * Double(views.count)))
        var sp = SectionSolver.Params()
        sp.step = params.silStepMM
        sp.outliers = kth
        sp.tolPx = params.silTolPx
        sp.xRngDefault = (-1.0, h95 + 6.0)
        let endsLog = SectionEndsLog()
        var rows = try SectionSolver.extractSections(views, gpu: gpu, Tpw: Tpw, R: Rmm, params: sp, trace: trace, ends: endsLog)
        res.ends = endsLog.items
        lap("step6_sections")
        for i in rows.indices {
            if rows[i]["c_R"] == nil { rows[i]["c_R"] = .null }
            if rows[i]["beta_deg"] == nil { rows[i]["beta_deg"] = .null }
            if rows[i]["n_points_A"] == nil { rows[i]["n_points_A"] = .i(0) }
            if rows[i]["n_points_B"] == nil { rows[i]["n_points_B"] = .i(0) }
        }
        ReconReport.applyPrimarySilhouette(&rows)
        for i in rows.indices { for (k, v) in ReconReport.bladeUncertainty(rows[i]) { rows[i][k] = v } }
        var tilt = [Double]()
        for r in rows {
            if let a = r["beta_deg_A_sil"]?.double, let b = r["beta_deg_B_sil"]?.double, let s = r["r_R"]?.double, 0.3 <= s && s <= 0.9 {
                tilt.append(0.5 * (a - b))
            }
        }
        res.tiltDeg = tilt.isEmpty ? nil : NP.median(tilt)
        let (_, summary) = ReconReport.buildCompare(rows, pe0: pe0, uiuc: uiuc)
        lap("step8_compare")
        res.rows = rows
        res.timings = T
        return (res, views, summary)
    }
}
