import Foundation

// 各站各叶弦线两端点的三维坐标文件 sections_3d.json（2026-10-11 加，Mac 端三维预览用）。
// 重建器在写 final/、strict/ 的 sections.csv 与 compare.json 时另写这一份，那两个文件的内容不变。
// 坐标都在这一次采集的桨坐标系（mm）：X 推力轴（桌面法向朝上）、Y 横向（= Z × X）、Z 展向（A 叶为 +Z），原点在两叶尖中点，
// 原点的高度在桌面坐标系 z = 0（桨垫高时是桨的中间高度以下 15 mm，即 GlobalGeometry.planeBelow；贴桌时是桌面）。
// 端点就是 sections.csv 那一行弦长与桨叶角所用的两点：c = |Q − P|，β = atan2(|ΔX|, |ΔY|)。
// 另存每站每叶的外包轮廓（contour_uv）与端点的截面坐标（chord_uv），键名与写法照 reconstruct_tabletop.py --contours-out 的
// sections_contours.json（contour_{叶}、chord_{叶}）。外包轮廓只能比实物大，画不出凹面；采集时朝下的一面看不全，那一侧偏厚。
// 厚度：Swift 版重建还没有厚度量测（9-28 的单帧法向总宽度只在 Python 试验脚本里，见 DESIGN §13.32 与 reselect 报告），
// 所以 thickness 一节写 null；以后有了再加，读的一方按缺省处理。

public enum Sections3DFile {
    public static let fileName = "sections_3d.json"
    public static let format = "propscan_sections_3d"
    public static let version = 1

    /// 写文件用的字典（键名见 Sections3D 的解码）。support 是这次重解用的支撑物圆柱（桌面坐标系的 z，换到桨系就是 X）。
    public static func object(res: ResolveResult, model: String, tCapture: Double, strict: Bool, final: Bool, midPlaneXMM: Double,
                              heightAboveTableMM: Double?, support: SupportCylinder?) -> [String: Any] {
        let R = res.Rused ?? 0
        var ends = [[String: Any]]()
        for e in res.ends {
            let d = (e.Q.0 - e.P.0, e.Q.1 - e.P.1)
            let c = (d.0 * d.0 + d.1 * d.1).squareRoot()
            // 与 SectionSolver 里桨叶角的写法相同（PY.degrees(atan2(|ΔX|, |ΔY|))），读的一方可直接与 sections.csv 比较
            let beta = PY.degrees(atan2(abs(d.0), abs(d.1)))
            var row: [String: Any] = ["r_R": e.rR, "blade": e.blade, "r_mm": e.rMM,
                                      "P": [e.P.0, e.P.1, e.zMM], "Q": [e.Q.0, e.Q.1, e.zMM],
                                      "source": e.fromEdges ? "edge_lines" : "outline_ends", "open": e.open,
                                      "chord_mm": c, "c_R": R > 0 ? c / R : NSNull(), "beta_deg": beta]
            row["converged"] = e.converged.map { $0 as Any } ?? NSNull()
            // 与 reconstruct_tabletop.py --contours-out 的 sections_contours.json 同一口径（截面坐标 (X, ±Y)，B 叶横向取反，三位小数），
            // 便于两边互相核对：contour_uv 对应 contour_{叶}，chord_uv 对应 chord_{叶}
            let sg = e.blade == "A" ? 1.0 : -1.0
            func r3(_ x: Double) -> Double { (x * 1000).rounded() / 1000 }
            row["contour_uv"] = e.contourUV.map { [r3($0.0), r3($0.1)] }
            row["chord_uv"] = [[e.P.0, sg * e.P.1], [e.Q.0, sg * e.Q.1]]
            ends.append(row)
        }
        var frame: [String: Any] = [
            "axes": "X 推力轴（桌面法向朝上），Y = Z × X，Z 展向（A 叶为 +Z）；原点在两叶尖中点、桌面坐标系 z = 0；单位 mm",
            "R_mm": res.Rused.map { $0 as Any } ?? NSNull(), "R_measured_mm": res.Rmeasured.map { $0 as Any } ?? NSNull(),
            "mid_plane_x_mm": midPlaneXMM,
            "mid_plane_note": "粗外形与分割用的展向线高度：垫高时是桨的中间高度（planeBelow），贴桌时 6 mm，翻面对齐的初值用它"]
        if let T = res.Tpw { frame["T_prop_from_world"] = T.m }
        var sup: Any = NSNull()
        if let s = support { sup = ["radius_mm": s.radiusMM, "top_x_mm": s.zTopMM, "bottom_x_mm": s.zBottomMM] }
        return ["format": format, "version": version, "writer": "PropScanCore IncrementalReconstructor（Swift，实时建模）",
                "prop_model": model, "t_capture_s": tCapture, "strict": strict, "final": final,
                "height_above_table_mm": heightAboveTableMM.map { $0 as Any } ?? NSNull(), "support": sup,
                "frame": frame, "ends": ends, "thickness": NSNull(),
                "thickness_note": "Swift 版重建还没有截面厚度量测，这一项留空"]
    }
}

/// sections_3d.json 读进来的样子。
public struct Sections3D: Decodable {
    public struct Frame: Decodable {
        public var R_mm: Double?
        public var R_measured_mm: Double?
        public var mid_plane_x_mm: Double?
        public var T_prop_from_world: [Double]?
    }
    public struct Support: Decodable {
        public var radius_mm: Double?
        public var top_x_mm: Double?
        public var bottom_x_mm: Double?
    }
    public struct End: Decodable {
        public var r_R: Double
        public var blade: String
        public var r_mm: Double
        public var P: [Double]
        public var Q: [Double]
        public var source: String
        public var open: Bool
        public var chord_mm: Double
        public var c_R: Double?
        public var beta_deg: Double
        public var converged: Bool?
        /// 外包轮廓（截面坐标 (X, ±Y)，B 叶横向取反）；2026-10-11 第一版文件没有这一项
        public var contour_uv: [[Double]]?
        /// 外包轮廓换成桨坐标系的三维点
        public var contour3D: [SIMD3<Double>] {
            let sg = blade == "A" ? 1.0 : -1.0
            return (contour_uv ?? []).map { SIMD3($0[0], sg * $0[1], P[2]) }
        }
        /// 边界线求出的端点（不是外包区域两端的退路）
        public var fromEdges: Bool { source == "edge_lines" }
        public var p: SIMD3<Double> { SIMD3(P[0], P[1], P[2]) }
        public var q: SIMD3<Double> { SIMD3(Q[0], Q[1], Q[2]) }
    }
    public var format: String
    public var version: Int
    public var prop_model: String?
    public var t_capture_s: Double?
    public var strict: Bool?
    public var final: Bool?
    public var height_above_table_mm: Double?
    public var support: Support?
    public var frame: Frame
    public var ends: [End]

    public static func load(_ url: URL) -> Sections3D? {
        guard let d = try? Data(contentsOf: url), let s = try? JSONDecoder().decode(Sections3D.self, from: d),
              s.format == Sections3DFile.format else { return nil }
        return s
    }

    /// 某站某叶的端点（r/R 按两位小数比较）
    public func end(_ rR: Double, _ blade: String) -> End? {
        ends.first { abs($0.r_R - rR) < 1e-6 && $0.blade == blade }
    }
}
