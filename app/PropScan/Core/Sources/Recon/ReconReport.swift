import Foundation

// 验收数与截面表（2026-09-25，第二阶段第一批；移植清单第 24 项）。
// 与 Python 的对应：report.apply_primary / blade_uncertainty / build_compare / write_sections_csv，refs.interp / load_uiuc。
// 验收线（PLAN.md §6）：r/R 0.35 到 0.85，c/R 中位绝对相对误差 ≤ 5%，β 中位绝对差 ≤ 1.5°。

/// 参照几何表：[(r/R, c/R, β°)]，按 r/R 升序。
public struct ReferenceTable {
    public var name: String
    public var rows: [(Double, Double, Double)]
    public init(name: String, rows: [(Double, Double, Double)]) {
        self.name = name
        self.rows = rows.sorted { $0.0 < $1.0 }
    }

    /// refs.load_uiuc：每行前三个数（r/R、c/R、β），读不成数的行跳过。
    public static func uiuc(text: String, name: String = "uiuc") -> ReferenceTable {
        var rows = [(Double, Double, Double)]()
        for ln in text.split(omittingEmptySubsequences: false, whereSeparator: { $0 == "\n" || $0 == "\r" }) {
            let f = ln.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if f.count < 3 { continue }
            if let a = Double(f[0]), let b = Double(f[1]), let c = Double(f[2]) { rows.append((a, b, c)) }
        }
        return ReferenceTable(name: name, rows: rows)
    }

    /// refs.interp：线性插值（两端容差 1e-9），超出范围返回 nil。col 1 = c/R，2 = β。
    public func interp(_ col: Int, _ x: Double) -> Double? {
        let xs = rows.map { $0.0 }
        let ys = rows.map { col == 1 ? $0.1 : $0.2 }
        if xs.isEmpty || x < xs[0] - 1e-9 || x > xs[xs.count - 1] + 1e-9 { return nil }
        for i in 0..<(xs.count - 1) where xs[i] - 1e-9 <= x && x <= xs[i + 1] + 1e-9 {
            let dx = xs[i + 1] - xs[i]
            if abs(dx) < 1e-12 { return ys[i] }
            let t = (x - xs[i]) / dx
            return ys[i] + t * (ys[i + 1] - ys[i])
        }
        return ys[ys.count - 1]
    }
}

public enum ReconReport {
    public static let band = (0.35, 0.85)
    public static let lineCR = 0.05
    public static let lineBeta = 1.5

    @inline(__always) static func inBand(_ x: Double) -> Bool { band.0 - 1e-9 <= x && x <= band.1 + 1e-9 }

    /// report.apply_primary(rows, "silhouette")
    public static func applyPrimarySilhouette(_ rows: inout [SectionRow]) {
        for i in rows.indices {
            rows[i]["c_R_depth"] = rows[i]["c_R"] ?? .null
            rows[i]["beta_deg_depth"] = rows[i]["beta_deg"] ?? .null
            let c = rows[i]["c_R_sil"] ?? .null, b = rows[i]["beta_deg_sil"] ?? .null
            if !c.isNull && !b.isNull {
                rows[i]["c_R"] = c; rows[i]["beta_deg"] = b
            } else {
                rows[i]["c_R"] = .null; rows[i]["beta_deg"] = .null
            }
            rows[i]["source"] = .s("silhouette")
        }
    }

    /// report.blade_uncertainty（轮廓法）：两叶全差与可信标志。
    public static func bladeUncertainty(_ r: SectionRow) -> SectionRow {
        func dv(_ k: String) -> Double? { r[k]?.double }
        let ca = dv("c_R_A_sil"), cb = dv("c_R_B_sil"), ba = dv("beta_deg_A_sil"), bb = dv("beta_deg_B_sil")
        var cg: Double? = nil, bg: Double? = nil
        if let a = ca, let b = cb, a.isFinite, b.isFinite, a > 0, b > 0 { cg = abs(a - b) / ((a + b) / 2) }
        if let a = ba, let b = bb, a.isFinite, b.isFinite { bg = abs(a - b) }
        let closed = ["A", "B"].allSatisfy { r["open_\($0)_sil"] == .b(false) }
        var solved = true
        for b in ["A", "B"] { if let v = r["reliable_\(b)_sil"] { solved = solved && (v == .b(true)) } }
        let rel = cg != nil && bg != nil && bg! <= lineBeta && closed && solved
        return ["beta_ab_gap_deg": bg.rv, "c_R_ab_gap": cg.rv, "ab_reliable": .b(rel), "ab_gap_source": .s("blade_pair")]
    }

    public struct Summary {
        public var nStations = 0
        public var cRUIUC: Double?, betaUIUC: Double?, cRPE0: Double?, betaPE0: Double?
        public var cRUIUCMax: Double?, betaUIUCMax: Double?
        public var nReliable = 0, nBand = 0
        public var unreliable = [Double]()
        public var abCR: Double?, abBeta: Double?, abBetaMax: Double?, abN = 0
        public var unconverged = [String]()
    }

    public struct Station {
        public var rR: Double
        public var cR: Double?, beta: Double?
        public var cRA: Double?, cRB: Double?, betaA: Double?, betaB: Double?
        public var reliable: Bool
        public var openA: Bool?, openB: Bool?
        public var cRUIUC: Double?, betaUIUC: Double?, cRPE0: Double?, betaPE0: Double?
        public var relerrUIUC: Double?, diffUIUC: Double?, relerrPE0: Double?, diffPE0: Double?
    }

    /// report.build_compare 的主要部分：各站位与两份参照的差、验收汇总、可信站、两叶差。
    public static func buildCompare(_ rows: [SectionRow], pe0: ReferenceTable?, uiuc: ReferenceTable?) -> ([Station], Summary) {
        var st = [Station]()
        for r in rows {
            let s = r["r_R"]!.double!
            let bu = bladeUncertainty(r)
            var x = Station(rR: s, cR: r["c_R"]?.double, beta: r["beta_deg"]?.double, cRA: r["c_R_A_sil"]?.double, cRB: r["c_R_B_sil"]?.double,
                            betaA: r["beta_deg_A_sil"]?.double, betaB: r["beta_deg_B_sil"]?.double, reliable: bu["ab_reliable"] == .b(true),
                            openA: r["open_A_sil"]?.bool, openB: r["open_B_sil"]?.bool)
            if let u = uiuc {
                x.cRUIUC = u.interp(1, s); x.betaUIUC = u.interp(2, s)
                if let c = x.cRUIUC, c != 0, let m = x.cR { x.relerrUIUC = (m - c) / c }
                if let b = x.betaUIUC, let m = x.beta { x.diffUIUC = m - b }
            }
            if let p = pe0 {
                x.cRPE0 = p.interp(1, s); x.betaPE0 = p.interp(2, s)
                if let c = x.cRPE0, c != 0, let m = x.cR { x.relerrPE0 = (m - c) / c }
                if let b = x.betaPE0, let m = x.beta { x.diffPE0 = m - b }
            }
            st.append(x)
        }
        var sm = Summary()
        let bandSt = st.filter { inBand($0.rR) }
        sm.nBand = bandSt.count
        sm.nReliable = bandSt.filter { $0.reliable }.count
        sm.unreliable = bandSt.filter { !$0.reliable }.map { $0.rR }
        let ceU = bandSt.compactMap { $0.relerrUIUC }.map { abs($0) }, beU = bandSt.compactMap { $0.diffUIUC }.map { abs($0) }
        let ceP = bandSt.compactMap { $0.relerrPE0 }.map { abs($0) }, beP = bandSt.compactMap { $0.diffPE0 }.map { abs($0) }
        sm.nStations = ceU.count
        sm.cRUIUC = ceU.isEmpty ? nil : PY.statMedian(ceU)
        sm.betaUIUC = beU.isEmpty ? nil : PY.statMedian(beU)
        sm.cRUIUCMax = ceU.max(); sm.betaUIUCMax = beU.max()
        sm.cRPE0 = ceP.isEmpty ? nil : PY.statMedian(ceP)
        sm.betaPE0 = beP.isEmpty ? nil : PY.statMedian(beP)
        var dc = [Double](), db = [Double]()
        for r in bandSt {
            if r.openA == true || r.openB == true { continue }
            if let a = r.cRA, let b = r.cRB, a != 0, b != 0 { dc.append(abs(a - b) / a) }
            if let a = r.betaA, let b = r.betaB { db.append(abs(a - b)) }
        }
        sm.abCR = dc.isEmpty ? nil : PY.statMedian(dc)
        sm.abBeta = db.isEmpty ? nil : PY.statMedian(db)
        sm.abBetaMax = db.max()
        sm.abN = db.count
        for r in rows {
            for b in ["A", "B"] where r["chord_converged_\(b)_sil"] == .b(false) {
                sm.unconverged.append(String(format: "%.2f", r["r_R"]!.double!) + b)
            }
        }
        return (st, sm)
    }

    /// report.write_sections_csv 的同一格式（列、顺序、浮点按 %.6g、None 写空、布尔写 True/False）。
    public static func sectionsCSV(_ rows0: [SectionRow]) -> String {
        var rows = rows0
        var cols = ["r_R", "c_R", "beta_deg", "source", "c_R_depth", "beta_deg_depth", "c_R_sil", "beta_deg_sil",
                    "c_R_proj", "beta_deg_proj", "c_R_A", "c_R_B", "beta_deg_A", "beta_deg_B",
                    "c_R_A_sil", "c_R_B_sil", "beta_deg_A_sil", "beta_deg_B_sil", "open_A_sil", "open_B_sil",
                    "n_points_A", "n_points_B", "n_views_A_sil", "n_views_B_sil", "r_mm",
                    "chord_views_A_sil", "chord_views_B_sil", "chord_spread_mm_A_sil", "chord_spread_mm_B_sil"]
        cols += ["beta_ab_gap_deg", "c_R_ab_gap", "ab_reliable", "ab_gap_source"]
        cols += ["A", "B"].filter { b in rows.contains { $0["reliable_\(b)_sil"] != nil } }.map { "reliable_\($0)_sil" }
        for blade in ["A", "B"] {
            cols += ["chord_last_update_mm_\(blade)_sil", "chord_last_update_deg_\(blade)_sil"]
            if rows.contains(where: { $0["chord_passes_\(blade)_sil"] != nil }) {
                cols += ["chord_passes_\(blade)_sil", "chord_converged_\(blade)_sil"]
            }
            if rows.contains(where: { $0["carve_outliers_\(blade)_sil"] != nil }) { cols += ["carve_outliers_\(blade)_sil"] }
            for end in ["P", "Q"] { cols += ["chord_views_\(end)_\(blade)_sil", "chord_two_d_\(end)_\(blade)_sil"] }
        }
        var out = cols.joined(separator: ",") + "\r\n"
        for i in rows.indices {
            for (k, v) in bladeUncertainty(rows[i]) { rows[i][k] = v }
            let cells = cols.map { c -> String in
                switch rows[i][c] ?? .null {
                case .null: return ""
                case .d(let x): return pyG6(x)
                case .i(let x): return String(x)
                case .b(let x): return x ? "True" : "False"
                case .s(let x): return x
                }
            }
            out += cells.joined(separator: ",") + "\r\n"
        }
        return out
    }

    /// Python 的 f"{x:.6g}"
    public static func pyG6(_ x: Double) -> String {
        if x.isNaN { return "nan" }
        if x.isInfinite { return x > 0 ? "inf" : "-inf" }
        return String(format: "%.6g", x)
    }
}
