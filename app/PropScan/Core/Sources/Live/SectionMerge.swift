import Foundation

// 正反面合并（2026-10-11，pipeline/tools/merge_tabletop.py 的 Swift 版；Mac 端三维预览与别的功能用）。
// 与 Python 的对应：
//   SectionsCSV.load              ← csv.DictReader（我们的 sections.csv 没有引号与逗号转义）
//   SectionMerge.readRun          ← merge_tabletop.read_sections（含 report.blade_uncertainty 与“已保存的可信判定”规则）
//   SectionMerge.merge            ← merge_tabletop.main 的合并部分：每站最多四个值（两次 × 两叶）取中位数，给极差，
//                                   两叶差各取各次的最大值，每次都在且都可信才算可信；再 report.apply_primary(rows, "silhouette")
//   MergedSections 的参照比较     ← report.build_compare 里 vs_uiuc、vs_pe0、vs_*_reliable 与 ab_quality 的部分
// 合并只读 sections.csv 里的六位有效数字（与 Python 读同一个文件得到同样的数），不读 sections_3d.json。

/// 读进来的 sections.csv：列名与各行（列名 → 字符串，空格子是空串）。
public struct SectionsCSV {
    public var columns: [String]
    public var rows: [[String: String]]
    public var source: URL?

    public static func load(_ url: URL) -> SectionsCSV? {
        guard let t = try? String(contentsOf: url, encoding: .utf8) else { return nil }
        var c = parse(t)
        c.source = url
        return c.columns.contains("r_R") ? c : nil
    }

    public static func parse(_ text: String) -> SectionsCSV {
        let lines = text.split(omittingEmptySubsequences: true, whereSeparator: { $0 == "\n" || $0 == "\r\n" || $0 == "\r" })
        guard let head = lines.first else { return SectionsCSV(columns: [], rows: []) }
        let cols = head.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
        var rows = [[String: String]]()
        for ln in lines.dropFirst() {
            let cells = ln.split(separator: ",", omittingEmptySubsequences: false).map(String.init)
            var r = [String: String]()
            for (i, c) in cols.enumerated() { r[c] = i < cells.count ? cells[i] : "" }
            rows.append(r)
        }
        return SectionsCSV(columns: cols, rows: rows)
    }
}

/// 合并前一次扫描的一站（read_sections 的 rows[s]）。
public struct MergeRunStation {
    public var cA: Double?, cB: Double?, bA: Double?, bB: Double?
    public var openA: Bool, openB: Bool
    public var betaABGapDeg: Double?
    public var cRABGap: Double?
    public var abReliable: Bool
}

/// 合并后（或单次）的一站。cR、betaDeg 是验收与别的功能用的主结果。
public struct MergedStation {
    public var rR: Double
    public var cR: Double?
    public var betaDeg: Double?
    public var nValues: Int                 // 参与中位数的值的个数（两次 × 两叶，最多 4）
    public var cRRange: Double?             // 这些值的极差（不少于两个值时）
    public var betaRangeDeg: Double?
    public var betaABGapDeg: Double?        // 两叶角差：合并时取各次的最大值，单次时是这一次的两叶全差
    public var cRABGap: Double?
    public var abReliable: Bool
    public var abGapSource: String          // "max_across_runs"（合并）或 "blade_pair"（单次）
    public var cRUIUC: Double?, betaUIUC: Double?, cRPE0: Double?, betaPE0: Double?
    public var relerrUIUC: Double?, diffUIUC: Double?, relerrPE0: Double?, diffPE0: Double?
}

/// 与一份参照比较的汇总（report._vs 与 build_compare 的 vs_* 同一口径，r/R 0.35–0.85）。
public struct MergedVs {
    public var nStations = 0
    public var cRMedianAbsRelErr: Double?
    public var cRMaxAbsRelErr: Double?
    public var betaMedianAbsDiffDeg: Double?
    public var betaMaxAbsDiffDeg: Double?
}

/// 合并结果（单次时也用同一个类型，nRuns = 1）。
/// 给别的功能（例如叶素动量估算）用的接口：`table`，或逐站的 `stations`；`RMM` 是 c/R、r/R 的归一化半径。
public struct MergedSections {
    public var stations: [MergedStation]
    public var nRuns: Int
    public var RMM: Double?
    public var sources: [URL]
    public var vsUIUC = MergedVs(), vsPE0 = MergedVs(), vsUIUCReliable = MergedVs(), vsPE0Reliable = MergedVs()
    public var nBand = 0, nReliableBand = 0
    public var unreliableBand = [Double]()

    /// 截面表：只含弦长与桨叶角都有值的站，按 r/R 升序。
    public var table: [(rR: Double, cR: Double, betaDeg: Double)] {
        stations.compactMap { s in
            guard let c = s.cR, let b = s.betaDeg, c.isFinite, b.isFinite else { return nil }
            return (s.rR, c, b)
        }
    }

    public func station(_ rR: Double) -> MergedStation? { stations.first { abs($0.rR - rR) < 1e-6 } }
}

public enum SectionMerge {
    static let lineBeta = 1.5

    /// Python 的 round(x, 2)（这里的 r/R 都是 0.05 的倍数，按两位小数取整即可）
    @inline(__always) static func round2(_ x: Double) -> Double { (x * 100).rounded(.toNearestOrEven) / 100 }

    static func num(_ r: [String: String], _ k: String) -> Double? {
        guard let v = r[k], !v.isEmpty else { return nil }
        return Double(v)
    }

    /// read_sections 对 open / reliable 列的读法：空格子是 None，其余 "true" / "1"（忽略大小写与空白）为真
    static func boolCell(_ v: String?) -> Bool?? {
        guard let v else { return .none }                           // 没有这一列
        if v.isEmpty { return .some(nil) }
        return .some(["true", "1"].contains(v.trimmingCharacters(in: .whitespaces).lowercased()))
    }

    /// merge_tabletop.read_sections：键是 round(r_R, 2)。
    public static func readRun(_ csv: SectionsCSV) -> [Double: MergeRunStation] {
        var out = [Double: MergeRunStation]()
        for r in csv.rows {
            guard let s0 = num(r, "r_R") else { continue }
            let ca = num(r, "c_R_A_sil"), cb = num(r, "c_R_B_sil"), ba = num(r, "beta_deg_A_sil"), bb = num(r, "beta_deg_B_sil")
            // report.blade_uncertainty(rec)（rec 没有 source 与 ab_gap_source，按轮廓法、两叶）
            func finite(_ v: Double?) -> Bool { v != nil && v!.isFinite }
            var cg: Double? = nil, bg: Double? = nil
            if finite(ca) && finite(cb) && ca! > 0 && cb! > 0 { cg = abs(ca! - cb!) / ((ca! + cb!) / 2) }
            if finite(ba) && finite(bb) { bg = abs(ba! - bb!) }
            let openCells = ["A", "B"].map { boolCell(r["open_\($0)_sil"]) }
            let closed = openCells.allSatisfy { c in if case .some(.some(false)) = c { return true }; return false }
            var solved = true
            for b in ["A", "B"] {
                switch boolCell(r["reliable_\(b)_sil"]) {
                case .none: break                                   // 没有这一列：不检查
                case .some(let v): solved = solved && (v == true)    // 空格子 bool(None) = False
                }
            }
            var rel = cg != nil && bg != nil && bg! <= lineBeta && closed && solved
            let pairPresent = cg != nil && bg != nil
            // 新版 CSV 保存了未舍入数值算出的诊断，旧版从两叶列重算
            var qbg = bg, qcg = cg
            if r["beta_ab_gap_deg"] != nil { qbg = num(r, "beta_ab_gap_deg") }
            if r["c_R_ab_gap"] != nil { qcg = num(r, "c_R_ab_gap") }
            if let v = r["ab_reliable"] {
                // 角差临界处不能让原值列的六位有效数字舍入推翻已保存的判定
                rel = pairPresent && ["true", "1"].contains(v.trimmingCharacters(in: .whitespaces).lowercased())
                    && qcg != nil && qbg != nil && qbg! <= lineBeta && closed && solved
            }
            out[round2(s0)] = MergeRunStation(cA: ca, cB: cb, bA: ba, bB: bb, openA: r["open_A_sil"] == "True", openB: r["open_B_sil"] == "True",
                                              betaABGapDeg: qbg, cRABGap: qcg, abReliable: rel)
        }
        return out
    }

    /// 两次（或多次）扫描合并，与 merge_tabletop.py 同一规则。pe0、uiuc 为 nil 时不比较参照。
    public static func merge(_ csvs: [SectionsCSV], RMM: Double?, pe0: ReferenceTable?, uiuc: ReferenceTable?) -> MergedSections {
        let runs = csvs.map(readRun)
        let stations = Set(runs.flatMap { $0.keys }).sorted()
        var rows = [MergedStation]()
        for s in stations {
            var cs = [Double](), bs = [Double]()
            for run in runs {
                guard let v = run[s] else { continue }
                for (c, b, op) in [(v.cA, v.bA, v.openA), (v.cB, v.bB, v.openB)] {
                    if let c, let b, !op { cs.append(c); bs.append(b) }
                }
            }
            let q = runs.compactMap { $0[s] }
            let bgs = q.compactMap { $0.betaABGapDeg }, cgs = q.compactMap { $0.cRABGap }
            var st = MergedStation(rR: s, cR: nil, betaDeg: nil, nValues: cs.count,
                                   cRRange: cs.count > 1 ? cs.max()! - cs.min()! : nil, betaRangeDeg: bs.count > 1 ? bs.max()! - bs.min()! : nil,
                                   betaABGapDeg: bgs.max(), cRABGap: cgs.max(),
                                   abReliable: q.count == runs.count && q.allSatisfy { $0.abReliable }, abGapSource: "max_across_runs")
            // apply_primary(rows, "silhouette")：两项都有值才写主结果
            let cm = cs.isEmpty ? nil : NP.median(cs), bm = bs.isEmpty ? nil : NP.median(bs)
            if let cm, let bm { st.cR = cm; st.betaDeg = bm }
            rows.append(st)
        }
        var m = MergedSections(stations: rows, nRuns: csvs.count, RMM: RMM, sources: csvs.compactMap { $0.source })
        compare(&m, pe0: pe0, uiuc: uiuc)
        return m
    }

    /// 只有一次扫描时的同一种表：主结果取 sections.csv 的 c_R、beta_deg（两叶中外包区域闭合的平均），两叶差取这一次的。
    public static func single(_ csv: SectionsCSV, RMM: Double?, pe0: ReferenceTable?, uiuc: ReferenceTable?) -> MergedSections {
        let run = readRun(csv)
        var rows = [MergedStation]()
        for r in csv.rows {
            guard let s0 = num(r, "r_R") else { continue }
            let s = round2(s0)
            guard let v = run[s] else { continue }
            var cs = [Double](), bs = [Double]()
            for (c, b, op) in [(v.cA, v.bA, v.openA), (v.cB, v.bB, v.openB)] { if let c, let b, !op { cs.append(c); bs.append(b) } }
            var st = MergedStation(rR: s, cR: num(r, "c_R"), betaDeg: num(r, "beta_deg"), nValues: cs.count,
                                   cRRange: cs.count > 1 ? cs.max()! - cs.min()! : nil, betaRangeDeg: bs.count > 1 ? bs.max()! - bs.min()! : nil,
                                   betaABGapDeg: v.betaABGapDeg, cRABGap: v.cRABGap, abReliable: v.abReliable, abGapSource: "blade_pair")
            if st.cR == nil || st.betaDeg == nil { st.cR = nil; st.betaDeg = nil }
            rows.append(st)
        }
        var m = MergedSections(stations: rows.sorted { $0.rR < $1.rR }, nRuns: 1, RMM: RMM, sources: csv.source.map { [$0] } ?? [])
        compare(&m, pe0: pe0, uiuc: uiuc)
        return m
    }

    /// report.build_compare 里与参照比较、可信站计数的部分。
    static func compare(_ m: inout MergedSections, pe0: ReferenceTable?, uiuc: ReferenceTable?) {
        func inBand(_ x: Double) -> Bool { ReconReport.band.0 - 1e-9 <= x && x <= ReconReport.band.1 + 1e-9 }
        for i in m.stations.indices {
            let s = m.stations[i].rR
            if let u = uiuc {
                let c = u.interp(1, s), b = u.interp(2, s)
                m.stations[i].cRUIUC = c; m.stations[i].betaUIUC = b
                if let c, c != 0, let x = m.stations[i].cR { m.stations[i].relerrUIUC = (x - c) / c }
                if let b, let x = m.stations[i].betaDeg { m.stations[i].diffUIUC = x - b }
            }
            if let p = pe0 {
                let c = p.interp(1, s), b = p.interp(2, s)
                m.stations[i].cRPE0 = c; m.stations[i].betaPE0 = b
                if let c, c != 0, let x = m.stations[i].cR { m.stations[i].relerrPE0 = (x - c) / c }
                if let b, let x = m.stations[i].betaDeg { m.stations[i].diffPE0 = x - b }
            }
        }
        func vs(_ st: [MergedStation], _ rel: (MergedStation) -> Double?, _ dif: (MergedStation) -> Double?) -> MergedVs {
            let ce = st.filter { inBand($0.rR) }.compactMap(rel).map(abs), be = st.filter { inBand($0.rR) }.compactMap(dif).map(abs)
            var v = MergedVs()
            v.nStations = ce.count
            v.cRMedianAbsRelErr = ce.isEmpty ? nil : NP.median(ce)
            v.cRMaxAbsRelErr = ce.max()
            v.betaMedianAbsDiffDeg = be.isEmpty ? nil : NP.median(be)
            v.betaMaxAbsDiffDeg = be.max()
            return v
        }
        m.vsUIUC = vs(m.stations, { $0.relerrUIUC }, { $0.diffUIUC })
        m.vsPE0 = vs(m.stations, { $0.relerrPE0 }, { $0.diffPE0 })
        let trusted = m.stations.filter { $0.abReliable }
        m.vsUIUCReliable = vs(trusted, { $0.relerrUIUC }, { $0.diffUIUC })
        m.vsPE0Reliable = vs(trusted, { $0.relerrPE0 }, { $0.diffPE0 })
        let band = m.stations.filter { inBand($0.rR) }
        m.nBand = band.count
        m.nReliableBand = band.filter { $0.abReliable }.count
        m.unreliableBand = band.filter { !$0.abReliable }.map { $0.rR }
    }
}
