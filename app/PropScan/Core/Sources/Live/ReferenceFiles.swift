import Foundation

// 参照表的查找与读入（2026-09-25，第二阶段第三批 D）。
// 对应 pipeline/propscan/refs.py 的 guess_reference_files、load_pe0（经 g18lib.parse_pe0 与 pe0_rows_rR）、load_uiuc，
// 与 reconstruct_tabletop.guess_diameter_in。实时建模在 App 里没有 Python，按同样的规则在 Swift 里找文件、读表。
// 与 Python 的一处不同：型号里的乘号 "×"（meta.json 的写法，例如 "APC 11×5"）也当作 "x"。Python 的 guess_reference_files
// 只认 x，所以流水线在这种型号上要显式给 --ref-uiuc；guess_diameter_in 本来就认 ×。

public enum ReferenceFiles {
    /// g18lib.SUFFIX_TO_UIUC
    public static let suffixToUIUC: [String: String] = ["": "apcsp", "E": "apce", "SF": "apcsf", "C": "apccf"]

    /// reconstruct_tabletop.guess_diameter_in：型号里第一个 "数字 x" 的数字（英寸）。
    public static func guessDiameterIn(_ model: String) -> Double? {
        guard let re = try? NSRegularExpression(pattern: "(\\d+(?:\\.\\d+)?)\\s*[xX×]") else { return nil }
        let ns = model as NSString
        guard let m = re.firstMatch(in: model, range: NSRange(location: 0, length: ns.length)) else { return nil }
        return Double(ns.substring(with: m.range(at: 1)))
    }

    /// refs.guess_reference_files：'APC 10x7E' → 10x7E-PERF.PE0 与 apce_10x7_geom.txt（在 volume-*/data/ 下）。找不到的给 nil。
    public static func guess(model: String, pe0Root: URL?, uiucRoot: URL?) -> (pe0: URL?, uiuc: URL?) {
        var s = model.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "×", with: "x")
        if let r = s.range(of: "^apc\\s*", options: [.regularExpression, .caseInsensitive]) { s.removeSubrange(r) }
        guard let re = try? NSRegularExpression(pattern: "^([0-9.]+)\\s*x\\s*([0-9.]+)\\s*([A-Za-z\\-]*)") else { return (nil, nil) }
        let ns = s as NSString
        guard let m = re.firstMatch(in: s, range: NSRange(location: 0, length: ns.length)) else { return (nil, nil) }
        let d = ns.substring(with: m.range(at: 1)), p = ns.substring(with: m.range(at: 2))
        var suf = ns.substring(with: m.range(at: 3)).uppercased()
        if suf == "SPORT" || suf == "SP" { suf = "" }
        let fm = FileManager.default
        var pe0: URL? = nil
        if let root = pe0Root {
            for cand in ["\(d)x\(p)\(suf)-PERF.PE0", "\(d.replacingOccurrences(of: ".", with: ""))x\(p.replacingOccurrences(of: ".", with: ""))\(suf)-PERF.PE0"] {
                let u = root.appendingPathComponent(cand)
                if fm.fileExists(atPath: u.path) { pe0 = u; break }
            }
        }
        var uiuc: URL? = nil
        if let root = uiucRoot, let prefix = suffixToUIUC[suf] {
            let stem = "\(prefix)_\(d.replacingOccurrences(of: ".", with: ""))x\(p.replacingOccurrences(of: ".", with: ""))_geom.txt"
            let vols = ((try? fm.contentsOfDirectory(atPath: root.path)) ?? []).filter { $0.hasPrefix("volume-") }.sorted()
            // sorted(glob("volume-*/data/<stem>"))[0]：按完整路径排序，取第一个
            for v in vols {
                let u = root.appendingPathComponent(v).appendingPathComponent("data").appendingPathComponent(stem)
                if fm.fileExists(atPath: u.path) { uiuc = u; break }
            }
        }
        return (pe0, uiuc)
    }

    /// refs.load_uiuc
    public static func loadUIUC(_ url: URL) -> ReferenceTable? {
        guard let d = try? Data(contentsOf: url) else { return nil }
        let text = String(decoding: d, as: UTF8.self)
        let t = ReferenceTable.uiuc(text: text, name: "uiuc")
        return t.rows.isEmpty ? nil : t
    }

    static let pe0Cols = ["station_in", "chord_in", "pitch_quoted", "pitch_lete", "pitch_prather", "sweep",
                          "rake", "thickness_ratio", "twist_deg", "max_thick", "cross_section", "zhigh", "cgy", "cgz"]

    /// refs.load_pe0：g18lib.parse_pe0 的表格部分与 pe0_rows_rR（r/R 以最末站位归一化）。读不出表时 nil。
    public static func loadPE0(_ url: URL) -> ReferenceTable? {
        guard let d = try? Data(contentsOf: url) else { return nil }
        let table = pe0Table(text: String(decoding: d, as: UTF8.self))
        guard !table.isEmpty, let R = table.compactMap({ $0["station_in"] }).max(), R > 0 else { return nil }
        let rows = table.compactMap { t -> (Double, Double, Double)? in
            guard let st = t["station_in"], let ch = t["chord_in"], let tw = t["twist_deg"] else { return nil }
            return (st / R, ch / R, tw)
        }
        return ReferenceTable(name: "pe0", rows: rows)
    }

    /// PE0 整支几何，给叶素动量计算用（2026-10-11）。对应 notes/workflow_lab/2026-09-21_bemt/run_apc.py 的 blade_from_pe0：
    /// 表按 STATION 排序，R = 最末站位（英寸），r/R、c/R 都除以它；桨毂半径比 = 文件尾 HUBRAD ÷ R（没有时 0），叶片数取 BLADES（没有时 2）。
    public struct PE0Blade {
        public var r_R: [Double]
        public var c_R: [Double]
        public var beta_deg: [Double]
        public var R_in: Double
        public var hub_r_R: Double
        public var blades: Int
        public var R_m: Double { R_in * 0.0254 }
    }

    public static func loadPE0Blade(_ url: URL) -> PE0Blade? {
        guard let d = try? Data(contentsOf: url) else { return nil }
        let text = String(decoding: d, as: UTF8.self)
        let table = pe0Table(text: text).filter { $0["station_in"] != nil && $0["chord_in"] != nil && $0["twist_deg"] != nil }
            .sorted { $0["station_in"]! < $1["station_in"]! }
        guard let R = table.last?["station_in"], R > 0 else { return nil }
        // g18lib.parse_pe0：全文逐行找 HUBRAD:、BLADES:（第二个字段）
        var hubrad: Double? = nil, blades: Int? = nil
        for ln in text.split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }) {
            let s = ln.trimmingCharacters(in: .whitespaces)
            let f = s.split(whereSeparator: { $0 == " " || $0 == "\t" })
            if s.hasPrefix("HUBRAD:"), f.count > 1 { hubrad = Double(f[1]) }
            else if s.hasPrefix("BLADES:"), f.count > 1, let v = Double(f[1]) { blades = Int(v) }
        }
        return PE0Blade(r_R: table.map { $0["station_in"]! / R }, c_R: table.map { $0["chord_in"]! / R },
                        beta_deg: table.map { $0["twist_deg"]! }, R_in: R, hub_r_R: (hubrad ?? 0) / R,
                        blades: (blades ?? 0) > 0 ? blades! : 2)
    }

    /// g18lib.parse_pe0 的表格部分：每行按表头的列名给出数值。
    /// 2026-10-11 修正：APC 的 PE0 文件是 CRLF 换行，Swift 把 "\r\n" 当成一个字符，原来按 == "\n" || == "\r" 切行切不开，
    /// 整个文件成了一行、读不出表，实时建模的 compare.json 因此一直没有 PE0 列。改按 isNewline 切行（与 Python 的 splitlines 相同）。
    static func pe0Table(text: String) -> [[String: Double]] {
        var table = [[String: Double]]()
        var inTable = false
        var ncol = 13
        var cols = pe0Cols
        for ln in text.split(omittingEmptySubsequences: false, whereSeparator: { $0.isNewline }) {
            let s = ln.trimmingCharacters(in: .whitespaces)
            if s.hasPrefix("STATION") && s.contains("CHORD") {
                inTable = true
                let hdr = s.split(whereSeparator: { $0 == " " || $0 == "\t" }).map(String.init)
                let hasRake = s.contains("RAKE")
                let extraPitchReal = hdr.last == "PITCH" && hdr.count == 14 && !hasRake
                ncol = (hasRake || extraPitchReal) ? 14 : 13
                cols = pe0Cols
                if !hasRake { cols = cols.filter { $0 != "rake" } }
                if extraPitchReal { cols.append("pitch_real") }
                continue
            }
            if inTable {
                if s.hasPrefix("RADIUS:") { break }
                let f = s.split(whereSeparator: { $0 == " " || $0 == "\t" })
                if f.count == ncol {
                    let vals = f.compactMap { Double($0) }
                    if vals.count != ncol { continue }
                    var row = [String: Double]()
                    for (c, v) in zip(cols, vals) { row[c] = v }
                    table.append(row)
                }
            }
        }
        return table
    }
}
