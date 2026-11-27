import Foundation
import PropScanCore

/// 一个会话的截面结果在哪里、合并结果怎么取（2026-10-11 加，三维预览与别的功能共用）。
///
/// 截面结果来自 Swift 重建器（实时建模）写的 final/ 或 strict/（sections.csv、compare.json，2026-10-11 起另有 sections_3d.json）。找的顺序：
///   1. 会话文件夹 live_recon/strict/、live_recon/final/（采集时边收边算写的）；
///   2. 补算文件夹 <recon3DRoot>/<会话文件夹名>/strict/、final/（旧会话没有 sections_3d.json，用“补算三维点”或命令行回放重算，
///      结果不写回会话文件夹，见 Backfill3D.swift）。
/// 有 sections_3d.json 的文件夹优先（三维的点与截面表必须出自同一次计算）；同一处 strict 优先于 final。都没有三维点时退回会话自己的截面表，
/// 这时只能显示截面表，画不出量到的点。
enum SessionSections {
    static let recon3DKey = "ps.recon3DDir"

    /// 补算结果的根文件夹：环境变量 PROPSCAN_RECON3D_DIR > 设置 > 默认 ~/Documents/PropScan/recon3d
    static var recon3DRoot: URL {
        if let e = ProcessInfo.processInfo.environment["PROPSCAN_RECON3D_DIR"], !e.isEmpty { return URL(fileURLWithPath: e) }
        if let s = UserDefaults.standard.string(forKey: recon3DKey), !s.isEmpty { return URL(fileURLWithPath: s) }
        return URL(fileURLWithPath: NSString(string: "~/Documents/PropScan/recon3d").expandingTildeInPath)
    }

    static func backfillDir(_ s: SessionInfo) -> URL { recon3DRoot.appendingPathComponent(s.name, isDirectory: true) }

    /// 一处结果文件夹（里面有 sections.csv，可能有 sections_3d.json 与 compare.json）。
    struct Located {
        let dir: URL
        let isBackfill: Bool
        let isStrict: Bool
        var csvURL: URL { dir.appendingPathComponent("sections.csv") }
        var s3dURL: URL { dir.appendingPathComponent(Sections3DFile.fileName) }
        var compareURL: URL { dir.appendingPathComponent("compare.json") }
        var has3D: Bool { FileManager.default.fileExists(atPath: s3dURL.path) }
        var text: String {
            (isBackfill ? "补算结果 " : "实时建模结果 ") + (isStrict ? "strict/" : "final/") + "（\(dir.path)）"
        }
    }

    static func candidates(_ s: SessionInfo) -> [Located] {
        let fm = FileManager.default
        var out = [Located]()
        for (root, bf) in [(s.dir.appendingPathComponent("live_recon"), false), (backfillDir(s), true)] {
            for (sub, strict) in [("strict", true), ("final", false)] {
                let d = root.appendingPathComponent(sub, isDirectory: true)
                if fm.fileExists(atPath: d.appendingPathComponent("sections.csv").path) { out.append(Located(dir: d, isBackfill: bf, isStrict: strict)) }
            }
        }
        return out
    }

    /// 这个会话用哪一处结果：有三维点的优先，其次按上面的顺序。
    static func locate(_ s: SessionInfo) -> Located? {
        let c = candidates(s)
        return c.first { $0.has3D } ?? c.first
    }

    static func hasSections(_ s: SessionInfo) -> Bool { locate(s) != nil }

    /// compare.json 里的参照文件与半径（Swift 重建器写的 meta）。
    struct RunMeta {
        var RMM: Double?
        var refPE0: String?
        var refUIUC: String?
        var propModel: String?
    }

    static func runMeta(_ l: Located) -> RunMeta {
        guard let d = try? Data(contentsOf: l.compareURL), let j = try? JSONSerialization.jsonObject(with: d) as? [String: Any],
              let m = j["meta"] as? [String: Any] else { return RunMeta() }
        return RunMeta(RMM: (m["R_mm"] as? NSNumber)?.doubleValue, refPE0: m["ref_pe0"] as? String, refUIUC: m["ref_uiuc"] as? String,
                       propModel: m["prop_model"] as? String)
    }

    static func references(_ m: RunMeta) -> (pe0: ReferenceTable?, uiuc: ReferenceTable?) {
        (m.refPE0.flatMap { ReferenceFiles.loadPE0(URL(fileURLWithPath: $0)) }, m.refUIUC.flatMap { ReferenceFiles.loadUIUC(URL(fileURLWithPath: $0)) })
    }

    /// 给别的功能用的接口：当前会话的截面表；other 不为 nil 时是两次合并（merge_tabletop.py 的规则）。
    /// 参照（PE0、UIUC）取当前会话 compare.json 里记的文件。读不到 sections.csv 时返回 nil。
    static func mergedSections(primary: SessionInfo, other: SessionInfo? = nil) -> MergedSections? {
        guard let lp = locate(primary), let cp = SectionsCSV.load(lp.csvURL) else { return nil }
        let mp = runMeta(lp)
        let refs = references(mp)
        if let o = other, let lo = locate(o), let co = SectionsCSV.load(lo.csvURL) {
            return SectionMerge.merge([cp, co], RMM: mp.RMM, pe0: refs.pe0, uiuc: refs.uiuc)
        }
        return SectionMerge.single(cp, RMM: mp.RMM, pe0: refs.pe0, uiuc: refs.uiuc)
    }

    /// “另一面”候选：其余有截面结果的会话，型号相同的排前面。
    struct Candidate: Identifiable {
        let session: SessionInfo
        let sameModel: Bool
        var id: String { session.id }
    }

    static func otherFaceCandidates(for s: SessionInfo, in all: [SessionInfo]) -> [Candidate] {
        func norm(_ m: String) -> String {
            m.lowercased().replacingOccurrences(of: "×", with: "x").replacingOccurrences(of: " ", with: "")
        }
        let me = norm(s.meta.prop_model)
        return all.filter { $0.id != s.id && hasSections($0) }
            .map { Candidate(session: $0, sameModel: !me.isEmpty && norm($0.meta.prop_model) == me) }
            .sorted { a, b in a.sameModel != b.sameModel ? a.sameModel : a.session.name < b.session.name }
    }

    /// 这一次是哪一面朝上：meta.json 的备注里写了“反面”就当反面，其余当正面（界面上可以改）。
    static func guessBackFace(_ s: SessionInfo) -> Bool { s.meta.notes.contains("反面") }
}
