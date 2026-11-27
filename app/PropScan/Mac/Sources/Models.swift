import Foundation
import PropScanCore

/// 会话列表里的一行。
struct SessionInfo: Identifiable, Hashable {
    let dir: URL
    let meta: SessionMeta
    let frameCount: Int
    let hasResult: Bool
    let modified: Date

    var id: String { dir.path }
    var name: String { dir.lastPathComponent }
    var outDir: URL { dir.appendingPathComponent("out") }
    var compareJSON: URL { outDir.appendingPathComponent("compare.json") }
    /// 列表与标题用：有型号显示型号，否则显示文件夹名。
    var title: String { meta.prop_model.isEmpty ? name : meta.prop_model }
    var routeText: String { meta.route.isEmpty ? "?" : meta.route }

    static func == (a: SessionInfo, b: SessionInfo) -> Bool { a.id == b.id }
    func hash(into h: inout Hasher) { h.combine(id) }
}

// MARK: - 流水线输出 compare.json

struct CompareStation: Decodable, Identifiable {
    var r_R: Double
    var c_R_recon: Double?
    var beta_recon: Double?
    var c_R_A: Double?
    var c_R_B: Double?
    var beta_A: Double?
    var beta_B: Double?
    var c_R_pe0: Double?
    var beta_pe0: Double?
    var c_R_relerr_pe0: Double?
    var beta_diff_pe0: Double?
    var c_R_uiuc: Double?
    var beta_uiuc: Double?
    var c_R_relerr_uiuc: Double?
    var beta_diff_uiuc: Double?
    // 2026-09-21 起：主结果的来源与两种方法各自的值（旧 compare.json 没有这些键）
    var source: String?
    var c_R_depth: Double?
    var beta_depth: Double?
    var c_R_sil: Double?
    var beta_sil: Double?
    var id: Double { r_R }
}

struct CompareVs: Decodable {
    var n_stations: Int?
    var cR_median_abs_relerr: Double?
    var cR_max_abs_relerr: Double?
    var beta_median_abs_diff_deg: Double?
    var beta_max_abs_diff_deg: Double?
    var pass_cR: Bool?
    var pass_beta: Bool?
}

struct PairDiff: Decodable {
    var cR_median_abs_relerr: Double?
    var beta_median_abs_diff_deg: Double?
}

struct CompareSummary: Decodable {
    var band: [Double]?
    var line_cR_median_abs_relerr: Double?
    var line_beta_median_abs_diff_deg: Double?
    var vs_pe0: CompareVs?
    var vs_uiuc: CompareVs?
    var pe0_vs_uiuc: PairDiff?
    var blade_A_vs_B: PairDiff?
    var methods: [String: CompareMethod]?
    var silhouette_vs_depth: PairDiff?
}

/// 某一种方法（depth / silhouette / projection）与两份参照的比较。
struct CompareMethod: Decodable {
    var vs_pe0: CompareVs?
    var vs_uiuc: CompareVs?
}

struct CompareMeta: Decodable {
    var session_id: String?
    var prop_model: String?
    var route: String?
    var device: String?
    var n_frames: Int?
    var n_frames_with_pose: Int?
    var n_frames_fused: Int?
    var R_mm: Double?
    var diameter_in: Double?
    var voxel_mm: Double?
    var trunc_mm: Double?
    var icp_rounds: Int?
    var ref_pe0: String?
    var ref_uiuc: String?
    var elapsed_sec: Double?
    var pipeline_version: String?
    var primary: String?
    var surface_prep: String?
}

struct CompareResult: Decodable {
    var stations: [CompareStation]
    var summary: CompareSummary
    var meta: CompareMeta?
}

/// 一个会话的结果包：compare.json + 两张 PNG 的路径。
struct ResultBundle {
    let session: SessionInfo
    let compare: CompareResult
    let cRPlot: URL
    let betaPlot: URL

    static func load(_ s: SessionInfo) -> ResultBundle? {
        guard let data = try? Data(contentsOf: s.compareJSON),
              let cmp = try? JSONDecoder().decode(CompareResult.self, from: data) else { return nil }
        return ResultBundle(session: s, compare: cmp,
                            cRPlot: s.outDir.appendingPathComponent("cR_vs_rR.png"),
                            betaPlot: s.outDir.appendingPathComponent("beta_vs_rR.png"))
    }
}

enum Fmt {
    static func pct(_ v: Double?) -> String { v.map { String(format: "%.2f%%", $0 * 100) } ?? "—" }
    static func deg(_ v: Double?) -> String { v.map { String(format: "%.2f°", $0) } ?? "—" }
    static func num(_ v: Double?, _ digits: Int = 4) -> String { v.map { String(format: "%.\(digits)f", $0) } ?? "—" }
    static func pass(_ v: Bool?) -> String { v == nil ? "—" : (v! ? "通过" : "未通过") }
}
