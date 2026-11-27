import Foundation
import simd

// 正反面合并与三维对齐的命令行核对（2026-10-11，三维预览用）。
// 读两处结果文件夹（重建器的 final/ 或 strict/：sections.csv、compare.json、sections_3d.json），
//   1. 按 SectionMerge.merge（merge_tabletop.py 的 Swift 版）合并，逐站与汇总写成 JSON，供 check_merge.py 与 Python 版逐站比较；
//   2. 按 FaceAlign 四种假设对齐，写出配准前后的残差、修正量与变换；
//   3. 核对 sections_3d.json 的端点算出的弦长、桨叶角与同一文件夹 sections.csv 的六位有效数字是否一致。
// 用法：run_merge_align_check.sh <正面结果文件夹> <反面结果文件夹> --out <json>

@main
struct MergeAlignCheck {
    static func main() throws {
        var args = Array(CommandLine.arguments.dropFirst())
        var outPath: String? = nil
        if let i = args.firstIndex(of: "--out"), i + 1 < args.count { outPath = args[i + 1]; args.removeSubrange(i...(i + 1)) }
        guard args.count >= 2 else { print("用法：MergeAlignCheck <正面结果文件夹> <反面结果文件夹> [--out json]"); exit(2) }
        let dirs = args.prefix(2).map { URL(fileURLWithPath: $0) }
        var result = [String: Any]()
        // ---- 1. 合并
        let csvs = dirs.compactMap { SectionsCSV.load($0.appendingPathComponent("sections.csv")) }
        guard csvs.count == 2 else { print("读不到 sections.csv"); exit(2) }
        let meta0 = (try? JSONSerialization.jsonObject(with: Data(contentsOf: dirs[0].appendingPathComponent("compare.json")))) as? [String: Any]
        let m0 = meta0?["meta"] as? [String: Any] ?? [:]
        let pe0 = (m0["ref_pe0"] as? String).flatMap { ReferenceFiles.loadPE0(URL(fileURLWithPath: $0)) }
        let uiuc = (m0["ref_uiuc"] as? String).flatMap { ReferenceFiles.loadUIUC(URL(fileURLWithPath: $0)) }
        let R = (m0["R_mm"] as? NSNumber)?.doubleValue
        let mg = SectionMerge.merge(csvs, RMM: R, pe0: pe0, uiuc: uiuc)
        func j(_ x: Double?) -> Any { x.map { $0 as Any } ?? NSNull() }
        result["merge_stations"] = mg.stations.map { s -> [String: Any] in
            var d = [String: Any]()
            d["r_R"] = s.rR; d["c_R"] = j(s.cR); d["beta_deg"] = j(s.betaDeg); d["n_values"] = s.nValues
            d["c_R_range"] = j(s.cRRange); d["beta_range_deg"] = j(s.betaRangeDeg)
            d["beta_ab_gap_deg"] = j(s.betaABGapDeg); d["c_R_ab_gap"] = j(s.cRABGap); d["ab_reliable"] = s.abReliable
            d["c_R_relerr_uiuc"] = j(s.relerrUIUC); d["beta_diff_uiuc"] = j(s.diffUIUC)
            d["c_R_relerr_pe0"] = j(s.relerrPE0); d["beta_diff_pe0"] = j(s.diffPE0)
            return d
        }
        func vs(_ v: MergedVs) -> [String: Any] {
            ["n_stations": v.nStations, "cR_median_abs_relerr": j(v.cRMedianAbsRelErr), "cR_max_abs_relerr": j(v.cRMaxAbsRelErr),
             "beta_median_abs_diff_deg": j(v.betaMedianAbsDiffDeg), "beta_max_abs_diff_deg": j(v.betaMaxAbsDiffDeg)]
        }
        result["merge_summary"] = ["vs_uiuc": vs(mg.vsUIUC), "vs_pe0": vs(mg.vsPE0), "vs_uiuc_reliable": vs(mg.vsUIUCReliable),
                                   "vs_pe0_reliable": vs(mg.vsPE0Reliable), "n_reliable_stations": mg.nReliableBand, "n_stations": mg.nBand,
                                   "unreliable_r_R": mg.unreliableBand]
        print(String(format: "合并：%d 站；r/R 0.35–0.85 对 UIUC c/R 中位 %.4f%%、β %.4f°；对 PE0 %.4f%%、%.4f°；可信 %d/%d",
                     mg.stations.count, 100 * (mg.vsUIUC.cRMedianAbsRelErr ?? .nan), mg.vsUIUC.betaMedianAbsDiffDeg ?? .nan,
                     100 * (mg.vsPE0.cRMedianAbsRelErr ?? .nan), mg.vsPE0.betaMedianAbsDiffDeg ?? .nan, mg.nReliableBand, mg.nBand))
        // ---- 2. 对齐
        let s3 = dirs.map { Sections3D.load($0.appendingPathComponent(Sections3DFile.fileName)) }
        if let f = s3[0], let b = s3[1] {
            let (best, all) = FaceAlign.solve(front: f, back: b)
            func rj(_ T: Rigid3) -> [Double] {
                [T.R[0, 0], T.R[1, 0], T.R[2, 0], T.t.x, T.R[0, 1], T.R[1, 1], T.R[2, 1], T.t.y, T.R[0, 2], T.R[1, 2], T.R[2, 2], T.t.z]
            }
            result["align"] = all.map { r -> [String: Any] in
                var d = [String: Any]()
                d["hypothesis"] = r.hypothesis.rawValue
                d["n_pairs"] = r.nPairs
                d["n_inliers"] = r.nInliers
                d["rms_before_mm"] = r.rmsBeforeMM
                d["median_before_mm"] = r.medianBeforeMM
                d["rms_after_mm"] = r.rmsAfterMM
                d["median_after_mm"] = r.medianAfterMM
                d["correction_deg"] = r.correctionDeg
                d["correction_shift_mm"] = r.correctionShiftMM
                d["blade_map"] = r.bladeMap
                d["geometric_rows"] = rj(r.geometric)
                d["refined_rows"] = rj(r.refined)
                return d
            }
            result["align_best"] = best.hypothesis.rawValue
            for r in all {
                print(String(format: "对齐 %@：点对 %d（留 %d）；配准前 中位 %.3f / 均方根 %.3f mm；配准后 中位 %.3f / 均方根 %.3f mm；修正 %.3f°、%.3f mm",
                             r.hypothesis.rawValue, r.nPairs, r.nInliers, r.medianBeforeMM, r.rmsBeforeMM, r.medianAfterMM, r.rmsAfterMM,
                             r.correctionDeg, r.correctionShiftMM))
            }
            print("采用：\(best.hypothesis.rawValue)")
            // Horn 自检：已知变换下的点应原样还原
            let Rt = simd_double3x3(simd_quatd(angle: 0.3, axis: simd_normalize(SIMD3(0.2, -0.5, 1.0))))
            let tt = SIMD3(3.0, -2.0, 7.5)
            var src = [SIMD3<Double>]()
            for i in 0..<20 {
                let a = Double(i % 5) * 13.1
                let b = Double(i / 5) * -7.3 + 2.0
                let c = Double((i * i) % 7) * 4.4
                src.append(SIMD3(a, b, c))
            }
            let H = FaceAlign.horn(src.map { (Rt * $0 + tt, $0) })
            let err = src.map { simd_distance(H.apply($0), Rt * $0 + tt) }.max() ?? .nan
            print(String(format: "Horn 自检：已知变换还原的最大误差 %.2e mm", err))
            result["horn_selftest_max_err_mm"] = err
        } else {
            print("至少一处没有 sections_3d.json，跳过对齐")
        }
        // ---- 3. sections_3d.json 对 sections.csv
        var checks = [[String: Any]]()
        for (k, d) in dirs.enumerated() {
            guard let s = s3[k] else { continue }
            let csv = csvs[k]
            var n = 0, nSame = 0
            var maxC = 0.0, maxB = 0.0
            for e in s.ends {
                guard let row = csv.rows.first(where: { Double($0["r_R"] ?? "").map { abs($0 - e.r_R) < 1e-9 } ?? false }),
                      let cs = row["c_R_\(e.blade)_sil"], let bs = row["beta_deg_\(e.blade)_sil"], let c = Double(cs), let b = Double(bs),
                      let ce = e.c_R else { continue }
                n += 1
                if ReconReport.pyG6(ce) == cs && ReconReport.pyG6(e.beta_deg) == bs { nSame += 1 }
                maxC = max(maxC, abs(ce - c)); maxB = max(maxB, abs(e.beta_deg - b))
            }
            print(String(format: "%@：端点算出的弦长、桨叶角与 sections.csv 六位有效数字相同 %d/%d，最大差 c/R %.2e、β %.2e°", d.path, nSame, n, maxC, maxB))
            checks.append(["dir": d.path, "n": n, "n_same_6g": nSame, "max_abs_dcR": maxC, "max_abs_dbeta_deg": maxB])
        }
        result["s3d_vs_csv"] = checks
        if let o = outPath {
            let safe = IncrementalReconstructor.jsonSafe(result)
            let d = try JSONSerialization.data(withJSONObject: safe, options: [.prettyPrinted, .sortedKeys])
            try d.write(to: URL(fileURLWithPath: o))
        }
    }
}
