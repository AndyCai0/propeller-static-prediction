// 叶素动量 Swift 版（Core/Sources/Perf/BEMT.swift）的一致性检验：命令行程序，读 bemt_check.py 写的工况，算完写回 JSON。
// 运行：app/PropScan/Core/Tests/run_bemt_check.sh（编译本文件与 BEMT.swift、ReferenceFiles.swift 等，再由 bemt_check.py 比较）
// 输入 {"cases": [{"name", "geometry": {r_R, c_R, beta_deg, R, B, hub_r_R} 或 "pe0_file": 路径, "rpms", "polar", "options"}]}
//   polar、options 的键与 bemt_v2.Polar2、Options 的字段名相同（asdict 原样写出）。
//   给 pe0_file 时几何由 Swift 的 ReferenceFiles.loadPE0Blade 读，读出的几何也写回去，供 Python 与 blade_from_pe0 比较。
// 输出 {"cases": [{"name", "geometry", "results": [{rpm, CT, CQ, CP, T, Q, stalled_fraction, n_converged, phi, converged}]}]}
import Foundation

// ReferenceFiles.swift 用到 Recon/ReconReport.swift 里的 ReferenceTable；那个文件还依赖重解的其它类型，
// 这里只编 ReferenceFiles，用一个同名的最小替身（本程序不调用 loadPE0、loadUIUC）。
public struct ReferenceTable {
    public var name: String
    public var rows: [(Double, Double, Double)]
    public init(name: String, rows: [(Double, Double, Double)]) { self.name = name; self.rows = rows }
    public static func uiuc(text: String, name: String = "uiuc") -> ReferenceTable { ReferenceTable(name: name, rows: []) }
}

struct CaseIn: Decodable {
    var name: String
    var geometry: BEMT.Geometry?
    var pe0_file: String?
    var rpms: [Double]
    var polar: BEMT.Polar
    var options: BEMT.Options
}

struct CasesIn: Decodable { var cases: [CaseIn] }

@main
struct BEMTCheck {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 3 else {
            FileHandle.standardError.write(Data("用法：bemt_check <工况.json> <输出.json>\n".utf8))
            exit(2)
        }
        let cin = try JSONDecoder().decode(CasesIn.self, from: Data(contentsOf: URL(fileURLWithPath: args[1])))
        var out = [[String: Any]]()
        let t0 = Date()
        var nSolve = 0
        for c in cin.cases {
            var g: BEMT.Geometry
            if let gg = c.geometry {
                g = gg
            } else if let f = c.pe0_file, let b = ReferenceFiles.loadPE0Blade(URL(fileURLWithPath: f)) {
                g = BEMT.Geometry(r_R: b.r_R, c_R: b.c_R, beta_deg: b.beta_deg, R: b.R_m, B: Double(b.blades), hub_r_R: b.hub_r_R)
            } else {
                FileHandle.standardError.write(Data("工况 \(c.name)：没有几何或 PE0 读不出\n".utf8))
                exit(1)
            }
            var rs = [[String: Any]]()
            for rpm in c.rpms {
                let r = BEMT.solve(g, rpm: rpm, polar: c.polar, options: c.options)
                nSolve += 1
                rs.append(["rpm": r.rpm, "CT": r.CT, "CQ": r.CQ, "CP": r.CP, "T": r.thrustN, "Q": r.torqueNm,
                           "stalled_fraction": r.stalledFraction, "n_converged": r.nConverged,
                           "phi": r.stations.map { $0.phi }, "converged": r.stations.map { $0.converged }])
            }
            out.append(["name": c.name, "results": rs,
                        "geometry": ["r_R": g.r_R, "c_R": g.c_R, "beta_deg": g.beta_deg, "R": g.R, "B": g.B, "hub_r_R": g.hub_r_R]])
        }
        let dt = Date().timeIntervalSince(t0)
        let data = try JSONSerialization.data(withJSONObject: ["cases": out, "seconds": dt, "n_solve": nSolve], options: [.sortedKeys])
        try data.write(to: URL(fileURLWithPath: args[2]))
        print(String(format: "Swift：%d 个工况、%d 次求解，用时 %.3f s", cin.cases.count, nSolve, dt))
    }
}
