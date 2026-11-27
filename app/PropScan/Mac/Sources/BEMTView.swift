import SwiftUI
import PropScanCore

// 结果页的“叶素动量估算”（2026-10-11）：用当前会话的主结果截面（compare.json 的 c_R_recon、beta_recon）
// 按叶素动量方法算静态 CT、CP、推力、功率。计算在 Core 的 BEMT.swift（Python 第二版 bemt_v2.py 的逐项移植，
// 一致性检验 Core/Tests/run_bemt_check.sh）。翼型参数用第二版标定后的全样本参数，开关用第二版全部新项。
// 截面表的取法照 notes/workflow_lab/2026-09-24_bemt_v2/bemt_1004_11x9.py 的“重建原样”：
//   c/R、β 都有值的站位才用；中间缺值由两侧线性插值；积分从 max(最内有值站位, 0.15, 桨毂 + 0.02) 到最外有值站位，
//   最外有值站位以外（通常是 0.95 以外）不计入，也不拿 PE0 补。桨毂半径比、叶片数取 compare.json 里记的 PE0 文件，
//   没有 PE0 时桨毂取 0（不计叶根损失）、叶片数 2。直径取 compare.json 的 R_mm（c/R 用同一个 R 归一化）。
// 有 UIUC 参照（compare.json 的 c_R_uiuc、beta_uiuc）时，用同一套模型算一遍 UIUC 几何并排给出。

/// compare.json 里叶素动量要用的几项。流水线 out/ 与实时建模 live_recon/ 两种 compare.json 都有这些键。
struct BEMTCompareFile: Decodable {
    struct Station: Decodable {
        var r_R: Double
        var c_R_recon: Double?
        var beta_recon: Double?
        var c_R_uiuc: Double?
        var beta_uiuc: Double?
    }
    struct Meta: Decodable {
        var R_mm: Double?
        var diameter_in: Double?
        var ref_pe0: String?
        var ref_uiuc: String?
        var prop_model: String?
    }
    var stations: [Station]
    var meta: Meta?
}

/// 一个会话里可用的截面来源，按优先顺序：流水线 out/、实时建模严格收尾、实时建模最后一次输出。
struct BEMTSource: Hashable, Identifiable {
    let label: String
    let url: URL
    var id: String { url.path }

    static func available(_ s: SessionInfo) -> [BEMTSource] {
        let fm = FileManager.default
        let cands = [BEMTSource(label: "流水线结果（out/compare.json）", url: s.outDir.appendingPathComponent("compare.json")),
                     BEMTSource(label: "实时建模严格收尾（live_recon/strict/）", url: s.dir.appendingPathComponent("live_recon/strict/compare.json")),
                     BEMTSource(label: "实时建模最后一次输出（live_recon/final/）", url: s.dir.appendingPathComponent("live_recon/final/compare.json"))]
        return cands.filter { fm.fileExists(atPath: $0.url.path) }
    }
}

/// 一次计算的全部结果（换来源、转速、叶片数、开关时重算；一次约几毫秒）。
struct BEMTRun {
    var geometry: BEMT.Geometry
    var results: [BEMT.Result]
    var uiucGeometry: BEMT.Geometry?
    var uiucResults: [BEMT.Result]?
    var missing: [Double]            // 没有主结果的站位 r/R
    var pe0Name: String?
    var pe0Blades: Int?
    var lo: Double, hi: Double       // 积分范围 r/R
    var uiucLo: Double?, uiucHi: Double?
}

struct BEMTSection: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo
    @AppStorage("ps.bemtRPMs") private var rpmText = "3000, 4000, 5000, 6000, 7000"
    @State private var sources: [BEMTSource] = []
    @State private var source: BEMTSource?
    @State private var blades = 2
    @State private var bladesFromPE0 = true
    @State private var uiucSameRange = false
    @State private var run: BEMTRun?
    @State private var error: String?
    @State private var detailRPMIndex = 0

    static let polar = BEMT.Polar.calibratedV2Full
    static let options = BEMT.Options.full

    /// 固定说明。数字出自 notes/workflow_lab/2026-09-24_bemt_v2/REPORT.md 结论第 1 条与 §5.3（v2_4p 留出集：
    /// 每支桨内各转速 |相对误差| 平均、再对 76 支桨取中位，CT 6.8%、CQ 7.5%）；CP = 2π·CQ，相对误差与 CQ 相同。
    static let notice = "说明：下表是按叶素动量方法估算的静态推力与功率，不是实测值。"
        + "翼型参数是用 76 支 APC 桨（APC 设计几何与 UIUC 静态实测）标定的，不是这支桨的实测翼型数据。"
        + "在 APC 桨上按桨分组留出检验，每支桨误差的中位约为推力系数 6.8%、扭矩系数 7.5%（功率系数与扭矩系数相同）；其他品牌的桨没有检验过。"
        + "标定用的是 APC 设计几何，用重建几何时误差可能与此不同。"

    var body: some View {
        GroupBox("叶素动量估算（静态，推力与功率）") {
            VStack(alignment: .leading, spacing: 8) {
                Text(Self.notice)
                    .font(.callout)
                    .padding(8)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.yellow.opacity(0.12), in: RoundedRectangle(cornerRadius: 6))
                if sources.isEmpty {
                    Text("这个会话没有截面结果（out/ 与 live_recon/ 下都没有 compare.json），无法估算。").foregroundStyle(.secondary)
                } else {
                    controls
                    if let e = error { Text(e).foregroundStyle(.red) }
                    if let r = run {
                        geometryNotes(r)
                        table(r)
                        Text("模型：叶素动量第二版，标定后全样本参数（CLmax \(Fmt.num(Self.polar.CLmax, 3))、CD0 \(Fmt.num(Self.polar.CD0, 4))、CL0 \(Fmt.num(Self.polar.CL0, 3))、CDmax \(Fmt.num(Self.polar.CDmax, 2))），"
                             + "切向诱导、叶尖与叶根损失、失速后外推、旋转失速延迟、CLmax 随雷诺数变化都计入；空气密度 \(Fmt.num(BEMT.rho, 3)) kg/m³，粘度 1.81e-5 Pa·s。"
                             + "CT = T/(ρn²D⁴)，CP = P/(ρn³D⁵)，与 UIUC 的定义相同。推力 g = 推力 N ÷ 9.80665 × 1000。")
                            .font(.caption).foregroundStyle(.secondary)
                            .frame(maxWidth: .infinity, alignment: .leading)
                        stationDetail(r)
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .onAppear { reloadSources() }
        .onChange(of: session.id) { _, _ in reloadSources() }
    }

    // MARK: 控件

    private var controls: some View {
        Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 6) {
            GridRow {
                Text("截面来源").foregroundStyle(.secondary)
                Picker("", selection: Binding(get: { source }, set: { source = $0; recompute() })) {
                    ForEach(sources) { s in Text(s.label).tag(BEMTSource?.some(s)) }
                }
                .labelsHidden()
                .frame(maxWidth: 420, alignment: .leading)
            }
            GridRow {
                Text("转速 rpm").foregroundStyle(.secondary)
                HStack {
                    TextField("例如 3000, 4000, 5000, 6000, 7000", text: $rpmText)
                        .textFieldStyle(.roundedBorder)
                        .frame(maxWidth: 420)
                        .onSubmit { recompute() }
                    Button("重新计算") { recompute() }
                    Button("恢复默认") { rpmText = "3000, 4000, 5000, 6000, 7000"; recompute() }
                }
            }
            GridRow {
                Text("叶片数").foregroundStyle(.secondary)
                HStack {
                    Stepper(value: Binding(get: { blades }, set: { blades = $0; bladesFromPE0 = false; recompute() }), in: 2...6) {
                        Text("\(blades)")
                    }
                    .fixedSize()
                    Text(bladesFromPE0 && run?.pe0Blades != nil ? "（取自 PE0 文件）" : (bladesFromPE0 ? "（默认 2）" : "（手动指定）"))
                        .foregroundStyle(.secondary)
                }
            }
            GridRow {
                Text("").frame(width: 1)
                Toggle("UIUC 几何也只算到重建的积分范围（去掉两者积分范围不同带来的差，只比几何）", isOn: Binding(
                    get: { uiucSameRange }, set: { uiucSameRange = $0; recompute() }))
            }
        }
    }

    // MARK: 几何与积分范围的说明

    @ViewBuilder
    private func geometryNotes(_ r: BEMTRun) -> some View {
        let g = r.geometry
        VStack(alignment: .leading, spacing: 3) {
            Text("直径 \(Fmt.num(2000 * g.R, 1)) mm（\(Fmt.num(2 * g.R / 0.0254, 3)) in），\(Int(g.B)) 叶；桨毂半径比 \(Fmt.num(g.hub_r_R, 4))"
                 + (r.pe0Name.map { "（取自 \($0)）" } ?? "（没有 PE0 参照，取 0，不计叶根损失）")
                 + "；有值站位 \(g.r_R.count) 个。")
            Text("积分范围 r/R \(Fmt.num(r.lo, 2)) 到 \(Fmt.num(r.hi, 2))：从最内一个有值站位（不小于 0.15）算到最外一个有值站位。"
                 + "r/R \(Fmt.num(r.hi, 2)) 以外到叶尖的一段没有重建值，不计入，也不拿 PE0 补，所以推力和功率会偏低。"
                 + "参考 10-04 那份 APC 11x9 重建：补上 PE0 的 0.95 以外站位后，5022 rpm 的 CT 高约 4%、CP 高约 5%。"
                 + "中间缺值的站位按两侧线性插值。")
            if let n = refNote { Text(n).foregroundStyle(.orange) }
            if !r.missing.isEmpty {
                Text("没有主结果的站位：" + r.missing.map { Fmt.num($0, 2) }.joined(separator: "、"))
            }
            if r.uiucGeometry != nil, let lo = r.uiucLo, let hi = r.uiucHi {
                Text("UIUC 几何积分范围 r/R \(Fmt.num(lo, 2)) 到 \(Fmt.num(hi, 3))\(uiucSameRange ? "（已截到与重建相同）" : "（UIUC 表一直到叶尖，所以与重建列的差里包含叶尖段）")。"
                     + "UIUC 参照按 meta 的桨型号查找：\((currentMetaUIUC as NSString?)?.lastPathComponent ?? "—")。")
            }
        }
        .font(.callout)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    @State private var currentMetaUIUC: String?
    /// 会话型号改过、与 compare.json 记的型号不同时的说明（参照按现在的型号重新查找）。
    @State private var refNote: String?

    // MARK: 结果表

    @ViewBuilder
    private func table(_ r: BEMTRun) -> some View {
        let hasU = r.uiucResults != nil
        // 窗口窄时整张表横向滚动，不让单元格折行
        ScrollView(.horizontal) {
        Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 4) {
            GridRow {
                Text("")
                Text("用重建截面").bold().gridCellColumns(6).frame(maxWidth: .infinity, alignment: .center)
                if hasU { Text("用 UIUC 几何").bold().gridCellColumns(4).frame(maxWidth: .infinity, alignment: .center)
                          Text("重建 / UIUC − 1").bold().gridCellColumns(2).frame(maxWidth: .infinity, alignment: .center) }
            }
            GridRow {
                Text("转速 rpm").bold()
                Text("CT").bold(); Text("CP").bold(); Text("推力 g").bold(); Text("推力 N").bold(); Text("功率 W").bold(); Text("失速站位").bold()
                if hasU { Text("CT").bold(); Text("CP").bold(); Text("推力 g").bold(); Text("功率 W").bold(); Text("CT").bold(); Text("CP").bold() }
            }
            Divider().gridCellUnsizedAxes(.horizontal)
            ForEach(Array(r.results.enumerated()), id: \.offset) { i, x in
                GridRow {
                    Text(Fmt.num(x.rpm, 0))
                    Text(Fmt.num(x.CT, 4)); Text(Fmt.num(x.CP, 4))
                    Text(Fmt.num(x.thrustGram, 0)); Text(Fmt.num(x.thrustN, 3)); Text(Fmt.num(x.powerW, 1))
                    Text(String(format: "%.0f%%", 100 * x.stalledFraction))
                    if let u = r.uiucResults?[i] {
                        Text(Fmt.num(u.CT, 4)); Text(Fmt.num(u.CP, 4)); Text(Fmt.num(u.thrustGram, 0)); Text(Fmt.num(u.powerW, 1))
                        Text(String(format: "%+.1f%%", 100 * (x.CT / u.CT - 1))); Text(String(format: "%+.1f%%", 100 * (x.CP / u.CP - 1)))
                    }
                }
                .font(.system(.body, design: .monospaced))
            }
        }
        .fixedSize()
        .padding(.vertical, 4)
        }
        if !hasU {
            Text("这个会话的 compare.json 没有 UIUC 参照几何，不做对比。").font(.callout).foregroundStyle(.secondary)
        }
        Text("“失速站位”是收敛站位里线性升力已超出升力上限的站位所占比例；静态工况下内侧大部分截面处于这一区域，标定时的 76 支 APC 桨中位约 85%。")
            .font(.caption).foregroundStyle(.secondary)
    }

    // MARK: 逐站中间量

    @ViewBuilder
    private func stationDetail(_ r: BEMTRun) -> some View {
        DisclosureGroup("逐站中间量（重建截面，便于诊断）") {
            VStack(alignment: .leading, spacing: 6) {
                Picker("转速", selection: $detailRPMIndex) {
                    ForEach(Array(r.results.enumerated()), id: \.offset) { i, x in Text("\(Fmt.num(x.rpm, 0)) rpm").tag(i) }
                }
                .frame(maxWidth: 240)
                if detailRPMIndex < r.results.count {
                    let x = r.results[detailRPMIndex]
                    ScrollView(.horizontal) {
                    Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 2) {
                        GridRow {
                            ForEach(["r/R", "c mm", "β°", "φ°", "α°", "F", "W m/s", "Re", "cl", "cd", "dT/dr N/m", "失速", "收敛"], id: \.self) { Text($0).bold() }
                        }
                        ForEach(Array(x.stations.enumerated()), id: \.offset) { _, s in
                            GridRow {
                                Text(Fmt.num(s.x, 3)); Text(Fmt.num(1000 * s.c, 1))
                                Text(Fmt.num(s.beta * 180 / .pi, 1)); Text(Fmt.num(s.phi * 180 / .pi, 2)); Text(Fmt.num(s.alpha * 180 / .pi, 2))
                                Text(Fmt.num(s.F, 3)); Text(Fmt.num(s.W, 1)); Text(String(format: "%.0f", s.Re))
                                Text(Fmt.num(s.cl, 3)); Text(Fmt.num(s.cd, 3)); Text(Fmt.num(s.dT_dr, 2))
                                Text(s.stalled ? "是" : "否"); Text(s.converged ? "是" : "否").foregroundStyle(s.converged ? Color.primary : Color.red)
                            }
                            .font(.system(.caption, design: .monospaced))
                        }
                    }
                    .fixedSize()
                    }
                    Text("站位按余弦加密两端取 40 个；φ 是入流角，α = β − φ 是迎角，F 是叶尖与叶根损失系数，W 是合速度。没有收敛的站位不计入推力与扭矩。")
                        .font(.caption).foregroundStyle(.secondary)
                }
            }
            .padding(.top, 4)
        }
    }

    // MARK: 计算

    private func reloadSources() {
        sources = BEMTSource.available(session)
        if source == nil || !sources.contains(where: { $0 == source }) { source = sources.first }
        bladesFromPE0 = true
        recompute()
    }

    private func parseRPMs() -> [Double] {
        let parts = rpmText.split(whereSeparator: { ",，;； \t".contains($0) })
        var out = [Double]()
        for p in parts { if let v = Double(p), v > 0, v < 100_000 { out.append(v) } }
        return Array(out.prefix(20))
    }

    private func recompute() {
        run = nil
        error = nil
        guard let src = source else { return }
        let dec = JSONDecoder()
        guard let data = try? Data(contentsOf: src.url) else { error = "读不出 \(src.url.path)"; return }
        let f: BEMTCompareFile
        do { f = try dec.decode(BEMTCompareFile.self, from: data) } catch { self.error = "compare.json 解析失败：\(error)"; return }
        let R: Double
        if let rm = f.meta?.R_mm, rm > 0 { R = rm / 1000 }
        else if let d = f.meta?.diameter_in, d > 0 { R = d * 0.0254 / 2 }
        else { error = "compare.json 里没有 R_mm，无法确定直径。"; return }
        let rpms = parseRPMs()
        guard !rpms.isEmpty else { error = "转速没有读出有效数字（用逗号或空格分隔，例如 3000, 4000, 5000）。"; return }
        // 会话型号改过（PropModelEdit）时，PE0 与 UIUC 参照按现在的型号重新查找；UIUC 几何照建模时的做法插值到同一组站位（refs.interp）
        var pe0Path = f.meta?.ref_pe0
        var uiucPath = f.meta?.ref_uiuc
        var uiucTable: ReferenceTable? = nil
        refNote = nil
        let cur = session.meta.prop_model
        if !cur.isEmpty, let m = f.meta?.prop_model, !PropModelEdit.same(m, cur) {
            let refs = PropModelEdit.references(model: cur, pe0Root: model.pe0Root, uiucRoot: model.uiucRoot)
            pe0Path = refs.pe0?.path
            uiucPath = refs.uiuc?.path
            uiucTable = refs.uiuc.flatMap { ReferenceFiles.loadUIUC($0) }
            refNote = "这份截面是按型号 \(m) 建模的，会话型号已改为 \(cur)；下面的 PE0 与 UIUC 参照按 \(cur) 重新查找"
                + "（PE0：\(refs.pe0?.lastPathComponent ?? "找不到")，UIUC：\(refs.uiuc?.lastPathComponent ?? "找不到")）。重建截面本身不变。"
        }
        // 桨毂半径比与叶片数：PE0 文件
        let pe0 = pe0Path.flatMap { ReferenceFiles.loadPE0Blade(URL(fileURLWithPath: $0)) }
        if bladesFromPE0 { blades = pe0?.blades ?? 2 }
        let hub = pe0?.hub_r_R ?? 0
        guard let g = BEMT.geometry(rows: f.stations.map { ($0.r_R, $0.c_R_recon, $0.beta_recon) }, R: R, B: Double(blades), hub_r_R: hub) else {
            error = "主结果有值的站位少于 2 个，无法估算。"; return
        }
        let lo = max(max(g.r_R.first!, 0.15), hub + 0.02), hi = min(g.r_R.last!, 0.995)
        let missing = f.stations.filter { $0.c_R_recon == nil || $0.beta_recon == nil }.map { $0.r_R }
        let res = BEMT.solve(g, rpms: rpms, polar: Self.polar, options: Self.options)
        var ug: BEMT.Geometry? = nil
        var ures: [BEMT.Result]? = nil
        var uLo: Double? = nil, uHi: Double? = nil
        var urows = f.stations.map { ($0.r_R, $0.c_R_uiuc, $0.beta_uiuc) }
        if refNote != nil { urows = f.stations.map { ($0.r_R, uiucTable?.interp(1, $0.r_R), uiucTable?.interp(2, $0.r_R)) } }
        if uiucSameRange { urows = urows.filter { $0.0 >= g.r_R.first! - 1e-9 && $0.0 <= g.r_R.last! + 1e-9 } }
        if let u = BEMT.geometry(rows: urows, R: R, B: Double(blades), hub_r_R: hub) {
            ug = u
            ures = BEMT.solve(u, rpms: rpms, polar: Self.polar, options: Self.options)
            uLo = max(max(u.r_R.first!, 0.15), hub + 0.02); uHi = min(u.r_R.last!, 0.995)
        }
        currentMetaUIUC = uiucPath
        if detailRPMIndex >= res.count { detailRPMIndex = 0 }
        run = BEMTRun(geometry: g, results: res, uiucGeometry: ug, uiucResults: ures, missing: missing,
                      pe0Name: pe0 != nil ? (pe0Path as NSString?)?.lastPathComponent : nil, pe0Blades: pe0?.blades,
                      lo: lo, hi: hi, uiucLo: uLo, uiucHi: uHi)
    }
}
