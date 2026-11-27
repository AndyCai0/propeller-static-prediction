import SwiftUI
import PropScanCore

/// M5 + M6
struct ResultsView: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo
    @State private var bundle: ResultBundle?
    @State private var other: ResultBundle?
    @State private var show3D = false          // 三维预览（2026-10-11，Preview3DView.swift）

    private var candidates: [SessionInfo] { model.sessions.filter { $0.hasResult && $0.id != session.id } }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Picker("并排比较：", selection: Binding(get: { model.compareWith }, set: { model.compareWith = $0 })) {
                    Text("无").tag(SessionInfo?.none)
                    ForEach(candidates) { s in
                        Text("\(s.title) · \(s.routeText) · \(s.name)").tag(SessionInfo?.some(s))
                    }
                }
                .frame(maxWidth: 520)
                Spacer()
                Button("三维预览…") { show3D = true }
                Button("重新读取") { load() }
                Button("打开输出文件夹") { model.openFolder(session.outDir) }.disabled(bundle == nil)
                Button("导出…") { model.exportResults(session) }.disabled(bundle == nil)
            }
            .padding([.horizontal, .top])
            if let b = bundle {
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        HStack(alignment: .top, spacing: 12) {
                            ResultPanel(bundle: b)
                            if let o = other { ResultPanel(bundle: o) }
                        }
                        BEMTSection(session: session)
                    }
                    .padding()
                }
            } else if !BEMTSource.available(session).isEmpty {
                // 只有实时建模结果（live_recon/）、没有流水线 out/ 的会话：上面的验收表读的是 out/，这里只给叶素动量估算
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        Text("这个会话没有流水线结果（out/compare.json），验收表与图在「重建」页运行流水线后才有；下面用实时建模的截面做叶素动量估算。")
                            .foregroundStyle(.secondary)
                        BEMTSection(session: session)
                    }
                    .padding()
                }
            } else {
                Spacer()
                Text("这个会话还没有结果。到「重建」页运行流水线。").foregroundStyle(.secondary)
                Spacer()
            }
        }
        .onAppear { load() }
        .sheet(isPresented: $show3D) { Preview3DView(session: session).environmentObject(model) }
        .onChange(of: model.compareWith) { _, s in other = s.flatMap(ResultBundle.load) }
    }

    private func load() {
        bundle = ResultBundle.load(session)
        other = model.compareWith.flatMap(ResultBundle.load)
    }
}

struct ResultPanel: View {
    let bundle: ResultBundle

    var body: some View {
        let c = bundle.compare
        VStack(alignment: .leading, spacing: 10) {
            Text("\(c.meta?.prop_model ?? "") · \(c.meta?.route ?? "") · \(bundle.session.name)").font(.headline)
            if let m = c.meta?.prop_model, !bundle.session.meta.prop_model.isEmpty, !PropModelEdit.same(m, bundle.session.meta.prop_model) {
                Text("这份结果是按型号 \(m) 算的，会话型号已改为 \(bundle.session.meta.prop_model)。下面与 PE0、UIUC 的对照仍是旧型号的，重新建模后才会更新。")
                    .font(.callout).foregroundStyle(.orange)
            }
            GroupBox("验收（r/R 0.35–0.85，线：c/R 中位绝对相对误差 ≤ 5%，β 中位绝对差 ≤ 1.5°）") {
                Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                    GridRow {
                        Text("").gridColumnAlignment(.leading)
                        Text("c/R 中位").bold(); Text("c/R 最大").bold(); Text("β 中位").bold(); Text("β 最大").bold(); Text("判定").bold()
                    }
                    vsRow("vs UIUC 实测", c.summary.vs_uiuc)
                    vsRow("vs PE0 设计", c.summary.vs_pe0)
                    if let p = c.summary.pe0_vs_uiuc {
                        GridRow { Text("PE0 vs UIUC（背景）").foregroundStyle(.secondary); Text(Fmt.pct(p.cR_median_abs_relerr)); Text("—"); Text(Fmt.deg(p.beta_median_abs_diff_deg)); Text("—"); Text("—") }
                    }
                    if let p = c.summary.blade_A_vs_B {
                        GridRow { Text("两叶之间").foregroundStyle(.secondary); Text(Fmt.pct(p.cR_median_abs_relerr)); Text("—"); Text(Fmt.deg(p.beta_median_abs_diff_deg)); Text("—"); Text("—") }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if let methods = c.summary.methods, !methods.isEmpty {
                GroupBox("两种方法对照 UIUC 实测（同一区间；主结果取：\(primaryText(c.meta?.primary))）") {
                    Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 4) {
                        GridRow {
                            Text("")
                            Text("c/R 中位").bold(); Text("c/R 最大").bold(); Text("β 中位").bold(); Text("β 最大").bold(); Text("判定").bold()
                        }
                        if let m = methods["depth"] { vsRow("深度融合", m.vs_uiuc) }
                        if let m = methods["silhouette"] { vsRow("彩色帧外形（轮廓法）", m.vs_uiuc) }
                        if let p = c.summary.silhouette_vs_depth {
                            GridRow { Text("两种方法之间").foregroundStyle(.secondary); Text(Fmt.pct(p.cR_median_abs_relerr)); Text("—"); Text(Fmt.deg(p.beta_median_abs_diff_deg)); Text("—"); Text("—") }
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            HStack(alignment: .top, spacing: 8) {
                plot(bundle.cRPlot)
                plot(bundle.betaPlot)
            }
            GroupBox("重建信息") {
                let m = c.meta
                Text("帧 \(m?.n_frames ?? 0)，有位姿 \(m?.n_frames_with_pose ?? 0)，融合 \(m?.n_frames_fused ?? 0)；R = \(Fmt.num(m?.R_mm, 2)) mm（直径 \(Fmt.num(m?.diameter_in, 3)) in）；体素 \(Fmt.num(m?.voxel_mm, 2)) mm，截断 \(Fmt.num(m?.trunc_mm, 2)) mm，ICP \(m?.icp_rounds ?? 0) 轮；用时 \(Int(m?.elapsed_sec ?? 0)) s")
                    .font(.callout)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Text("PE0：\((m?.ref_pe0 as NSString?)?.lastPathComponent ?? "无")   UIUC：\((m?.ref_uiuc as NSString?)?.lastPathComponent ?? "无")")
                    .font(.caption).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            GroupBox("逐站位") {
                StationTable(stations: c.stations)
                    .frame(minHeight: 420)
            }
        }
        .frame(minWidth: 520, maxWidth: .infinity)
    }

    private func primaryText(_ p: String?) -> String {
        switch p {
        case "depth": return "深度融合"
        case "silhouette": return "轮廓法"
        default: return "轮廓法有值的站位取轮廓法，其余取深度融合"
        }
    }

    @ViewBuilder
    private func vsRow(_ name: String, _ v: CompareVs?) -> some View {
        GridRow {
            Text(name)
            Text(Fmt.pct(v?.cR_median_abs_relerr))
            Text(Fmt.pct(v?.cR_max_abs_relerr))
            Text(Fmt.deg(v?.beta_median_abs_diff_deg))
            Text(Fmt.deg(v?.beta_max_abs_diff_deg))
            let ok = (v?.pass_cR ?? false) && (v?.pass_beta ?? false)
            Text(v?.n_stations == nil || v?.n_stations == 0 ? "无参照" : (ok ? "通过" : "未通过"))
                .foregroundStyle((v?.n_stations ?? 0) == 0 ? Color.secondary : (ok ? Color.green : Color.red))
        }
    }

    @ViewBuilder
    private func plot(_ url: URL) -> some View {
        if let img = NSImage(contentsOf: url) {
            Image(nsImage: img).resizable().aspectRatio(contentMode: .fit).frame(maxWidth: .infinity)
                .onTapGesture(count: 2) { NSWorkspace.shared.open(url) }
        } else {
            Text("缺少 \(url.lastPathComponent)").foregroundStyle(.secondary)
        }
    }
}

struct StationTable: View {
    let stations: [CompareStation]

    var body: some View {
        // TableColumnBuilder 最多 10 列：PE0 两列不放进表里，图与 sections.csv 里仍有。Δ 两列按主结果算。
        Table(stations) {
            TableColumn("r/R") { Text(Fmt.num($0.r_R, 2)) }.width(44)
            TableColumn("c/R 深度") { Text(Fmt.num($0.c_R_depth ?? $0.c_R_recon)) }
            TableColumn("c/R 轮廓") { Text(Fmt.num($0.c_R_sil)) }
            TableColumn("c/R UIUC") { Text(Fmt.num($0.c_R_uiuc)) }
            TableColumn("Δc/R vs UIUC") { Text(Fmt.pct($0.c_R_relerr_uiuc)) }
            TableColumn("β 深度") { Text(Fmt.num($0.beta_depth ?? $0.beta_recon, 2)) }
            TableColumn("β 轮廓") { Text(Fmt.num($0.beta_sil, 2)) }
            TableColumn("β UIUC") { Text(Fmt.num($0.beta_uiuc, 2)) }
            TableColumn("Δβ vs UIUC") { Text(Fmt.deg($0.beta_diff_uiuc)) }
            TableColumn("主结果取自") { Text($0.source == "silhouette" ? "轮廓" : "深度") }.width(70)
        }
    }
}
