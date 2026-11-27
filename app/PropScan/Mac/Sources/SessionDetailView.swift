import SwiftUI
import PropScanCore

/// 一个会话：信息 / 重建 / 结果。
struct SessionDetailView: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo
    @State private var tab = 0

    var body: some View {
        VStack(spacing: 0) {
            Picker("", selection: $tab) {
                Text("信息").tag(0)
                Text("重建").tag(1)
                Text("结果").tag(2)
            }
            .pickerStyle(.segmented)
            .padding()
            Divider()
            switch tab {
            case 0: SessionInfoView(session: session)
            case 1: ReconstructView(session: session)
            default: ResultsView(session: session)
            }
        }
        .navigationTitle(session.title)
        .onAppear { if session.hasResult { tab = 2 } }
    }
}

struct SessionInfoView: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo
    @State private var editingModel = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                GroupBox("meta.json") {
                    Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                        row("会话", session.meta.session_id.isEmpty ? session.name : session.meta.session_id)
                        GridRow {
                            Text("桨型号").foregroundStyle(.secondary)
                            HStack(spacing: 8) {
                                Text(session.meta.prop_model.isEmpty ? "—" : session.meta.prop_model).textSelection(.enabled)
                                Button("修改…") { editingModel = true }.controlSize(.small)
                                if let r = PropModelEdit.recordedModel(folder: session.dir) {
                                    Text("（采集时填的是 \(r.isEmpty ? "空" : r)）").foregroundStyle(.secondary)
                                }
                            }
                        }
                        row("路别", session.meta.route.isEmpty ? "—" : session.meta.route)
                        row("设备", "\(session.meta.device.isEmpty ? "—" : session.meta.device) / \(session.meta.os_version.isEmpty ? "—" : session.meta.os_version)")
                        row("创建", session.meta.created_utc.isEmpty ? "—" : session.meta.created_utc)
                        row("深度格式", session.meta.depth_format)
                        let b = session.meta.board
                        row("标记板", "\(b.type) \(b.dict) 标记 \(Fmt.num(b.marker_mm, 0)) mm 间距 \(Fmt.num(b.gap_mm, 0)) mm \(b.cols)×\(b.rows)"
                            + (b.margin_mm != 0 ? " 白边 \(Fmt.num(b.margin_mm, 0)) mm" : "") + (b.name.isEmpty ? "" : "（\(b.name)）"))
                        row("摆放方式", CaptureSetup(rawValue: session.meta.setup)?.displayName ?? "未记录")
                        row("垫高", PropSupport.displayName(forRaw: session.meta.support))
                        row("位姿来源", poseSourceText(session.meta))
                        // 采集端已去掉桨面处理一项，新会话一律是 none；只有旧会话记了别的处理方式时才显示这一行。
                        if !session.meta.surface_prep.isEmpty, session.meta.surface_prep != SurfacePrep.none.rawValue {
                            row("桨面处理", SurfacePrep.displayName(forRaw: session.meta.surface_prep))
                        }
                        row("备注", session.meta.notes.isEmpty ? "—" : session.meta.notes)
                        row("帧数", "\(session.frameCount)")
                        row("文件夹", session.dir.path)
                        row("结果", session.hasResult ? "有（out/compare.json）" : "尚未重建")
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
                HStack {
                    Button("在访达中显示") { model.revealInFinder(session.dir) }
                }
            }
            .padding()
        }
        .sheet(isPresented: $editingModel) { PropModelEditor(session: session) }
    }

    /// 与 pipeline/reconstruct.py 的分流规则一致：平放桌面且 pose_source 为 board 时用 iPad 标记板位姿，
    /// 平放桌面其余情况用 ARKit 位姿，支架模式用底板上的打印板，没写摆放方式时流水线抽查画面里有没有标记板再定。
    private func poseSourceText(_ m: SessionMeta) -> String {
        switch CaptureSetup(rawValue: m.setup) {
        case .tabletop: return m.pose_source == PoseSource.board.rawValue ? "标记板（iPad）" : "ARKit"
        case .stand: return "标记板（早期专用支架底板上的打印板，已停用）"
        case nil: return "未记录（流水线抽查画面里有没有标记板再定）"
        }
    }

    @ViewBuilder
    private func row(_ k: String, _ v: String) -> some View {
        GridRow {
            Text(k).foregroundStyle(.secondary)
            Text(v).textSelection(.enabled)
        }
    }
}

/// M4
struct ReconstructView: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo

    var body: some View {
        ReconstructContent(session: session, runner: model.pipeline)
    }
}

struct ReconstructContent: View {
    @EnvironmentObject var model: AppModel
    let session: SessionInfo
    @ObservedObject var runner: PipelineRunner
    @State private var refPE0 = ""
    @State private var refUIUC = ""
    @State private var extra = ""

    private var runningThis: Bool { runner.isRunning && runner.currentSession == session.dir }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            GroupBox("参照几何（留空则按型号在数据集目录里自动匹配）") {
                Grid(alignment: .leading, horizontalSpacing: 8, verticalSpacing: 6) {
                    GridRow {
                        Text("APC PE0").foregroundStyle(.secondary)
                        TextField("例如 …/PE0-FILES_WEB/10x7E-PERF.PE0", text: $refPE0).textFieldStyle(.roundedBorder)
                        Button("选择…") { model.chooseFile(title: "选择 PE0 文件") { refPE0 = $0 } }
                    }
                    GridRow {
                        Text("UIUC geom").foregroundStyle(.secondary)
                        TextField("例如 …/volume-1/data/apce_10x7_geom.txt", text: $refUIUC).textFieldStyle(.roundedBorder)
                        Button("选择…") { model.chooseFile(title: "选择 UIUC geom 文件") { refUIUC = $0 } }
                    }
                    GridRow {
                        Text("附加参数").foregroundStyle(.secondary)
                        TextField("例如 --icp-rounds 1 --trunc-mm 1.5 --hub-xy 0 0", text: $extra).textFieldStyle(.roundedBorder)
                        Text("").frame(width: 1)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            HStack {
                Button(runningThis ? "运行中…" : "开始重建") {
                    model.reconstruct(session, refPE0: refPE0, refUIUC: refUIUC, extra: extra)
                }
                .disabled(runner.isRunning || !model.pipelineReady)
                .keyboardShortcut(.defaultAction)
                if runner.isRunning { Button("停止") { runner.stop() } }
                Spacer()
                if !model.pipelineReady {
                    Text("找不到流水线：\(model.pythonURL.path)。请在设置里指定 pipeline 文件夹并先建好 .venv。")
                        .foregroundStyle(.red).font(.callout)
                }
            }
            if runner.currentSession == session.dir {
                ProgressView(value: runner.progress) { Text(runner.progressText) }
                if let code = runner.lastExitCode, let st = runner.startedAt, let fi = runner.finishedAt {
                    Text(code == 0 ? "完成，用时 \(Int(fi.timeIntervalSince(st))) s。结果在「结果」页。" : "失败，退出码 \(code)，见日志。")
                        .foregroundStyle(code == 0 ? .green : .red)
                }
                GroupBox("日志") {
                    ScrollViewReader { proxy in
                        ScrollView {
                            LazyVStack(alignment: .leading, spacing: 1) {
                                ForEach(Array(runner.log.enumerated()), id: \.offset) { i, line in
                                    Text(line).font(.system(.caption, design: .monospaced)).textSelection(.enabled).id(i)
                                }
                            }.frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .onChange(of: runner.log.count) { _, n in if n > 0 { proxy.scrollTo(n - 1) } }
                    }
                }
            } else if runner.isRunning {
                Text("另一个会话正在重建：\(runner.currentSession?.lastPathComponent ?? "")").foregroundStyle(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding()
        .onChange(of: runner.lastExitCode) { _, code in
            if code == 0 { model.scanSessions() }
        }
    }
}
