import SwiftUI
import PropScanCore

struct ContentView: View {
    @EnvironmentObject var model: AppModel

    var body: some View {
        NavigationSplitView {
            List(selection: $model.selection) {
                Section("接收") {
                    Label("实时接收", systemImage: "antenna.radiowaves.left.and.right")
                        .tag(AppModel.NavItem.live)
                }
                Section("会话（\(model.sessions.count)）") {
                    ForEach(model.sessions) { s in
                        SessionRow(session: s).tag(AppModel.NavItem.session(s.id))
                    }
                }
            }
            .listStyle(.sidebar)
            .navigationSplitViewColumnWidth(min: 240, ideal: 280)
            .toolbar {
                ToolbarItemGroup {
                    Button { model.scanSessions() } label: { Label("重新扫描", systemImage: "arrow.clockwise") }
                    Button { model.importFolders() } label: { Label("导入文件夹…", systemImage: "square.and.arrow.down") }
                }
            }
        } detail: {
            switch model.selection {
            case .live, .none:
                LiveContent(rx: model.receiver, live: model.live)
            case .session:
                if let s = model.session(for: model.selection) {
                    SessionDetailView(session: s).id(s.id + "|" + s.meta.prop_model)
                } else {
                    Text("会话不存在，请重新扫描").foregroundStyle(.secondary)
                }
            }
        }
        .overlay(alignment: .bottom) {
            if let e = model.scanError {
                Text(e).font(.callout).padding(8).background(.yellow.opacity(0.2)).cornerRadius(6).padding()
            }
        }
    }
}

struct SessionRow: View {
    let session: SessionInfo
    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack {
                Text(session.title).font(.body).lineLimit(1)
                Spacer()
                if session.hasResult { Image(systemName: "checkmark.circle.fill").foregroundStyle(.green) }
            }
            Text("\(session.routeText) · \(session.frameCount) 帧 · \(session.name)")
                .font(.caption).foregroundStyle(.secondary).lineLimit(1)
        }
    }
}

/// M2
struct LiveContent: View {
    @ObservedObject var rx: FrameReceiver
    @ObservedObject var live: LiveCapture
    @EnvironmentObject var model: AppModel

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            GroupBox("服务状态") {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                    GridRow { Text("监听").foregroundStyle(.secondary); Text(rx.listenerState) }
                    GridRow { Text("Bonjour 名称").foregroundStyle(.secondary); Text(rx.serviceName.isEmpty ? "—" : rx.serviceName) }
                    GridRow { Text("连接数").foregroundStyle(.secondary); Text("\(rx.connections)") }
                    GridRow { Text("当前会话").foregroundStyle(.secondary); Text(rx.currentSessionName ?? "—") }
                    GridRow { Text("已收帧 / 帧率").foregroundStyle(.secondary); Text("\(rx.frameCount) 帧 · \(String(format: "%.1f", rx.fps)) fps · \(ByteCountFormatter.string(fromByteCount: rx.bytesReceived, countStyle: .file))") }
                    GridRow { Text("导入文件夹").foregroundStyle(.secondary); Text(model.importDir).textSelection(.enabled) }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            GroupBox("文件传输（采集结束后，在 iPhone 的会话列表里点“传到 Mac”）") {
                Grid(alignment: .leading, horizontalSpacing: 16, verticalSpacing: 4) {
                    GridRow { Text("监听").foregroundStyle(.secondary); Text(model.transferState) }
                    GridRow {
                        Text("本机地址").foregroundStyle(.secondary)
                        Text(AppModel.localAddresses().joined(separator: "   ")).textSelection(.enabled)
                    }
                    if let p = model.transferProgress {
                        GridRow {
                            Text("当前").foregroundStyle(.secondary)
                            HStack {
                                Text("\(p.name)：\(p.stateText)")
                                ProgressView(value: p.fraction).frame(width: 160)
                                Text("\(p.filesDone)/\(p.filesTotal) 个文件")
                            }
                        }
                        GridRow {
                            Text("速度").foregroundStyle(.secondary)
                            Text("最近一秒 \(TransferProgress.rateText(p.recentBytesPerSecond))   平均 \(TransferProgress.rateText(p.averageBytesPerSecond))   接口 \(p.interface.isEmpty ? "—" : p.interface)")
                                .font(.system(.body, design: .monospaced))
                        }
                    }
                    ForEach(Array(model.transferHistory.suffix(4).enumerated()), id: \.offset) { _, line in
                        GridRow { Text("记录").foregroundStyle(.secondary); Text(line).font(.caption).textSelection(.enabled) }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            if live.active || live.framesReceived > 0 {
                GroupBox(live.guideFromPhone ? "实时采集（覆盖图与提示来自 iPhone，两边显示相同；Mac 自己算的一份存进 coverage_mac.json）" : "实时采集（iPhone 实时发来全部数据；找桨与视角覆盖在 Mac 上算）") {
                    HStack(alignment: .top, spacing: 16) {
                        CoverageDialView(state: live.guide).frame(width: 150, height: 150)
                            .background(Color.black.opacity(0.8), in: RoundedRectangle(cornerRadius: 8))
                        VStack(alignment: .leading, spacing: 6) {
                            if let step = live.guide.step {
                                Text(GuideStatus.stepTitle(step)).font(.headline).foregroundStyle(.secondary)
                            }
                            Text(live.guide.hint).font(.title3).bold()
                                .foregroundStyle(live.guide.located && live.guide.qualifies ? Color.primary : Color.orange)
                            if live.guide.located { Text(live.guide.summary) }
                            if !live.motionWarning.isEmpty { Text(live.motionWarning).foregroundStyle(.orange).bold() }
                            else if !live.motionBlurText.isEmpty { Text(live.motionBlurText).foregroundStyle(.secondary) }
                            Text("\(live.active ? "正在接收" : "已结束")：\(live.sessionName)  ·  \(live.trackingText)").foregroundStyle(.secondary)
                            if !live.torchText.isEmpty { Text(live.torchText).foregroundStyle(.secondary) }
                            Text("已收 \(live.framesReceived) 帧 · \(live.rateText) · 手机端丢 \(live.droppedByPhone) 帧 · Mac 端丢 \(live.droppedOnMac) 帧")
                                .font(.system(.body, design: .monospaced))
                            if !live.phoneTimingText.isEmpty {
                                Text(live.phoneTimingText).font(.system(.body, design: .monospaced)).foregroundStyle(.secondary)
                            }
                            Text("绿色已够，灰色还缺；黄点是手机现在的位置，图上左边就是操作者的左手边。浅绿是已计入一部分。最外的虚线圈是平视圈，只在桨垫高时要求。四环外面两段青色弧是测厚度的格子（桨两侧、由外到内仰角由低到高），每格要几次从低到高的独立经过。存盘：iPhone 发压缩视频时 raw/video.mov 原样写入 HEVC，发未压缩画面时为 ProRes 422 HQ。")
                                .font(.caption).foregroundStyle(.secondary)
                            if let e = live.lastError { Text(e).foregroundStyle(.red) }
                        }
                        Spacer(minLength: 0)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            LiveReconBox(live: live)
            HStack(alignment: .top, spacing: 12) {
                GroupBox(live.active ? "彩色帧（框线与 iPhone 上的相同：绿色这一帧计入覆盖，黄色不计入；橙色细线是认出的标记板）" : "彩色帧") {
                    imageBox(live.active ? live.preview : rx.colorImage, box: live.active ? live.previewBox : [], boxOK: live.previewBoxQualifies,
                             board: live.active ? live.previewBoard : [])
                }
                GroupBox("深度伪彩（蓝近红远，0.10–0.80 m；黑 = 无效）") { imageBox(rx.depthImage) }
            }
            .frame(maxHeight: 460)
            HStack {
                Text("当前帧有效深度比例").foregroundStyle(.secondary)
                ProgressView(value: rx.validRatio).frame(width: 200)
                Text(rx.depthStats.isEmpty ? "—" : rx.depthStats).font(.system(.body, design: .monospaced))
            }
            Text(rx.lastFrameInfo).font(.caption).foregroundStyle(.secondary)
            GroupBox("接收日志") {
                ScrollViewReader { proxy in
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 1) {
                            ForEach(Array(rx.log.enumerated()), id: \.offset) { i, line in
                                Text(line).font(.system(.caption, design: .monospaced)).id(i)
                            }
                        }.frame(maxWidth: .infinity, alignment: .leading)
                    }
                    .onChange(of: rx.log.count) { _, n in if n > 0 { proxy.scrollTo(n - 1) } }
                }
                .frame(minHeight: 80)
            }
            if let e = rx.lastError { Text(e).foregroundStyle(.red).font(.callout) }
        }
        .padding()
        .navigationTitle("实时接收")
    }

    @ViewBuilder
    private func imageBox(_ img: NSImage?, box: [CGPoint] = [], boxOK: Bool = false, board: [CGPoint] = []) -> some View {
        ZStack {
            Rectangle().fill(Color.black.opacity(0.85))
            if let img {
                Image(nsImage: img).resizable().aspectRatio(contentMode: .fit)
                    .overlay {
                        // 板模式：认出的标记板外形，橙色细线
                        if board.count >= 3 {
                            Canvas { ctx, size in
                                var path = Path()
                                path.move(to: CGPoint(x: board[0].x * size.width, y: board[0].y * size.height))
                                for p in board.dropFirst() { path.addLine(to: CGPoint(x: p.x * size.width, y: p.y * size.height)) }
                                path.closeSubpath()
                                ctx.stroke(path, with: .color(.orange), lineWidth: 1.5)
                            }
                        }
                    }
                    .overlay {
                        // 框线：8 个角按比例坐标画在按比例缩放后的图上（overlay 的尺寸就是图的尺寸）
                        if box.count == 8 {
                            Canvas { ctx, size in
                                let edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
                                var path = Path()
                                for (a, b) in edges {
                                    path.move(to: CGPoint(x: box[a].x * size.width, y: box[a].y * size.height))
                                    path.addLine(to: CGPoint(x: box[b].x * size.width, y: box[b].y * size.height))
                                }
                                ctx.stroke(path, with: .color(boxOK ? .green : .yellow), lineWidth: 2)
                            }
                        }
                    }
            } else {
                Text("等待帧").foregroundStyle(.secondary)
            }
        }
        .frame(minWidth: 320, minHeight: 240)
    }
}

/// 实时建模（第三批 D）：边收边算的当前结果与会话结束后的收尾结果。
struct LiveReconBox: View {
    @ObservedObject var live: LiveCapture

    var body: some View {
        GroupBox("实时建模（板模式；每 10 s 采集时间出一次截面，结果写进会话文件夹的 live_recon/）") {
            VStack(alignment: .leading, spacing: 6) {
                Toggle("边收边算（关掉后正在采集的会话停止计算；打开从下一次采集起生效）", isOn: Binding(
                    get: { live.reconEnabled }, set: { live.setReconEnabled($0) }))
                let r = live.recon
                if !r.status.isEmpty { Text(r.status).foregroundStyle(r.running ? Color.primary : Color.secondary) }
                if let e = r.error { Text(e).foregroundStyle(.red) }
                if r.running || r.framesDone > 0 {
                    Text("已算 \(r.framesDone) 帧，排队 \(r.framesQueued) 帧\(r.outputsSkipped > 0 ? "，因跟不上跳过 \(r.outputsSkipped) 次输出" : "")")
                        .font(.system(.body, design: .monospaced)).foregroundStyle(.secondary)
                }
                HStack(alignment: .top, spacing: 24) {
                    if let s = r.last, !(s.strict) {
                        ReconSummaryGrid(title: String(format: "最近一次输出（采集第 %.0f s，%d 帧）", s.tCaptureS, s.nFrames), s: s)
                    }
                    if let s = r.strictResult ?? r.finalResult {
                        ReconSummaryGrid(title: s.strict ? "收尾结果（严格收尾）" : "收尾结果（最后一次输出）", s: s)
                    }
                    Spacer(minLength: 0)
                }
                if !r.folder.isEmpty { Text(r.folder).font(.caption).foregroundStyle(.secondary).textSelection(.enabled) }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

struct ReconSummaryGrid: View {
    let title: String
    let s: IncrementalReconstructor.OutputSummary

    var body: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title).font(.headline)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                GridRow { Text("状态").foregroundStyle(.secondary); Text(s.stageText) }
                GridRow { Text("直径").foregroundStyle(.secondary); Text(s.diameterIn.map { String(format: "%.3f in", $0) } ?? "—") }
                GridRow { Text("选中视角").foregroundStyle(.secondary)
                    Text(s.nSelected.map { "\($0) 个" + (s.nNewViews.map { "（这次新算 \($0) 个）" } ?? "") } ?? "—") }
                GridRow { Text("c/R 对 UIUC").foregroundStyle(.secondary)
                    Text(s.cRUIUC.map { String(format: "中位误差 %.2f%%", 100 * $0) } ?? (s.diameterIn == nil ? "—" : "没有 UIUC 参照")) }
                GridRow { Text("β 对 UIUC").foregroundStyle(.secondary)
                    Text(s.betaUIUC.map { String(format: "中位差 %.2f°", $0) } ?? (s.diameterIn == nil ? "—" : "没有 UIUC 参照")) }
                GridRow { Text("可信站").foregroundStyle(.secondary)
                    Text(s.nReliable.map { "\($0)/\(s.nBand ?? 0) 站" } ?? "—") }
                GridRow { Text("桨高").foregroundStyle(.secondary)
                    Text((s.heightMM.map { String(format: "%.1f mm", $0) } ?? "—") + (s.strict ? "" : (s.held ? "，位置已稳定（保持）" : (s.placeChanged ? "，位置刚换值" : "，还没稳定")))) }
                GridRow { Text("用时").foregroundStyle(.secondary); Text(String(format: "%.1f s", s.seconds)) }
            }
        }
    }
}
