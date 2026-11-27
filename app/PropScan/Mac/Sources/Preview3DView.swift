import AppKit
import PropScanCore
import SceneKit
import SwiftUI
import simd

/// 三维预览（2026-10-11 加，结果页“三维预览…”打开）：量到的点加按截面补出的桨面。
/// 可选“另一面”的会话：选了就把那一次的点换到本次的桨坐标系（FaceAlign：先按翻面的几何关系，再小幅配准），截面表按两次合并
/// （SectionMerge，与 merge_tabletop.py 同一规则）；不选就只显示这一次。场景的画法见 PropSurface.swift，结果在哪里找见 SectionSources.swift。
struct Preview3DView: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    let session: SessionInfo
    @ObservedObject private var backfill = Preview3DView.backfillRunner
    @State private var otherID: String?
    @State private var isBack = false
    @State private var data: Preview3DModel?
    @State private var resetToken = 0
    /// 复位时的视角：0 斜上方，1 俯视（沿推力轴往下看），2 顺展向看（从 A 叶尖往毂看，各站截面叠在一起）
    @State private var viewPreset = Int(ProcessInfo.processInfo.environment["PROPSCAN_PREVIEW3D_VIEW"] ?? "") ?? 0
    @State private var selected: Double?
    @State private var modelOverride = ""
    @State private var showSurface = true
    @State private var showPoints = true
    @State private var showContours = true

    /// 补算在关掉预览之后也继续，所以整个 App 只有一个
    @MainActor static let backfillRunner = Backfill3D()

    private let initialBack: Bool?

    /// initialOther、initialSelect、initialBack 只给自动打开（Preview3DAutoshot）用；界面上从结果页打开时都不给
    init(session: SessionInfo, initialOther: String? = nil, initialSelect: Double? = nil, initialBack: Bool? = nil) {
        self.session = session
        self.initialBack = initialBack
        _otherID = State(initialValue: initialOther)
        _selected = State(initialValue: initialSelect)
    }

    private var others: [SessionSections.Candidate] { SessionSections.otherFaceCandidates(for: session, in: model.sessions) }
    private var other: SessionInfo? { otherID.flatMap { id in model.sessions.first { $0.id == id } } }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            header
            if let d = data, let inp = d.input {
                HStack(alignment: .top, spacing: 10) {
                    ZStack(alignment: .topLeading) {
                        PropSceneView(content: d.root, highlight: selected.map { PropSurface.highlight(inp, s: $0) }, resetToken: resetToken, preset: viewPreset,
                                      target: SIMD3(inp.midPlaneX, 0, 0), R: inp.RMM,
                                      visible: ["surface": showSurface, "points": showPoints, "contours": showContours]) { name in pick(name, d) }
                        legend(d).padding(8)
                    }
                    .frame(minWidth: 640, maxWidth: .infinity, minHeight: 560, maxHeight: .infinity)
                    sidePanel(d).frame(width: 360)
                }
            } else {
                VStack(alignment: .leading, spacing: 8) {
                    Text(data?.problem ?? "读取中…").foregroundStyle(.secondary)
                    backfillBox(for: session, label: "补算这一次的三维点")
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            }
            Text("量到的：彩色小球是重建求出的各站弦线两端点（实心 = 由各帧外形边界线求出；小而淡 = 退回外包区域两端，或外形碰到取样范围边），同一站两端用细线连起；"
                 + "彩色闭合线是各站外包轮廓（各视角剪影在截面上的公共部分），它只能比实物大、画不出凹面，采集时朝下的一面看不全，那一侧偏厚。"
                 + "补出的：半透明灰色桨面与毂。桨面按截面表的弦长与桨叶角放在量到的弦线位置上，截面形状是 Clark Y 翼型，厚度比按假设分布"
                 + "（r/R 0.2 处 24%，叶尖 12.5%），毂是假设尺寸的圆柱；这三样都不是量到的。")
                .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
        }
        .padding()
        .frame(minWidth: 1180, minHeight: 780)
        .onAppear {
            isBack = initialBack ?? SessionSections.guessBackFace(session)
            reload()
        }
        .onChange(of: otherID) { _, _ in selected = nil; reload() }
        .onChange(of: isBack) { _, _ in reload() }
        // 补算结束（界面按钮或自动打开触发的都算）就重新读取，补出的结果立刻显示
        .onChange(of: backfill.finishedOK) { _, ok in if ok == true { reload() } }
    }

    // MARK: - 顶部

    private var header: some View {
        HStack(spacing: 12) {
            Text("三维预览 · \(session.title) · \(session.name)").font(.headline)
            Picker("这一次：", selection: $isBack) {
                Text("正面朝上").tag(false)
                Text("反面朝上").tag(true)
            }
            .pickerStyle(.segmented)
            .frame(width: 260)
            Picker("另一面：", selection: $otherID) {
                Text("不选（只显示这一次）").tag(String?.none)
                ForEach(others) { o in
                    Text("\(o.session.title) · \(o.session.name)\(o.sameModel ? "" : "（型号不同）")").tag(String?.some(o.session.id))
                }
            }
            .frame(maxWidth: 460)
            Spacer()
            Toggle("端点", isOn: $showPoints)
            Toggle("外包轮廓", isOn: $showContours)
            Toggle("补出的桨面", isOn: $showSurface)
            Picker("视角：", selection: $viewPreset) {
                Text("斜上方").tag(0)
                Text("俯视").tag(1)
                Text("顺展向").tag(2)
            }
            .frame(width: 220)
            .onChange(of: viewPreset) { _, _ in resetToken += 1 }
            Button("复位视角") { resetToken += 1 }
            Button("重新读取") { reload() }
            Button("关闭") { dismiss() }.keyboardShortcut(.cancelAction)
        }
    }

    private func legend(_ d: Preview3DModel) -> some View {
        VStack(alignment: .leading, spacing: 3) {
            HStack(spacing: 6) {
                Circle().fill(Color(nsColor: PropSurface.primaryColour)).frame(width: 10, height: 10)
                Text("本次（\(isBack ? "反面" : "正面")朝上）量到的端点与外包轮廓")
            }
            if d.other != nil {
                HStack(spacing: 6) {
                    Circle().fill(Color(nsColor: PropSurface.otherColour)).frame(width: 10, height: 10)
                    Text(d.o3d != nil ? "另一面（\(isBack ? "正面" : "反面")朝上）量到的端点与外包轮廓，已换到本次坐标系" : "另一面没有三维点，只参与截面表合并")
                }
            }
            HStack(spacing: 6) {
                RoundedRectangle(cornerRadius: 2).fill(Color(nsColor: PropSurface.surfaceColour).opacity(0.5)).frame(width: 14, height: 10)
                Text("补出的桨面与毂（不是量到的）")
            }
            Text("拖动旋转，滚轮或双指缩放，点一站看数值").foregroundStyle(.secondary)
        }
        .font(.caption)
        .padding(6)
        .background(.regularMaterial, in: RoundedRectangle(cornerRadius: 6))
    }

    // MARK: - 右侧

    private func sidePanel(_ d: Preview3DModel) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 10) {
                GroupBox("数据来源") {
                    VStack(alignment: .leading, spacing: 4) {
                        Text("本次：\(d.lp?.text ?? "—")").textSelection(.enabled)
                        if d.p3d == nil { Text("本次没有三维点（旧会话），下面可以补算。").foregroundStyle(.orange) }
                        if let o = d.other {
                            Text("另一面：\(o.name)；\(d.lo?.text ?? "没有截面结果")").textSelection(.enabled)
                        }
                    }
                    .font(.caption).frame(maxWidth: .infinity, alignment: .leading)
                }
                if d.p3d == nil { backfillBox(for: session, label: "补算这一次的三维点") }
                if let o = d.other, d.o3d == nil { backfillBox(for: o, label: "补算另一面的三维点") }
                if let a = d.align { alignBox(a) }
                stationBox(d)
                tableBox(d)
            }
        }
    }

    private func alignBox(_ a: (best: FaceAlignResult, all: [FaceAlignResult])) -> some View {
        GroupBox("另一面换到本次坐标系") {
            VStack(alignment: .leading, spacing: 4) {
                let b = a.best
                Text("采用：\(b.hypothesis.text)；另一面的 A 叶对本次的 \(b.bladeMap["A"] ?? "?") 叶")
                Text(String(format: "点对 %d 个（r/R 0.25–0.95、两次都由边界线求出、外形闭合的各站两端）", b.nPairs))
                Text(String(format: "只按几何关系：残差中位 %.2f mm，均方根 %.2f mm", b.medianBeforeMM, b.rmsBeforeMM))
                Text(String(format: "再小幅配准后：中位 %.2f mm，均方根 %.2f mm（去掉离群后保留 %d 对）", b.medianAfterMM, b.rmsAfterMM, b.nInliers))
                Text(String(format: "配准修正：转 %.2f°，原点移 %.2f mm", b.correctionDeg, b.correctionShiftMM))
                Divider()
                ForEach(a.all, id: \.hypothesis.rawValue) { r in
                    Text(String(format: "%@：配准前 %.2f / 后 %.2f mm（中位）", r.hypothesis.text, r.medianBeforeMM, r.medianAfterMM))
                        .foregroundStyle(.secondary)
                }
                if !b.hypothesis.isFlip {
                    Text("按“同一面朝上”对齐的残差比按翻面小一半以上，这两次多半是同一面朝上采的，请核对；图上按残差小的方式对齐。")
                        .foregroundStyle(.orange)
                }
            }
            .font(.caption).frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private func stationBox(_ d: Preview3DModel) -> some View {
        GroupBox(selected.map { String(format: "站位 r/R %.2f", $0) } ?? "站位（在图上点一站）") {
            if let s = selected {
                let st = d.merged?.station(s)
                Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 3) {
                    GridRow { Text("").gridColumnAlignment(.leading); Text("c/R").bold(); Text("c mm").bold(); Text("β").bold() }
                    runRows("本次", d.pRun[s], R: d.R)
                    if d.other != nil {
                        runRows("另一面", d.oRun[s], R: d.R, map: d.align?.best.bladeMap)
                    }
                    GridRow {
                        Text(d.other != nil ? "合并值" : "主结果").bold()
                        Text(Fmt.num(st?.cR)); Text(Fmt.num(st?.cR.map { $0 * d.R }, 2)); Text(Fmt.deg(st?.betaDeg))
                    }
                }
                .font(.caption)
                VStack(alignment: .leading, spacing: 2) {
                    if let st {
                        Text("参与的值 \(st.nValues) 个；极差 c/R \(Fmt.num(st.cRRange))，β \(Fmt.deg(st.betaRangeDeg))")
                        Text("两叶角差 \(Fmt.deg(st.betaABGapDeg))（\(st.abGapSource == "max_across_runs" ? "各次取最大" : "这一次")）；可信 \(st.abReliable ? "是" : "否")")
                        Text("对 UIUC：c/R \(Fmt.pct(st.relerrUIUC))，β \(Fmt.deg(st.diffUIUC))；对 PE0：c/R \(Fmt.pct(st.relerrPE0))，β \(Fmt.deg(st.diffPE0))")
                    }
                    Text(String(format: "截面半径 %.1f mm；补出截面的厚度比（假设）%.1f%%", s * d.R, 100 * PropSurface.tc(s)))
                }
                .font(.caption).foregroundStyle(.secondary)
                if let inp = d.input {
                    HStack(spacing: 6) {
                        ForEach(["A", "B"], id: \.self) { b in
                            VStack(spacing: 2) {
                                SectionSketch(inp: inp, s: s, blade: b).frame(height: 150)
                                Text("\(b) 叶截面（横向 → 右，推力轴 ↑，mm 等比例）").font(.caption2).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
            } else {
                Text("点图上的小球或桨面，这里显示该站两次各自的值与合并值。").font(.caption).foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    @ViewBuilder
    private func runRows(_ name: String, _ v: MergeRunStation?, R: Double, map: [String: String]? = nil) -> some View {
        ForEach(["A", "B"], id: \.self) { b in
            let c = b == "A" ? v?.cA : v?.cB, beta = b == "A" ? v?.bA : v?.bB, open = b == "A" ? v?.openA : v?.openB
            GridRow {
                Text("\(name) \(b) 叶" + (map.map { "（对本次 \($0[b] ?? "?")）" } ?? "") + (open == true ? " 外形碰边" : ""))
                Text(Fmt.num(c)); Text(Fmt.num(c.map { $0 * R }, 2)); Text(Fmt.deg(beta))
            }
        }
    }

    private func tableBox(_ d: Preview3DModel) -> some View {
        GroupBox(d.other != nil ? "截面表（两次合并，merge_tabletop.py 的规则）" : "截面表（这一次的主结果）") {
            if let m = d.merged {
                VStack(alignment: .leading, spacing: 4) {
                    Text("r/R 0.35–0.85 对 UIUC：c/R 中位 \(Fmt.pct(m.vsUIUC.cRMedianAbsRelErr))，β 中位 \(Fmt.deg(m.vsUIUC.betaMedianAbsDiffDeg))；"
                         + "对 PE0：\(Fmt.pct(m.vsPE0.cRMedianAbsRelErr))，\(Fmt.deg(m.vsPE0.betaMedianAbsDiffDeg))；可信 \(m.nReliableBand)/\(m.nBand) 站")
                    Grid(alignment: .trailing, horizontalSpacing: 8, verticalSpacing: 1) {
                        GridRow { Text("r/R").bold(); Text("c/R").bold(); Text("β").bold(); Text("值").bold(); Text("可信").bold() }
                        ForEach(m.stations, id: \.rR) { s in
                            GridRow {
                                Text(Fmt.num(s.rR, 2)); Text(Fmt.num(s.cR)); Text(Fmt.deg(s.betaDeg)); Text("\(s.nValues)"); Text(s.abReliable ? "是" : "否")
                            }
                            .foregroundStyle(selected.map { abs($0 - s.rR) < 1e-6 } == true ? Color.accentColor : Color.primary)
                            .onTapGesture { selected = s.rR }
                        }
                    }
                }
                .font(.caption.monospacedDigit()).frame(maxWidth: .infinity, alignment: .leading)
            } else {
                Text("读不到截面表").foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - 补算

    private func backfillBox(for s: SessionInfo, label: String) -> some View {
        GroupBox(label) {
            VStack(alignment: .leading, spacing: 6) {
                Text("把 \(s.name) 的全部帧重新交给 Swift 重建器算一遍（与采集时边收边算同一套计算，约 5 到 15 分钟），"
                     + "结果写到 \(SessionSections.backfillDir(s).path)，不改会话文件夹。补算时不要采集。")
                    .font(.caption).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                HStack {
                    TextField("型号（留空用 meta.json 的：\(s.meta.prop_model)）", text: $modelOverride).textFieldStyle(.roundedBorder)
                    if backfill.running {
                        Button("停止") { backfill.cancel() }
                    } else {
                        Button("补算三维点") {
                            backfill.start(session: s, model: modelOverride, pe0Root: model.pe0Root, uiucRoot: model.uiucRoot) { reload() }
                        }
                    }
                }
                if backfill.running || backfill.finishedOK != nil {
                    if backfill.running { ProgressView(value: backfill.progress) }
                    Text("\(backfill.sessionName)：\(backfill.status)").font(.caption)
                        .foregroundStyle(backfill.finishedOK == false ? Color.red : Color.secondary)
                }
            }
        }
    }

    // MARK: - 数据

    private func reload() {
        data = Preview3DModel.load(primary: session, other: other, isBack: isBack)
    }

    private func pick(_ name: String, _ d: Preview3DModel) {
        let f = name.split(separator: "|")
        if f.first == "pt", f.count >= 2, let s = Double(f[1]) { selected = s; return }
        if f.first == "z", f.count >= 2, let z = Double(f[1]) {
            // 点在桨面上：按 |Z| / R 找最近的一站
            let s = abs(z) / d.R
            selected = d.merged?.table.min { abs($0.rR - s) < abs($1.rR - s) }?.rR
        }
    }
}

/// 三维预览要的全部数据（读文件、合并、对齐、建场景）。
struct Preview3DModel {
    var primary: SessionInfo
    var lp: SessionSections.Located?
    var p3d: Sections3D?
    var pRun: [Double: MergeRunStation] = [:]
    var other: SessionInfo?
    var lo: SessionSections.Located?
    var o3d: Sections3D?
    var oRun: [Double: MergeRunStation] = [:]
    var align: (best: FaceAlignResult, all: [FaceAlignResult])?
    var merged: MergedSections?
    var R: Double = 139.7
    var input: PropSurface.Input?
    var root = SCNNode()
    var problem: String?

    static func load(primary: SessionInfo, other: SessionInfo?, isBack: Bool) -> Preview3DModel {
        var m = Preview3DModel(primary: primary, other: other)
        guard let lp = SessionSections.locate(primary), let cp = SectionsCSV.load(lp.csvURL) else {
            m.problem = "这个会话没有 Swift 重建的截面结果（live_recon/final/ 或补算文件夹里都没有 sections.csv）。"
            return m
        }
        m.lp = lp
        m.p3d = Sections3D.load(lp.s3dURL)
        m.pRun = SectionMerge.readRun(cp)
        let meta = SessionSections.runMeta(lp)
        let refs = SessionSections.references(meta)
        m.R = m.p3d?.frame.R_mm ?? meta.RMM ?? 139.7
        var csvs = [cp]
        if let o = other, let lo = SessionSections.locate(o), let co = SectionsCSV.load(lo.csvURL) {
            m.lo = lo
            m.o3d = Sections3D.load(lo.s3dURL)
            m.oRun = SectionMerge.readRun(co)
            csvs.append(co)
        }
        m.merged = csvs.count > 1 ? SectionMerge.merge(csvs, RMM: m.R, pe0: refs.pe0, uiuc: refs.uiuc)
                                  : SectionMerge.single(cp, RMM: m.R, pe0: refs.pe0, uiuc: refs.uiuc)
        if let p = m.p3d, let o = m.o3d { m.align = FaceAlign.solve(front: p, back: o) }
        guard m.p3d != nil || m.o3d != nil, let table = m.merged else {
            m.problem = "这个会话的结果里没有三维点（sections_3d.json），是 2026-10-11 以前算的。截面表可以看，桨面画不出来；先补算。"
            return m
        }
        let inp = PropSurface.Input(primary: m.p3d, other: m.align == nil ? nil : m.o3d, otherToPrimary: m.align?.best.refined, table: table,
                                    RMM: m.R, primaryIsBack: isBack, midPlaneX: m.p3d?.frame.mid_plane_x_mm ?? 15)
        m.input = inp
        m.root = PropSurface.build(inp)
        return m
    }
}

/// SceneKit 视图：拖动旋转、滚轮缩放（allowsCameraControl），点选。
struct PropSceneView: NSViewRepresentable {
    let content: SCNNode
    let highlight: SCNNode?
    let resetToken: Int
    let preset: Int
    let target: SIMD3<Double>
    let R: Double
    let visible: [String: Bool]
    let onPick: (String) -> Void

    final class Coordinator: NSObject {
        var parent: PropSceneView
        weak var view: SCNView?
        let contentHolder = SCNNode()
        let highlightHolder = SCNNode()
        let cameraNode = SCNNode()
        var homeTransform = SCNMatrix4Identity
        var lastReset = -1
        var lastContent: ObjectIdentifier?
        init(_ p: PropSceneView) { parent = p }

        func home(_ view: SCNView) {
            let t = parent.target, R = parent.R
            let tgt = PropSurface.sv(t)
            switch parent.preset {
            case 1:      // 俯视：沿推力轴往下看，展向朝右
                cameraNode.position = SCNVector3(tgt.x, tgt.y + CGFloat(3.0 * R), tgt.z)
                cameraNode.look(at: tgt, up: SCNVector3(0, 0, -1), localFront: SCNVector3(0, 0, -1))
            case 2:      // 顺展向：从 A 叶尖外面往毂看（平行投影），各站截面叠在一起，看截面形状、轮廓与端点
                cameraNode.position = SCNVector3(tgt.x + CGFloat(2.2 * R), tgt.y, tgt.z)
                cameraNode.look(at: tgt)
            default:     // 从斜上方、略偏一侧看：推力轴朝上，展向朝右
                cameraNode.position = SCNVector3(tgt.x + CGFloat(0.3 * R), tgt.y + CGFloat(1.5 * R), tgt.z + CGFloat(2.4 * R))
                cameraNode.look(at: tgt)
            }
            homeTransform = cameraNode.transform
            cameraNode.camera?.usesOrthographicProjection = parent.preset == 2
            cameraNode.camera?.orthographicScale = 0.22 * R
            view.pointOfView = cameraNode
            view.defaultCameraController.target = tgt
        }

        @objc func clicked(_ g: NSClickGestureRecognizer) {
            guard let v = view else { return }
            let p = g.location(in: v)
            let hits = v.hitTest(p, options: [.searchMode: SCNHitTestSearchMode.all.rawValue, .ignoreHiddenNodes: true])
            if let h = hits.first(where: { $0.node.name?.hasPrefix("pt|") == true }) { parent.onPick(h.node.name!); return }
            if let h = hits.first(where: { $0.node.name?.hasPrefix("surf|") == true }) {
                // 场景 x = 桨系 Z
                parent.onPick(String(format: "z|%.3f", Double(h.worldCoordinates.x)))
            }
        }
    }

    func makeCoordinator() -> Coordinator { Coordinator(self) }

    func makeNSView(context: Context) -> SCNView {
        let v = SCNView()
        let scene = SCNScene()
        v.scene = scene
        v.backgroundColor = NSColor.windowBackgroundColor
        v.allowsCameraControl = true
        v.antialiasingMode = .multisampling4X
        v.autoenablesDefaultLighting = false
        let cam = SCNCamera()
        cam.zNear = 1; cam.zFar = 20000; cam.fieldOfView = 35
        context.coordinator.cameraNode.camera = cam
        scene.rootNode.addChildNode(context.coordinator.cameraNode)
        let amb = SCNNode(); amb.light = SCNLight(); amb.light!.type = .ambient; amb.light!.intensity = 450
        scene.rootNode.addChildNode(amb)
        let key = SCNNode(); key.light = SCNLight(); key.light!.type = .directional; key.light!.intensity = 800
        key.eulerAngles = SCNVector3(-CGFloat.pi / 3, CGFloat.pi / 5, 0)
        scene.rootNode.addChildNode(key)
        scene.rootNode.addChildNode(context.coordinator.contentHolder)
        scene.rootNode.addChildNode(context.coordinator.highlightHolder)
        context.coordinator.view = v
        context.coordinator.home(v)
        let g = NSClickGestureRecognizer(target: context.coordinator, action: #selector(Coordinator.clicked(_:)))
        v.addGestureRecognizer(g)
        return v
    }

    func updateNSView(_ v: SCNView, context: Context) {
        let c = context.coordinator
        c.parent = self
        if c.lastContent != ObjectIdentifier(content) {
            c.contentHolder.childNodes.forEach { $0.removeFromParentNode() }
            c.contentHolder.addChildNode(content)
            c.lastContent = ObjectIdentifier(content)
        }
        for g in content.childNodes {
            if let n = g.name, n.hasPrefix("group|") { g.isHidden = !(visible[String(n.dropFirst(6))] ?? true) }
        }
        c.highlightHolder.childNodes.forEach { $0.removeFromParentNode() }
        if let h = highlight { c.highlightHolder.addChildNode(h) }
        if c.lastReset != resetToken {
            if c.lastReset >= 0 { c.home(v) }
            c.lastReset = resetToken
        }
    }
}

/// 选中站位的截面小图（2026-10-11）：本次与另一面的外包轮廓和端点、补出的 Clark Y 截面，画在同一个截面平面里。
/// 横轴是桨系 Y（横向），纵轴是 X（推力轴），等比例。
struct SectionSketch: View {
    let inp: PropSurface.Input
    let s: Double
    let blade: String

    struct Layer { var pts: [SIMD2<Double>]; var closed: Bool; var colour: Color; var width: CGFloat; var dots: [SIMD2<Double>] }

    var layers: [Layer] {
        var out = [Layer]()
        func xy(_ p: SIMD3<Double>) -> SIMD2<Double> { SIMD2(p.y, p.x) }
        if let st = inp.table.station(s), let c = st.cR, let b = st.betaDeg,
           let l = PropSurface.sectionLoop(inp, s: s, blade: blade, cR: c, betaDeg: b) {
            out.append(Layer(pts: l.map(xy), closed: true, colour: Color(nsColor: PropSurface.surfaceColour), width: 3, dots: []))
        }
        if let e = inp.primary?.end(s, blade) {
            out.append(Layer(pts: e.contour3D.map(xy), closed: true, colour: Color(nsColor: PropSurface.primaryColour), width: 1, dots: [xy(e.p), xy(e.q)]))
        }
        if let o = inp.other, let T = inp.otherToPrimary {
            for e in o.ends where abs(e.r_R - s) < 1e-6 {
                let p = T.apply(e.p), q = T.apply(e.q)
                guard (p.z >= 0 ? "A" : "B") == blade else { continue }
                out.append(Layer(pts: e.contour3D.map { xy(T.apply($0)) }, closed: true, colour: Color(nsColor: PropSurface.otherColour), width: 1,
                                 dots: [xy(p), xy(q)]))
            }
        }
        return out
    }

    var body: some View {
        Canvas { ctx, size in
            let L = layers
            let all = L.flatMap { $0.pts + $0.dots }
            guard let x0 = all.map(\.x).min(), let x1 = all.map(\.x).max(), let y0 = all.map(\.y).min(), let y1 = all.map(\.y).max() else { return }
            let k = min(Double(size.width) / max(x1 - x0, 1), Double(size.height) / max(y1 - y0, 1)) * 0.9
            let cx = 0.5 * (x0 + x1), cy = 0.5 * (y0 + y1)
            func pt(_ p: SIMD2<Double>) -> CGPoint {
                CGPoint(x: Double(size.width) / 2 + (p.x - cx) * k, y: Double(size.height) / 2 - (p.y - cy) * k)
            }
            for l in L {
                var path = Path()
                for (i, p) in l.pts.enumerated() { i == 0 ? path.move(to: pt(p)) : path.addLine(to: pt(p)) }
                if l.closed { path.closeSubpath() }
                ctx.stroke(path, with: .color(l.colour), lineWidth: l.width)
                for d in l.dots {
                    let c = pt(d)
                    ctx.fill(Path(ellipseIn: CGRect(x: c.x - 3, y: c.y - 3, width: 6, height: 6)), with: .color(l.colour))
                }
            }
        }
        .background(Color(nsColor: .textBackgroundColor), in: RoundedRectangle(cornerRadius: 4))
    }
}
