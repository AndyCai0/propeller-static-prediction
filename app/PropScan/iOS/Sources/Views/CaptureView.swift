import SwiftUI
import PropScanCore

/// 采集画面：预览（I4）+ 提示（I7）+ 状态。
/// 竖屏时状态卡在上、操作卡在下。横屏时两张卡改成上下两条窄条，整个画面宽度留给桨：
/// 桨顺着画面长边时叶尖在左右两端，卡片放在左右两侧会把叶尖盖住。
struct CaptureView: View {
    @ObservedObject var coordinator: CaptureCoordinator
    @Environment(\.dismiss) private var dismiss
    /// 两张卡片是否显示。经数据线连上 Mac 之后自动收起（状态和提示都在 Mac 上看），点一下画面可以再调出来。
    @State private var showPanels = true

    var body: some View {
        Group {
            if coordinator.isFinishing {
                CaptureFinishView(rows: coordinator.finishRows, complete: coordinator.finishComplete,
                                  sessionName: coordinator.meta.session_id, onDone: { dismiss() })
            } else { captureContent }
        }
        .interactiveDismissDisabled()
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
        .onChange(of: coordinator.finishComplete) { _, complete in
            if complete { UIApplication.shared.isIdleTimerDisabled = false }
        }
    }

    private var captureContent: some View {
        GeometryReader { geo in
            let landscape = geo.size.width > geo.size.height
            ZStack {
                Color.black.ignoresSafeArea()
                preview(landscape: landscape)
                    .contentShape(Rectangle())
                    .onTapGesture { showPanels.toggle() }
                if showPanels {
                    VStack(spacing: 0) {
                        if landscape { topStrip } else { topPanel }
                        Spacer(minLength: 0)
                        if landscape { bottomStrip } else { bottomPanel }
                    }
                    .padding(landscape ? 8 : 16)
                } else {
                    minimalOverlay.padding(landscape ? 8 : 16)
                }
            }
        }
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            coordinator.start()
            #if targetEnvironment(simulator)
            if LayoutCheck.enabled {
                DispatchQueue.main.asyncAfter(deadline: .now() + 1.0) {
                    coordinator.guideState = LayoutCheck.demoState()
                    if LayoutCheck.minimal { showPanels = false }
                    // 转屏请求要等全屏页弹出完成之后再发，太早会被系统忽略。
                    if LayoutCheck.landscape,
                       let scene = UIApplication.shared.connectedScenes.compactMap({ $0 as? UIWindowScene }).first(where: { $0.activationState == .foregroundActive }) {
                        scene.requestGeometryUpdate(.iOS(interfaceOrientations: .landscapeRight)) { err in
                            print("LayoutCheck: requestGeometryUpdate failed: \(err)")
                        }
                    }
                }
            }
            #endif
        }
        .onChange(of: coordinator.liveConnected) { _, connected in
            showPanels = !connected
        }
    }

    @ViewBuilder
    private func preview(landscape: Bool) -> some View {
        if coordinator.route == .rear, let session = coordinator.arSession, coordinator.settings.previewEnabled {
            CaptureSceneView(session: session, guide: coordinator.guide)
                .ignoresSafeArea()
        } else if coordinator.route == .front {
            VStack {
                if let img = coordinator.depthImage {
                    Image(uiImage: img)
                        .resizable()
                        .aspectRatio(contentMode: .fit)
                        .padding(.top, landscape ? 56 : 120)
                } else {
                    Text(coordinator.isRunning ? "等待深度帧" : "未启动")
                        .foregroundStyle(.white)
                }
                Spacer()
            }
        } else {
            Text("预览已关闭")
                .foregroundStyle(.white)
        }
    }

    /// 只留相机画面时：左上角一行传输状态，右上角一个视角覆盖图的小窗（Andy 2026-09-21 定），右下角一个小的结束按钮。
    /// 需要警告时（移动太快、出错）在左上角多一行。小窗下面的几个字说明这一帧为什么计入或不计入。
    /// 板模式第 1、2 步和刚定下时，左下角另有一块提示（Andy 2026-09-23：连上 Mac 后手机上看不到引导，要在手机上也看得到）。
    private var minimalOverlay: some View {
        VStack {
            HStack(alignment: .top) {
                VStack(alignment: .leading, spacing: 2) {
                    Text(coordinator.liveText.isEmpty ? "点一下画面显示状态" : coordinator.liveText)
                    if !coordinator.torchText.isEmpty { Text(coordinator.torchText) }
                    if !coordinator.motionWarning.isEmpty { Text(coordinator.motionWarning).bold().foregroundStyle(.yellow) }
                    else if !coordinator.motionBlurText.isEmpty { Text(coordinator.motionBlurText) }
                    if let err = coordinator.errorMessage { Text(err).foregroundStyle(.red) }
                }
                .font(.caption2)
                .foregroundStyle(.white)
                .padding(6)
                .background(.black.opacity(0.4), in: RoundedRectangle(cornerRadius: 6))
                Spacer()
                if let g = coordinator.guideState {
                    VStack(spacing: 2) {
                        CoverageDialView(state: g).frame(width: 104, height: 104)
                        Text(g.located ? g.brief : (g.step == 1 ? "第 1 步：正上方找板" : "正在找桨"))
                            .font(.caption2).bold()
                            .foregroundStyle(g.qualifies ? .green : .yellow)
                            .lineLimit(1).minimumScaleFactor(0.7)
                            .frame(width: 104)
                    }
                    .padding(5)
                    .background(.black.opacity(0.45), in: RoundedRectangle(cornerRadius: 8))
                    .allowsHitTesting(false)
                }
            }
            Spacer()
            HStack(alignment: .bottom) {
                if let g = coordinator.guideState, stepHintVisible(g) {
                    stepHintBox(g).frame(maxWidth: 440, alignment: .leading)
                }
                Spacer()
                stopButton.controlSize(.small)
            }
        }
    }

    /// 板模式：第 1、2 步，刚由中线法定下、提示“已定位”的几秒，第 4 步（测厚度），以及第 3 步里这一帧不计入的时候
    /// （2026-11-20：连上 Mac、卡片收起以后，第 3 步原来看不到不计入的原因，例如标记板位姿不合格）。
    private func stepHintVisible(_ g: CaptureGuide.State) -> Bool {
        guard let s = g.step else { return false }
        return s != 3 || g.hint == BoardGuide.settledHint || (g.located && !g.qualifies)
    }

    /// 提示框的字色：第 3、4 步这一帧计入时绿色，不计入（警告）时黄色；第 1、2 步黄色（2026-11-20 前只按步骤号定，警告也显示成绿色）。
    private func stepHintColor(_ g: CaptureGuide.State) -> Color {
        (g.step ?? 0) >= 3 && g.qualifies ? .green : .yellow
    }

    private func stepHintBox(_ g: CaptureGuide.State) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            if let s = g.step { Text(GuideStatus.stepTitle(s)).font(.caption2).foregroundStyle(.white.opacity(0.85)) }
            Text(g.hint).font(.caption).bold().foregroundStyle(stepHintColor(g))
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(6)
        .background(.black.opacity(0.5), in: RoundedRectangle(cornerRadius: 6))
        .allowsHitTesting(false)
    }

    // MARK: 竖屏

    private var topPanel: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack {
                Text(modelText).bold()
                Spacer()
                Text(coordinator.route.displayName)
            }
            HStack {
                Text("帧数 \(coordinator.frameCount)")
                Text("时长 \(coordinator.elapsedText)")
                Text("已写 \(SessionStore.formatBytes(coordinator.bytesWritten))")
            }
            Text(coordinator.distanceHint)
            if coordinator.route == .front {
                Text(String(format: "有效深度像素 %.0f%%", coordinator.validRatio * 100))
            }
            if !coordinator.depthSizeText.isEmpty {
                Text(coordinator.depthSizeText).font(.caption2)
            }
            Text(streamText).font(.caption)
            if !coordinator.motionWarning.isEmpty {
                Text(coordinator.motionWarning).font(.callout).bold().foregroundStyle(.yellow)
            } else if !coordinator.motionBlurText.isEmpty {
                Text(coordinator.motionBlurText).font(.caption)
            }
            if !coordinator.rawText.isEmpty {
                Text(coordinator.rawText).font(.caption)
            }
            if !coordinator.torchText.isEmpty {
                Text(coordinator.torchText).font(.caption)
            }
            if !coordinator.liveText.isEmpty {
                Text(coordinator.liveText).font(.caption)
            }
            if !coordinator.sourceStatus.isEmpty {
                Text(coordinator.sourceStatus).font(.caption)
            }
            if let err = coordinator.errorMessage {
                Text(err).font(.caption).foregroundStyle(.red)
            }
        }
        .font(.footnote)
        .foregroundStyle(.white)
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
    }

    private var bottomPanel: some View {
        VStack(spacing: 10) {
            if let g = coordinator.guideState {
                // 桌面模式：实时角度提示代替手动换圈。
                HStack(alignment: .center, spacing: 12) {
                    CoverageDialView(state: g)
                        .frame(width: 112, height: 112)
                    guideText(g)
                    Spacer(minLength: 0)
                }
                Text(adviceText(g))
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.85))
            } else {
                HStack {
                    Text("建议路径：\(coordinator.lapText)")
                        .foregroundStyle(.white)
                    Spacer()
                    lapButton
                }
                Text(standAdvice)
                    .font(.caption)
                    .foregroundStyle(.white.opacity(0.85))
            }
            if coordinator.canLockCamera { lockButton(compact: false) }
            stopButton
        }
        .padding(10)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: 横屏

    /// 状态压成两行：第一行是型号、路别与计数，第二行警告排在最前。
    private var topStrip: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 12) {
                Text(modelText).bold()
                Text(coordinator.route.displayName)
                Text("帧数 \(coordinator.frameCount)")
                Text("时长 \(coordinator.elapsedText)")
                Text("已写 \(SessionStore.formatBytes(coordinator.bytesWritten))")
                Text(coordinator.distanceHint)
                Spacer(minLength: 0)
            }
            HStack(spacing: 12) {
                if !coordinator.motionWarning.isEmpty {
                    Text(coordinator.motionWarning).bold().foregroundStyle(.yellow)
                } else if !coordinator.motionBlurText.isEmpty {
                    Text(coordinator.motionBlurText)
                }
                if let err = coordinator.errorMessage {
                    Text(err).foregroundStyle(.red)
                }
                if !coordinator.sourceStatus.isEmpty { Text(coordinator.sourceStatus) }
                if !coordinator.rawText.isEmpty { Text(coordinator.rawText) }
                if !coordinator.torchText.isEmpty { Text(coordinator.torchText) }
                if !coordinator.liveText.isEmpty { Text(coordinator.liveText) }
                Text(streamText)
                Spacer(minLength: 0)
            }
            .font(.caption2)
        }
        .font(.caption)
        .lineLimit(1)
        .minimumScaleFactor(0.7)
        .foregroundStyle(.white)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
    }

    /// 覆盖图、提示和按钮排成一行。
    private var bottomStrip: some View {
        HStack(alignment: .center, spacing: 12) {
            if let g = coordinator.guideState {
                CoverageDialView(state: g)
                    .frame(width: 92, height: 92)
                guideText(g)
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    Text("建议路径：\(coordinator.lapText)")
                        .foregroundStyle(.white)
                    Text(standAdvice)
                        .font(.caption)
                        .foregroundStyle(.white.opacity(0.85))
                }
                lapButton
            }
            Spacer(minLength: 8)
            VStack(spacing: 6) {
                if coordinator.canLockCamera { lockButton(compact: true) }
                stopButton
            }
            .fixedSize()
        }
        .padding(8)
        .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 10))
    }

    // MARK: 两种排法共用的部件

    private var modelText: String { coordinator.meta.prop_model.isEmpty ? "未填型号" : coordinator.meta.prop_model }

    private var streamText: String {
        "流：\(coordinator.streamState.text)" + (coordinator.droppedFrames > 0 ? "，已丢 \(coordinator.droppedFrames) 帧（写盘不丢）" : "")
    }

    private var standAdvice: String { "每圈绕桨一周约半分钟，距离 25–30 cm，整支桨留在画面里。前置路看 Mac 端画面取景。" }

    /// 提示下面的一行说明。板模式按步骤写。
    private func adviceText(_ g: CaptureGuide.State) -> String {
        switch g.step {
        case 1:
            return "手机横着拿，从桨的正上方约 40 到 50 cm 对着 iPad，整块板的四条边都要在画面里。橙色细线是程序认出的标记板，青色细线是程序找到的桨。"
        case 2:
            return "框先按 LiDAR 量的高度画。蹲低，站到桨的正前方（与桨垂直，对着一片桨叶的中段，自己这一侧就行），手机只比桨略高（仰角约 5° 到 15°，16° 以上量的不算数），离桨约 30 到 40 cm，拿稳 2 秒；不用到桨的一端，也不用绕到对面。青色竖线是程序找到的桨的上沿和下沿。"
        case 4:
            return "测厚度：走到桨的侧面，与桨垂直，整支桨留在画面里。手机从仰角约 \(Int(ThicknessGrid.elMin))°（比桨略高）慢慢抬到约 \(Int(ThicknessGrid.elMax))°，再慢慢放低，来回几次，竖向抬过才算，横着绕过不算；桨的两侧都要。覆盖图外圈的青色弧就是这组格子。"
        default:
            return "建议横着拿手机，让桨顺着画面长边：竖着拿时整支桨要退得很远才放得下。每圈约半分钟，由高到低，整支桨留在框线里。"
        }
    }

    private func guideText(_ g: CaptureGuide.State) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if let s = g.step {
                Text(GuideStatus.stepTitle(s)).font(.caption).foregroundStyle(.white.opacity(0.85))
            }
            Text(g.hint)
                .font(.callout).bold()
                .foregroundStyle(g.located && g.qualifies ? .white : .yellow)
            if g.located {
                Text(g.summary).font(.caption)
                Text("绿色已够，灰色还缺；外圈青色弧是测厚度的格子。黄点是手机现在的位置，图上左边就是你的左手边。")
                    .font(.caption2).foregroundStyle(.white.opacity(0.8))
            }
        }
        .foregroundStyle(.white)
    }

    private var lapButton: some View {
        Button(coordinator.lap.nextButtonTitle) {
            coordinator.advanceLap()
        }
        .buttonStyle(.bordered)
        .tint(.white)
    }

    private func lockButton(compact: Bool) -> some View {
        // 闪光灯试验开着时锁定后不能放开（2026-10-03）
        let locked = coordinator.lockHeldByTorch ? (compact ? "已锁定（闪光灯试验中）" : "已锁定曝光（闪光灯试验中不能放开）")
            : (compact ? "已锁定（点按放开）" : "已锁定曝光（点按放开）")
        let open = compact ? "锁定曝光" : "画面清楚后点此锁定曝光与白平衡"
        return Button(coordinator.cameraLocked ? locked : open) {
            coordinator.toggleCameraLock()
        }
        .buttonStyle(.bordered)
        .tint(coordinator.cameraLocked ? .green : .white)
        .disabled(coordinator.lockHeldByTorch)
    }

    private var stopButton: some View {
        Button("结束采集") {
            coordinator.stop()
        }
        .buttonStyle(.borderedProminent)
        .tint(.red)
        .accessibilityIdentifier("capture.stop")
        .disabled(coordinator.isFinishing)
    }
}

/// 模拟器里检查排版用。模拟器没有相机，走不到真实的采集，所以用启动参数放开：
/// -PropScanLayoutCheck 放开“开始采集”，并在采集画面填入一份演示用的覆盖状态；-PropScanForceLandscape 把界面转成横屏；
/// -PropScanMinimalOverlay 收起两张卡片，只留相机画面上的小窗（真机上是连上 Mac 之后的样子）。
/// 真机构建里这几项恒为 false，演示状态不存在。
enum LayoutCheck {
    #if targetEnvironment(simulator)
    static let enabled = ProcessInfo.processInfo.arguments.contains("-PropScanLayoutCheck")
    static let landscape = ProcessInfo.processInfo.arguments.contains("-PropScanForceLandscape")
    static let minimal = ProcessInfo.processInfo.arguments.contains("-PropScanMinimalOverlay")

    static func demoState() -> CaptureGuide.State {
        var grid = CoverageGrid()
        for _ in 0..<3 {
            for az in stride(from: Float(5), to: 360, by: 10) { grid.add(az: az, el: 70) }
            for az in stride(from: Float(5), to: 250, by: 5) { grid.add(az: az, el: 45) }
            for az in stride(from: Float(95), to: 185, by: 5) { grid.add(az: az, el: 25) }
        }
        grid.add(az: 190, el: 25)                                  // 手机所在的这一格只计入了 1 个位置
        grid.add(az: 200, el: 25); grid.add(az: 201, el: 25)
        let view = ViewAssessment(az: 190, el: 27, distance: 0.33, wholePropInFrame: true, tooFar: false, tooLow: false, blurOK: true)
        var st = GuideStatus()
        st.located = true
        st.hint = GuideLogic.hint(grid: grid, view: view)
        st.brief = GuideLogic.brief(grid: grid, view: view)
        st.summary = grid.summaryText
        st.counts = grid.counts
        st.az = view.az; st.el = view.el
        st.qualifies = true
        return st
    }
    #else
    static let enabled = false
    static let landscape = false
    static let minimal = false
    #endif
}
