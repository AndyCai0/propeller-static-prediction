import SwiftUI
import UIKit
import PropScanCore

/// iPad 当标记板显示端（2026-09-23）。iPad 平放在桨下面，这个界面按物理尺寸全屏显示 ArUco 标记板，
/// iPhone 绕拍时 Mac 端流水线按板解出每帧的相机位姿。板的规格来自 App 包里的 board_ipad.json
/// （即 fixture/ipad13/board_ipad.json，流水线按同一份文件解位姿）。
///
/// - 板外的屏幕区域用 board_ipad.json 的 display.background_rgb（2026-09-23 起为黑；文件里没有这个键时中灰 128），
///   板居中，按“每 pt 多少毫米”换算尺寸；板放不进屏幕时红字提示，不自动缩小。
///   改黑的原因：9-23 第一次带板的真机试采里，灰色的桨放在中灰底上分不出来；黑底与灰色桨的对比最强，也不发光。
/// - 每 pt 毫米数默认按机型表：25.4 / ppi × 屏幕原生缩放（iPad 为 264 ppi、缩放 2 时是 0.19242）；可在面板里改，存 UserDefaults。
/// - 屏幕常亮；亮度默认 0.7，可调；离开界面或切到后台时恢复原亮度。
/// - 轻点屏幕弹出面板，再点或 4 秒没有操作后收起。面板分在板上方和下方的板外区域，不盖住板。
/// - 面板里的“锁定”让界面不响应轻点（桨、瓶盖、手碰到屏幕不会弹面板），左上角变成锁，长按 2 秒解锁。
/// - 面板里的“银行卡核对”换成一页白底的核对图：ISO/IEC 7810 ID-1 银行卡外形（85.60 × 53.98 mm）加 ±0.5% 红框和 200 mm 刻度，
///   用手边的卡代替尺子核对屏幕比例尺（卡的公差约 0.15%，尺子读数约 1%）。轻点返回。
struct BoardDisplayView: View {
    /// 左上角按钮：iPad 上进采集主界面，iPhone 上回主界面。
    let onExit: () -> Void

    /// 0 表示没有手动改过，用机型默认值。
    @AppStorage("boardDisplayMMPerPoint") private var storedMMPerPoint: Double = 0
    @AppStorage("boardDisplayBrightness") private var brightness: Double = 0.7
    @Environment(\.scenePhase) private var scenePhase
    @State private var panelShown = false
    @State private var hideTask: Task<Void, Never>?
    @State private var originalBrightness: CGFloat?
    @State private var measuredMM: Double?
    @State private var showCardCheck = false       // 银行卡尺寸核对页
    @State private var locked = false              // 锁定：不响应触控（桨或手碰到屏幕不会弹面板）
    @State private var lockHint = false
    @FocusState private var editing: Bool

    private static let validRange = 0.01...1.0
    private static let defaultGrey = Color(red: 128.0 / 255, green: 128.0 / 255, blue: 128.0 / 255)
    private static let density = DeviceInfo.screenDensity(identifier: DeviceInfo.modelIdentifierForDisplay)

    /// App 包里的板，只读一次。
    private static let bundled: Result<DisplayBoardSpec, Error> = {
        guard let url = Bundle.main.url(forResource: "board_ipad", withExtension: "json") else {
            return .failure(CocoaError(.fileNoSuchFile))
        }
        return Result { try DisplayBoardSpec.load(from: url) }
    }()

    private var isPad: Bool { UIDevice.current.userInterfaceIdiom == .pad }

    private var screen: UIScreen? {
        UIApplication.shared.connectedScenes.compactMap { ($0 as? UIWindowScene)?.screen }.first
    }

    /// 屏幕原生缩放（每 pt 多少物理像素）。iPad Pro 13 英寸在默认显示缩放下是 2。
    private var nativeScale: Double { Double(screen?.nativeScale ?? 2) }

    /// 机型默认的每 pt 毫米数。
    private var defaultMMPerPoint: Double { 25.4 / Self.density.ppi * nativeScale }

    private var userSet: Bool { Self.validRange.contains(storedMMPerPoint) }

    private var mmPerPoint: Double { userSet ? storedMMPerPoint : defaultMMPerPoint }

    /// 板外屏幕区域的颜色：按 board_ipad.json 的 display.background_rgb；读不到文件时中灰。
    private static var background: Color {
        guard case .success(let board) = bundled else { return defaultGrey }
        let c = board.display.backgroundRGB
        return Color(red: c.r, green: c.g, blue: c.b)
    }

    var body: some View {
        GeometryReader { geo in
            ZStack {
                Self.background
                    .contentShape(Rectangle())
                    .onTapGesture { backgroundTapped() }
                switch Self.bundled {
                case .success(let board):
                    if showCardCheck {
                        CardCheckView(mm: mmPerPoint, source: userSet ? "手动设定" : "机型默认",
                                      onDone: { showCardCheck = false; showPanel() })
                    } else {
                        boardLayer(board, screenSize: geo.size)
                    }
                case .failure(let error):
                    warningBox("App 包里读不到 board_ipad.json：\(error.localizedDescription)")
                        .position(x: geo.size.width / 2, y: geo.size.height / 2)
                }
                // iPhone 屏幕圆角大，按钮往里放一些。锁定后这个位置换成锁的图标，长按 2 秒解锁。
                if locked {
                    lockBadge
                        .position(x: isPad ? 30 : 50, y: isPad ? 30 : 50)
                    if lockHint {
                        Text("已锁定：轻点不再弹出面板。长按左上角的锁 2 秒解锁。采集时更稳的做法是系统的“引导式访问”（连按三次顶部按钮），它能让整块屏幕完全不响应触控。")
                            .font(.footnote).foregroundStyle(.white)
                            .padding(8).background(Color.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 6))
                            .frame(maxWidth: 700)
                            .position(x: geo.size.width / 2, y: geo.size.height - 28)
                            .allowsHitTesting(false)
                    }
                } else {
                    exitButton
                        .position(x: isPad ? 30 : 50, y: isPad ? 30 : 50)
                }
            }
        }
        .ignoresSafeArea()
        .statusBarHidden(true)
        .persistentSystemOverlays(.hidden)
        .onAppear {
            UIApplication.shared.isIdleTimerDisabled = true
            applyBrightness()
            showPanel()
        }
        .onDisappear {
            hideTask?.cancel()
            UIApplication.shared.isIdleTimerDisabled = false
            restoreBrightness()
        }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { applyBrightness() } else { restoreBrightness() }
        }
        .onChange(of: brightness) { _, _ in
            screen?.brightness = CGFloat(brightness)
            scheduleHide()
        }
        .onChange(of: editing) { _, _ in scheduleHide() }
    }

    // MARK: 板与面板

    @ViewBuilder
    private func boardLayer(_ board: DisplayBoardSpec, screenSize: CGSize) -> some View {
        let mm = mmPerPoint
        let bsize = BoardDrawing.boardSize(board, mmPerUnit: mm)
        let fits = bsize.width <= screenSize.width + 0.5 && bsize.height <= screenSize.height + 0.5
        let topH = max(0, (screenSize.height - bsize.height) / 2)
        BoardCanvas(board: board, mmPerPoint: mm)
            .allowsHitTesting(false)
            .position(x: screenSize.width / 2, y: screenSize.height / 2)
        if panelShown {
            // 面板放在板上方与下方的板外区域；这块区域不到 60 pt 时（板放不下或每 pt 毫米数填错）按 60 pt 放，会压到板的边上。
            let stripH = max(topH, 60)
            // 左右各让出 60 pt：左上角是进采集主界面的按钮。
            controlsPanel
                .frame(width: max(0, screenSize.width - 120), height: stripH)
                .position(x: screenSize.width / 2, y: stripH / 2)
            infoPanel(board, mm: mm)
                .frame(width: screenSize.width, height: stripH)
                .position(x: screenSize.width / 2, y: screenSize.height - stripH / 2)
        } else if !Self.density.recognized && !userSet {
            Text("未识别机型，请量尺核对（轻点屏幕打开面板）")
                .font(.caption).foregroundStyle(.orange)
                .position(x: screenSize.width / 2, y: screenSize.height - max(topH, 20) / 2)
                .allowsHitTesting(false)
        }
        let problems = board.problems()
        if !fits || !problems.isEmpty {
            warningBox(problems.isEmpty ? notFitMessage(bsize, screenSize) : "board_ipad.json 有问题：" + problems.joined(separator: "；"))
                .position(x: screenSize.width / 2, y: screenSize.height / 2)
                .allowsHitTesting(false)
        }
    }

    private func notFitMessage(_ b: CGSize, _ s: CGSize) -> String {
        var msg = String(format: "板放不进屏幕：板 %.0f×%.0f pt，屏幕 %.0f×%.0f pt。", b.width, b.height, s.width, s.height)
        if s.width < s.height, b.width <= s.height + 0.5, b.height <= s.width + 0.5 {
            msg += "请把 iPad 横过来。"
        } else {
            msg += "横屏时仍放不下说明这台设备显示不了整块板，或者每 pt 毫米数填错了（轻点屏幕打开面板核对）。"
        }
        return msg + "不会自动缩小板。"
    }

    private func warningBox(_ text: String) -> some View {
        Text(text)
            .font(.headline)
            .foregroundStyle(.red)
            .multilineTextAlignment(.center)
            .padding(12)
            .background(.white, in: RoundedRectangle(cornerRadius: 8))
            .frame(maxWidth: 560)
    }

    /// 上方：每 pt 毫米数、按量得长度修正、亮度。
    private var controlsPanel: some View {
        HStack(spacing: 10) {
            Text("每 pt 毫米")
            TextField("0.19242", value: mmBinding, format: .number.precision(.fractionLength(5)))
                .keyboardType(.decimalPad)
                .focused($editing)
                .frame(width: 84)
                .fieldStyle()
            Button("恢复机型默认") { storedMMPerPoint = 0; scheduleHide() }
                .disabled(!userSet)
            Divider().frame(height: 24)
            Text("校准线量得")
            TextField("100", value: $measuredMM, format: .number.precision(.fractionLength(0...2)))
                .keyboardType(.decimalPad)
                .focused($editing)
                .frame(width: 64)
                .fieldStyle()
            Text("mm")
            Button("按量得长度修正") { applyMeasured() }
                .disabled(measuredMM == nil)
            Button("银行卡核对") { openCardCheck() }
            Button("锁定") { lock() }
            Divider().frame(height: 24)
            Image(systemName: "sun.max")
            Slider(value: $brightness, in: 0.1...1.0)
                .frame(width: 180)
            Text(String(format: "%.2f", brightness)).monospacedDigit()
        }
        .font(.footnote)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .background(Color(white: 0.93).opacity(0.95), in: RoundedRectangle(cornerRadius: 8))
        .contentShape(Rectangle())
        .simultaneousGesture(TapGesture().onEnded { scheduleHide() })
    }

    /// 下方：100 mm 校准线、板的规格、机型识别结果。
    private func infoPanel(_ board: DisplayBoardSpec, mm: Double) -> some View {
        let d = Self.density
        let model = d.recognized ? "\(d.identifier)：\(d.family)" : "\(d.identifier)：未识别机型，请量尺核对"
        let source = userSet ? "手动设定" : "机型默认"
        return VStack(spacing: 3) {
            calibrationLine(mm: mm)
            Text("100 mm 校准线：用尺量两端竖线外沿之间的距离；不是 100 mm 就把量得的长度填到上面，按“按量得长度修正”")
            Text("板 \(fmt(board.cols))×\(fmt(board.rows))，\(fmt(board.marker_mm)) mm，间距 \(fmt(board.gap_mm)) mm，\(fmt(board.display.width_mm))×\(fmt(board.display.height_mm)) mm"
                 + "｜机型 \(model)｜缩放 \(fmt(nativeScale))｜每 pt \(String(format: "%.5f", mm)) mm（\(source)）")
                .foregroundStyle(d.recognized ? Color.primary : Color.red)
        }
        .font(.caption)
        .padding(.horizontal, 12)
        .padding(.vertical, 4)
        .background(Color(white: 0.93).opacity(0.95), in: RoundedRectangle(cornerRadius: 8))
        .contentShape(Rectangle())
        .simultaneousGesture(TapGesture().onEnded { scheduleHide() })
    }

    /// 两端竖线外沿之间正好 100 mm。
    private func calibrationLine(mm: Double) -> some View {
        let total = 100 / mm
        let tick = 1.0
        return HStack(spacing: 0) {
            Rectangle().frame(width: tick, height: 14)
            Rectangle().frame(width: max(0, total - 2 * tick), height: 1.5)
            Rectangle().frame(width: tick, height: 14)
        }
        .foregroundStyle(.black)
        .frame(width: total, height: 14, alignment: .center)
    }

    private var exitButton: some View {
        Button(action: onExit) {
            Image(systemName: isPad ? "camera" : "chevron.backward")
                .font(.system(size: 17, weight: .regular))
                .foregroundStyle(Color(white: 0.75))
                .frame(width: 40, height: 40)
                .contentShape(Rectangle())
        }
        .accessibilityLabel(isPad ? "进采集主界面" : "返回主界面")
    }

    /// 锁定时左上角的锁：长按 2 秒解锁。
    private var lockBadge: some View {
        Image(systemName: "lock.fill")
            .font(.system(size: 17, weight: .regular))
            .foregroundStyle(Color(white: 0.6))
            .frame(width: 40, height: 40)
            .contentShape(Rectangle())
            .onLongPressGesture(minimumDuration: 2) { unlock() }
            .accessibilityLabel("长按 2 秒解锁")
    }

    // MARK: 操作

    private var mmBinding: Binding<Double> {
        Binding(get: { mmPerPoint },
                set: { v in if Self.validRange.contains(v) { storedMMPerPoint = v }; scheduleHide() })
    }

    /// 校准线量得 L mm 时，新的每 pt 毫米数 = 旧值 × L / 100。
    private func applyMeasured() {
        guard let l = measuredMM, l > 0 else { return }
        let v = mmPerPoint * l / 100
        if Self.validRange.contains(v) { storedMMPerPoint = v }
        measuredMM = nil
        editing = false
        scheduleHide()
    }

    /// 锁定：收起面板，之后轻点屏幕不再弹面板、左上角按钮换成锁；桨、瓶盖或手碰到屏幕都不会改变显示。
    /// 解锁只有一种方式：长按左上角的锁 2 秒。系统的“引导式访问”能让屏幕完全不响应触控，比这更稳，README §3.3 有说明。
    private func lock() {
        hideTask?.cancel()
        editing = false
        panelShown = false
        locked = true
        lockHint = true
        Task { @MainActor in
            try? await Task.sleep(for: .seconds(6))
            lockHint = false
        }
    }

    private func unlock() {
        locked = false
        lockHint = false
        showPanel()
    }

    /// 打开银行卡尺寸核对页：收起面板，换掉板。
    private func openCardCheck() {
        hideTask?.cancel()
        editing = false
        panelShown = false
        showCardCheck = true
    }

    private func backgroundTapped() {
        if locked { return }
        if editing { editing = false; return }
        if panelShown {
            hideTask?.cancel()
            withAnimation(.easeOut(duration: 0.15)) { panelShown = false }
        } else {
            showPanel()
        }
    }

    private func showPanel() {
        withAnimation(.easeOut(duration: 0.15)) { panelShown = true }
        scheduleHide()
    }

    /// 4 秒没有操作就收起；正在输入时不收。
    private func scheduleHide() {
        hideTask?.cancel()
        hideTask = Task { @MainActor in
            try? await Task.sleep(for: .seconds(4))
            guard !Task.isCancelled else { return }
            if editing { scheduleHide(); return }
            withAnimation(.easeOut(duration: 0.15)) { panelShown = false }
        }
    }

    private func applyBrightness() {
        guard let s = screen else { return }
        if originalBrightness == nil { originalBrightness = s.brightness }
        s.brightness = CGFloat(brightness)
    }

    private func restoreBrightness() {
        guard let s = screen, let b = originalBrightness else { return }
        s.brightness = b
        originalBrightness = nil
    }

    private func fmt(_ v: Double) -> String { String(format: "%g", v) }
    private func fmt(_ v: Int) -> String { "\(v)" }
}

/// 尺寸核对页：用一张银行卡代替尺子核对屏幕比例尺。
/// ISO/IEC 7810 ID-1 卡片 85.60 × 53.98 mm，公差约 ±0.13 mm（0.15%），比普通尺子读数（约 0.5 到 1 mm）准得多。
/// 黑框是卡片的标称外形，两条红框是 ±0.5%；卡边落在两条红框之间说明比例尺误差不超过 0.5%。
/// 下方另有 200 mm 刻度，给尺子用（量 200 mm 比量 100 mm 的相对误差小一半）。轻点任意处返回。
private struct CardCheckView: View {
    let mm: Double              // 每 pt 多少毫米
    let source: String
    let onDone: () -> Void

    private static let cardW = 85.60, cardH = 53.98, cardR = 3.18

    var body: some View {
        GeometryReader { geo in
            let w = Self.cardW / mm, h = Self.cardH / mm
            let cx = geo.size.width / 2, cy = geo.size.height / 2 - 30
            ZStack {
                Color.white
                    .contentShape(Rectangle())
                    .onTapGesture(perform: onDone)
                ForEach([0.995, 1.0, 1.005], id: \.self) { k in
                    RoundedRectangle(cornerRadius: Self.cardR / mm * k)
                        .stroke(k == 1.0 ? Color.black : Color.red.opacity(0.7), lineWidth: k == 1.0 ? 1 : 0.5)
                        .frame(width: w * k, height: h * k)
                        .position(x: cx, y: cy)
                }
                Text("银行卡放进黑框")
                    .font(.caption).foregroundStyle(Color(white: 0.6))
                    .position(x: cx, y: cy)
                ruler
                    .position(x: cx, y: cy + h / 2 + 60)
                VStack(spacing: 4) {
                    Text("尺寸核对：把一张银行卡（ISO/IEC 7810 ID-1，85.60 × 53.98 mm，公差约 ±0.13 mm）平放进黑框，四边应与黑线重合。")
                    Text("红线是 ±0.5%：卡边落在两条红线之间，说明屏幕比例尺误差不超过 0.5%，不用改。卡明显比黑框大，说明每 pt 毫米数偏大，按比例改小；反之改大。")
                    Text(String(format: "当前每 pt %.5f mm（%@）。下方是 200 mm 刻度，给尺子用。轻点任意处返回。", mm, source))
                }
                .font(.footnote)
                .multilineTextAlignment(.center)
                .frame(maxWidth: 700)
                .position(x: cx, y: 60)
            }
        }
        .allowsHitTesting(true)
    }

    /// 200 mm 刻度：每 10 mm 一格，每 50 mm 标数字；刻度线 1 pt 宽，中心线在准确位置。
    private var ruler: some View {
        let total = 200 / mm
        let pad = 16.0
        return Canvas { ctx, size in
            let x0 = pad, y = 22.0
            var path = Path()
            path.addRect(CGRect(x: x0, y: y, width: total, height: 1))
            for i in 0...20 {
                let x = x0 + Double(i) * 10 / mm
                let tick: Double = i % 5 == 0 ? 16 : 8
                path.addRect(CGRect(x: x - 0.5, y: y - tick, width: 1, height: tick))
            }
            ctx.fill(path, with: .color(.black))
            for i in stride(from: 0, through: 20, by: 5) {
                ctx.draw(Text("\(i * 10)").font(.caption2).foregroundStyle(.black),
                         at: CGPoint(x: x0 + Double(i) * 10 / mm, y: y + 10))
            }
        }
        .frame(width: total + 2 * pad, height: 44)
    }
}

private extension View {
    func fieldStyle() -> some View {
        self.multilineTextAlignment(.trailing)
            .padding(.horizontal, 6)
            .padding(.vertical, 3)
            .background(.white, in: RoundedRectangle(cornerRadius: 5))
    }
}
