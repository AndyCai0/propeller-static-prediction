import SwiftUI
import PropScanCore

/// I1 会话管理：桨型号、路别、桨的摆放（垫不垫高）、标记板（iPad 或不用）、备注；机型、系统版本、时间自动写入 meta.json，不在这里显示。
/// 2026-10-03 Andy 定：去掉“摆放方式”一项（早期专用支架方案已停用，没有纸质标记板就不给这个选项），新会话一律 setup = tabletop；
/// 改为“桨的摆放：不垫高 / 用细长物体垫高”（meta.json 的 support）和“标记板：iPad 显示 / 不用”（pose_source）。
/// 起因：同日反面采集时 Andy 看到“支架加标记板”里的“标记板”选了它，手机整场不找桨。
/// 选 iPad 标记板时 meta.json 的 pose_source 写 "board"、board 写 iPad 板的规格。
/// 桨面处理一项已去掉（Andy 2026-09-21：正常采集不处理桨面），meta.json 的 surface_prep 一律写 none；做过处理时写在备注里。
/// 用标记板时型号必须读得出直径，否则“开始采集”不可按（2026-09-23：第一次带板的真机试采没填型号；
/// 手机端板模式找桨的框按标称半径画，Mac 端的站位与 c/R 也按标称直径算）。
struct NewSessionView: View {
    @EnvironmentObject var settings: AppSettings
    /// 型号记住上一次填的：实时找桨要靠型号里的直径知道桨有多长，没填时容易只认出半支（2026-09-21 两次真机采集都漏填了）。
    @AppStorage("lastPropModel") private var propModel = ""
    @State private var route: CaptureRoute = .rear
    /// 新会话一律平放桌面（含垫高）。
    private let setup: CaptureSetup = .tabletop
    @State private var support: PropSupport = .table
    @State private var notes = ""
    @State private var coordinator: CaptureCoordinator?
    /// 闪光灯试验（2026-09-28）：每次新建会话默认关，不记住上次的选择。
    @State private var torchStrobe = false
    /// 闪光灯方式（2026-10-03，Andy 定）：默认按位置触发；固定周期交替只作诊断。不记住上次的选择。
    @State private var torchMode = TorchStrobeSpec.modePose

    var body: some View {
        Form {
            Section {
                TextField("桨型号（如 APC 10x4.7SF）", text: $propModel)
                Picker("路别", selection: $route) {
                    ForEach(CaptureRoute.allCases) { r in Text(r.displayName).tag(r) }
                }
                Picker("桨的摆放", selection: $support) {
                    ForEach(PropSupport.allCases) { v in Text(v.displayName).tag(v) }
                }
                Picker("标记板", selection: $settings.tabletopBoard) {
                    Text("iPad 显示的标记板").tag(true)
                    Text("不用标记板").tag(false)
                }
                TextField("备注", text: $notes, axis: .vertical)
                    .lineLimit(1...3)
            }
            Section {
                if support == .slender {
                    Text("垫高：把笔帽、瓶子等细长物体立在板中央，桨毂架在上面，两片桨叶悬空。高度由程序自己量，不用量尺；放好后从桌面高度看一眼两边叶尖是否等高，采集中不能碰。支撑物在画面里占的区域按看不到处理。")
                        .font(.caption)
                } else {
                    Text("不垫高：桨直接平放在桌面或 iPad 板上。翻面放不稳时改选“用细长物体垫高”。")
                        .font(.caption)
                }
                Text("用后置路。桨周围一个半径之内不放别的东西；最好放在桌角，能绕着走大半圈。填上型号（含直径，如 APC 11x5），Mac 端要用直径。正面、反面各采一个会话。")
                    .font(.caption)
            }
            Section {
                if settings.tabletopBoard {
                    Text("iPad 平放在桨下面，打开 PropScan 显示标记板（8×6 个 22 mm 标记，含白边 230×174 mm），桨或垫桨的东西放在板中央，四周的标记要露出来；采集中 iPad、桨和支撑物都不能动。手机端按板的位置找桨（框的中心取板中心），所以桨一定要放在板中央，型号必须填。Mac 端会按 meta.json 自动改用标记板位姿。")
                        .font(.caption)
                } else {
                    Text("不用标记板时手机按颜色找桨，桌面要有颜色、与桨明显不同；Mac 端用 ARKit 位姿，精度不如标记板。")
                        .font(.caption)
                }
            }
            if route == .rear {
                Section {
                    Toggle("闪光灯试验（光度立体）", isOn: $torchStrobe)
                    if torchStrobe {
                        Picker("开灯方式", selection: $torchMode) {
                            Text("按位置触发").tag(TorchStrobeSpec.modePose)
                            Text("固定周期（诊断）").tag(TorchStrobeSpec.modePeriodic)
                        }
                        .pickerStyle(.segmented)
                        if torchMode == TorchStrobeSpec.modePose {
                            Stepper("每次开 \(settings.torchBurstFrames) 帧", value: $settings.torchBurstFrames,
                                    in: TorchStrobeSpec.burstRange)
                            Stepper("预计延迟 \(settings.torchDelayFrames) 帧", value: $settings.torchDelayFrames,
                                    in: TorchStrobeSpec.delayRange)
                        } else {
                            Picker("每几帧切换一次", selection: $settings.torchPeriod) {
                                ForEach(TorchStrobeSpec.allowedPeriods, id: \.self) { p in Text("\(p) 帧").tag(p) }
                            }
                            .pickerStyle(.segmented)
                        }
                        VStack(alignment: .leading) {
                            Text(String(format: "闪光灯亮度 %.1f", settings.torchLevel))
                            Slider(value: $settings.torchLevel, in: 0.1...1.0, step: 0.1)
                        }
                        if torchMode == TorchStrobeSpec.modePose {
                            Text("采集开始、追踪正常约 2 秒后自动锁定曝光与白平衡（之后不能放开；对焦保持自动），请先让整支桨在画面里、画面清楚。之后闪光灯平时不亮：手机到了覆盖图低、中、高三圈里还缺明暗帧的方位（低圈、中圈每 30° 一格，高圈每 45° 一格，共 32 格），整支桨在画面里、手机拿稳约 0.2 秒，就亮几帧再灭；桨上亮度上升不够的一次不算数，同一格最多试 3 次。所以绕圈时在每个方位停一下。每绕完一圈，把手机转 180° 再绕下一圈，让闪光灯换到镜头的另一侧；低圈离桨约 25 cm，整支桨刚好在画面里。“预计延迟”只用来估计这一格记到没有，真机测出实际延迟后再改。Mac 端用 torch_check.py 检查。")
                                .font(.caption)
                        } else {
                            Text("诊断用：采集开始、追踪正常约 2 秒后，闪光灯先连续亮约 1/3 秒、灭约 1/3 秒（作标记），之后按帧交替开关（例如每 2 帧：开 2 帧、关 2 帧），同时自动锁定曝光与白平衡（对焦保持自动）。明暗一直在变，可能影响 ARKit 追踪和找板。Mac 端用 torch_check.py 检查。")
                                .font(.caption)
                        }
                    }
                }
            }
            if boardNeedsModel {
                Section {
                    Text("用标记板时必须填型号（含直径），手机端和 Mac 端都要用直径。型号里要有“11x5”这样的写法。")
                        .font(.caption).foregroundStyle(.red)
                }
            } else if GuideLogic.nominalRadius(fromModel: propModel) == nil {
                Section {
                    Text("型号里读不出直径（要有“11x5”这样的写法）。不填也能采，但找桨时不知道桨有多长，定位会更慢、更容易出错。")
                        .font(.caption).foregroundStyle(.orange)
                }
            }
            if let msg = availabilityMessage {
                Section {
                    Text(msg).foregroundStyle(.red)
                }
            }
            Section {
                Button("开始采集") {
                    let poseSource: PoseSource? = settings.tabletopBoard ? .board : nil
                    let strobe: TorchStrobeSpec? = (route == .rear && torchStrobe)
                        ? TorchStrobeSpec(mode: torchMode, period_frames: settings.torchPeriod, level: settings.torchLevel,
                                          burst_frames: settings.torchBurstFrames, assumed_delay_frames: settings.torchDelayFrames) : nil
                    let meta = SessionMeta.make(propModel: propModel.trimmingCharacters(in: .whitespaces),
                                                route: route, notes: notes, surfacePrep: .none, setup: setup,
                                                poseSource: poseSource, support: support, torchStrobe: strobe)
                    // 用 item 方式弹出：isPresented 方式会在同一事件里读到尚为 nil 的 coordinator，弹出空白页。
                    coordinator = CaptureCoordinator(meta: meta, route: route, settings: settings.snapshot)
                }
                .disabled((availabilityMessage != nil && !LayoutCheck.enabled) || boardNeedsModel)
                if boardNeedsModel {
                    Text("用标记板时必须填型号（含直径），手机端和 Mac 端都要用直径")
                        .font(.caption).foregroundStyle(.red)
                }
            }
        }
        .navigationTitle("新建会话")
        .fullScreenCover(item: $coordinator) { c in
            CaptureView(coordinator: c)
        }
    }

    /// 选了 iPad 标记板，但型号里读不出标称直径。
    private var boardNeedsModel: Bool {
        settings.tabletopBoard && GuideLogic.nominalRadius(fromModel: propModel) == nil
    }

    private var availabilityMessage: String? {
        switch route {
        case .rear: return RearARSource.availability().message
        case .front:
            switch settings.frontMode {
            case .arkit: return FrontARSource.availability().message
            case .avfoundation: return FrontAVSource.availability().message
            }
        }
    }
}
