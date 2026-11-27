# PropScan（iPhone 采集端 + Mac 接收重建端 + 共用框架）

一个 Xcode 工程 `PropScan.xcodeproj`，三个目标：

| 目标 | 类型 | 平台 | 内容 |
|---|---|---|---|
| `PropScanCore` | framework | iOS 26、macOS 15 | 两端共用的数据格式与文件读写，只依赖 Foundation 与 CoreGraphics；另有 `Recon/` 重解的 Swift 版，用 Metal（§2） |
| `PropScan` | application | iOS 26（iPhone、iPad） | iPhone 采集端，FEATURES §1 的 I1–I8（§3）；2026-09-23 起同一个 App 装在 iPad 上，启动直接显示桌面用的标记板（§3.3、§3.5） |
| `PropScanMac` | application | macOS 15 | Mac 接收与重建端，FEATURES §2 的 M1–M6，调用 Python 流水线（§4） |

功能清单与数据格式：`notes/workflow_lab/2026-09-13_iphone_geometry_validation/FEATURES.md`（§3 数据格式是两端契约）。
第二版（2026-09-21，图片与深度结合、原始记录）的设计、遇到的问题与合成数据结果：`notes/workflow_lab/2026-09-21_propscan_image_depth/DESIGN.md`。第二版新增的代码都没有在真机上运行过。
目标设备：iPhone 17 Pro Max（iOS 26）与 Andy 的 Mac（macOS 15）。工具链：Xcode 27 beta，xcodegen 2.45。Swift 部分的第三方依赖只有 OpenCV 4.11.0（2026-09-25 起，自编静态库，见下）。

## 1. 目录与构建

```
app/PropScan/
  project.yml          xcodegen 工程定义（唯一来源；改了要重新 generate）
  PropScan.xcodeproj   生成物
  Core/Sources/        PropScanCore 源码
  Core/Tests/          流帧格式往返自测（swiftc 脚本，见 §2.3）
  iOS/Sources/         PropScan 源码；iOS/Assets.xcassets；iOS/Info.plist（生成物）
  Mac/Sources/         PropScanMac 源码；Mac/Info.plist（生成物）
  pipeline/            Python 重建流水线（§4）；.venv 不入库
  tools/objcap/        调用 Apple Object Capture 的命令行工具（照片方法对照，§4.8）
  fixture/             ArUco 板与支架（§5）
  build/               Mac 端 xcodebuild 的 DerivedData（不入库）
```

OpenCV：`vendor/`（不入库）放自编的 OpenCV 4.11.0 静态库，新检出的仓库先运行一次 `zsh tools/build_opencv.sh`（下载官方源码包并核对 SHA-256，编三个平台约 4 分钟），否则两个 App 编不过。

生成工程与编译（`xcodebuild-local` 指本机对 `xcodebuild` 的一层封装，`generic`、`mac`、`device` 是它选目标平台的参数；直接用 `xcodebuild` 加相应的 `-destination` 也可以）：

```
cd app/PropScan
~/.local/bin/xcodegen generate

# iOS（编译验证，不启动模拟器）
xcodebuild-local generic -project PropScan.xcodeproj -scheme PropScan build

# Mac
xcodebuild-local mac -project PropScan.xcodeproj -scheme PropScanMac -configuration Debug -derivedDataPath build build
open build/Build/Products/Debug/PropScanMac.app
```

`-showdestinations` 已确认 `PropScanMac` scheme 支持 `platform:macOS, arch:arm64`。两个 `Info.plist` 由 xcodegen 按 `project.yml` 的 `info.properties` 生成，不要手改。
两个 App 的 scheme 都会先编译 `PropScanCore` 并把它嵌进 App 包。

模拟器没有相机、LiDAR、TrueDepth，iOS 采集功能只能在真机验证。模拟器上首页「设备检查」会显示三条来源都不可用，「开始采集」按钮不可点。

### 1.1 App 图标

2026-09-23 采用 Andy 选定的第五版：白底、蓝色双叶桨与青色扫描弧线，扁平风格。原稿为仓库内的 `notes/design/2026-09-23_propscan_icon/propscan-icon-concept-v5.png`，两端只按尺寸缩放，保留原图外观。

- iPhone 与 iPad 共用 `iOS/Assets.xcassets/AppIcon.appiconset` 的不透明 1024 × 1024 图标。
- Mac 使用 `Mac/Assets.xcassets/AppIcon.appiconset`，覆盖 16、32、128、256、512 pt 的 1x/2x 共 10 个槽位。
- 从仓库根目录执行 `python3 app/PropScan/tools/generate_app_icons.py` 可重新生成资源；再按 §1 生成工程并构建。`project.yml` 是图标配置的来源。

资源与构建产物更新不代表设备上已安装新版；iPhone/iPad 需重新安装，正在运行的 Mac App 需下次启动后确认图标显示。

## 2. PropScanCore（两端共用）

### 2.1 文件

| 文件 | 内容 |
|---|---|
| `SessionMeta.swift` | `SessionMeta`、`BoardSpec`（meta.json，FEATURES §3；解码宽松，缺键取默认）、`CaptureRoute`、`PoseSource`、会话 ID 与 `unnamed_` 名字的生成。2026-09-23 加 `pose_source`（空串 = 未记录，`board` = 桌面上有 iPad 显示的标记板；编码时总写出）和 `board.margin_mm`、`board.name`（只在有值时写出，默认板的写法不变）；`BoardSpec.ipad13` 是 iPad 板的规格。2026-10-03 加 `support`（`PropSupport`：`table` = 不垫高、`slender` = 用细长物体垫高；空串 = 未记录，空串时不写这个键）；`CaptureSetup.stand` 只为解码旧会话保留，新会话一律写 `tabletop` |
| `BoardDrawing.swift` | iPad 标记板的画法：`DisplayBoardSpec` 读 `board_ipad.json`（含每个标记的 `bits` 黑白格），`BoardDrawing.blackRects` 把黑格算成矩形（同一行相连的黑格合并），调用方放进同一条路径一次填充。iPad 界面和 `pipeline/tools/render_board_check.swift` 用同一个函数。板外屏幕区域的颜色读 `display.background_rgb`（`backgroundRGB`；文件里没有这个键或写错时中灰 128） |
| `FrameHeader.swift` | `FrameHeader`（frames/NNNNNN.json；`pose_arkit` 为 nil 时写 JSON null）、`CapturedFrame`（header + jpg + depth + conf）、`JSONCoding`（键排序、不转义斜杠的 JSONEncoder） |
| `StreamCodec.swift` | `PropScanStream`（端口 47015、服务 `_propscan._tcp`、magic `PSCN`）、`StreamPacket`、`StreamEncoder`、`StreamParser` |
| `SessionFolder.swift` | `SessionFolder`（扫描、读 meta.json、数帧、文件夹大小、读一帧）、`SessionFolderWriter`（建文件夹、写 meta.json 与每帧四个文件） |
| `DepthMap.swift` | 深度字节 ↔ `[Float]`（小端）、有效比例/最近/最远/中位数统计、伪彩 `CGImage`（蓝近红远，无效黑） |
| `SessionTransfer.swift` | 采集结束后把会话文件夹从 iPhone 传到 Mac（§2.5）：`TransferSender`、`TransferReceiver`、`TransferProgress`、`TransferAck`。用 Network 与 CryptoKit |
| `CaptureGuide.swift` | 桌面模式实时角度提示的算法（§3.5c）：`GuideCamera`（ARKit 相机模型）、`TableHeightEstimator`（桌面高度）、`PropDetector` 与 `PropLocator`（找桨并固定位置）、`CoverageGrid` 与 `CoverageTracker`（视角分格）、`GuideLogic`（一帧能否计入、下一步提示）。2026-09-23 加板模式找桨（§3.3）：`BoardDetector`（找板、分出桨的中线）、`BoardPropLocator`（板面高度、板中心、按各帧中线的一致性定桨高）、`BoardGuide`（每次找桨的一步，`GuideEngine` 与回放程序共用）；`GuideEngine(meta:)` 按 meta.json 选模式。只依赖 Foundation 与 simd（板模式另用同一框架里 `SessionMeta.swift` 的 `BoardSpec`） |
| `FrameTiming.swift`（2026-10-03） | 后置路回调逐阶段计时的一秒汇总（`frame_timing` 事件，§3.5b）与给 Mac 实时接收页的简要。纯逻辑 |
| `FramePayload.swift`（2026-10-03） | `SharedJSONObject`（每帧信息的 JSON 只序列化一次，本地原始记录与推流各自只拼上自己的几个字段）、`DepthPacket`（深度与置信度只压一次，压好的字节本地 `depth.bin` 与推流共用；Mac 端用它解压） |
| `SharedVideoEncode.swift`（2026-10-03） | 后置路 4K HEVC 只编一遍：`SharedVideoEncoder`（一个 VideoToolbox 编码会话，压好的帧按顺序交回）、`EncodedVideoFileWriter`（已编码样本原样写 .mov）、`KeyGate`（某一方缺帧后等关键帧） |
| `Recon/`（2026-09-25 加） | 重解步骤 5、6 的 Swift 版（移植清单第 16 到 24 项）：`ReconGPU`（进程内 Metal 宿主）、`SupportRegion`（照 OpenCV 4.11 填支撑物区域）、`ReconMath`、`ReconSteps`（建距离图、筛视角、粗外形、叶尖与桨坐标系、圆柱挪位）、`SectionSolver`（截面雕刻、外包轮廓、逐帧边界线）、`ReconReport`（验收数、`sections.csv`）、`Resolver`（入口）；着色器 `kernels_sampling.metal` 与 `pipeline/tools/gpu/` 那份相同，以 Core 这份为准。与 Python 事后一次算逐字节相同，一次重解 120 个视角约 1.6 s（`notes/workflow_lab/2026-09-25_stage2_resolve/REPORT.md`）。还没有接进 App 的界面与实时接收 |
| `Board/`（2026-09-25 第二批加） | 逐帧部分的清单第 1、3 到 8 项：`PSOpenCV.h/.mm`（OpenCV 的 Objective-C++ 外壳，头文件只用 C 类型，经伞头文件 `PropScanCore.h` 给 Swift）、`BoardPose`（标记检测、向内偏差、PnP）、`FrameLog`（帧头按 Double 读、深度中位数、运动模糊）、`BoardPoses`（逐帧位姿、门槛、补帧）、`FrameSelection`（关注点、视角、选帧、覆盖）。两份会话全部帧与 Python 的离散结果相同（`notes/workflow_lab/2026-09-25_stage2_perframe_a/REPORT.md`，回放 `Core/Tests/run_perframe_replay.sh`）。还没有接进 App |
| `Mask/`、`BoardMask/`、`Geometry/`（2026-09-25 第三批 A、B、C） | 逐帧掩码与 Vision（第 9、11、12 项）、板判据掩码（第 10、13、14 项，着色器 `kernels_boardmask.metal` 以 Core 这份为准）、全局几何（第 15 项）。回放 `Core/Tests/run_mask_replay.sh`、`run_boardmask_replay.sh`、`run_geometry_replay.sh`；报告 `notes/workflow_lab/2026-09-25_stage2_live/REPORT_A/B/C.md` |
| `Live/`（2026-09-25 第三批 D） | 增量重建器 `IncrementalReconstructor`（24 项串起来，每 10 s 输出、结束严格收尾，写会话的 `live_recon/`）、`ReconFrameImages`、`ReferenceFiles`。Mac 端经 `Mac/Sources/LiveRecon.swift` 接在实时接收上；命令行整段回放 `Core/Tests/run_incremental_replay.sh`；报告 `REPORT_D.md`。2026-10-11 加（三维预览用）：`final/`、`strict/` 另写 `sections_3d.json`（`Sections3D.swift`：各站各叶弦线两端点的桨系三维坐标与外包轮廓，轮廓的键名照 `reconstruct_tabletop.py --contours-out` 的 `sections_contours.json`；`sections.csv`、`compare.json` 不变）；`SectionMerge.swift`（`merge_tabletop.py` 的 Swift 版，`MergedSections` 是给别的功能用的截面表接口）；`FaceAlign.swift`（反面坐标换到正面：按翻面的几何关系，再小幅配准核对）。核对 `Core/Tests/run_merge_align_check.sh` 与 `notes/workflow_lab/2026-10-11_propscan_3d_preview/` |
| `Perf/`（2026-10-11） | `BEMT.swift`：叶素动量方法（静态）的 Swift 版，逐项照 `notes/workflow_lab/2026-09-24_bemt_v2/bemt_v2.py` 移植（同一套方程、开关与默认值、网格找第一个变号区间再二分），`BEMT.Polar.calibratedV2Full` 是 `calib_v2_4p.json` 的全样本参数。与 Python 的一致性检验 `Core/Tests/run_bemt_check.sh`（22 个工况 × 6 个转速，CT、CQ 最大相对差 7e-16，输出 `notes/workflow_lab/2026-10-11_bemt_swift/bemt_check_output.txt`）。同日 `ReferenceFiles` 加 `loadPE0Blade`（PE0 整支几何、桨毂半径、叶片数，对应 `run_apc.blade_from_pe0`），并修正 PE0 的 CRLF 换行切不开、`loadPE0` 一直读不出表的问题 |

### 2.2 流帧格式（与 FEATURES §3 一致，补充实现约定）

`magic "PSCN"(4B) | header_len uint32 LE | header JSON | jpg | depth | conf`

- header 一律含 `"type"`：`frame`、`session_start`、`session_end`。
- `frame`：其余字段与 frames/NNNNNN.json 相同，另加 `jpg_len`、`depth_len`、`conf_len`。
- `session_start` / `session_end`：其余字段为 meta.json 内容，三个长度均为 0。
- header JSON 只用 `JSONEncoder`（键排序）生成，所以同一份数据编码两次字节相同；解析器把 header 解成 `FrameHeader` / `SessionMeta`，再写盘时也用同一个编码器，iPhone 本地录制与 Mac 端接收写出的 frames/NNNNNN.json 逐字节相同。
- 解析器对不齐全的 header 宽松处理：缺 `conf_len` 按 0；`session_end` 只带 `type` 也能解析（`pipeline/tools/send_session.py` 就是这样发的）；未知 `type` 按三个长度跳过，流不错位；magic 不对时向前搜索下一个 magic 重新同步。

### 2.3 往返自测

```
app/PropScan/Core/Tests/run_roundtrip.sh
```

用 `swiftc` 把 Core 里只依赖 Foundation 的三个文件（`SessionMeta`、`FrameHeader`、`StreamCodec`）与 `StreamRoundTrip.swift` 编成一个可执行文件运行。检查：编码 → 解析 → 与原始包相等（header 字段与三段负载逐字节）；解析出的包再编码与原始字节逐字节相同；按 1、7、1000、65536 字节切分喂入结果不变；垃圾前缀能重新同步；`pose_arkit` 为 nil 时写 null；`session_start`/`session_end` 三个长度为 0；端口 47015。2026-09-13 运行 30 项全部通过；2026-09-23 加 `pose_source` 后重新运行，全部通过。

```
app/PropScan/Core/Tests/run_meta_check.sh [写出样本 meta.json 的目录]
```

`pose_source` 与 `board.margin_mm`、`board.name` 的编解码（`MetaPoseSource.swift`）：旧会话的 meta.json 解码后 `pose_source` 为空串、`margin_mm` 为 0、`name` 为空串，再编码时 board 仍只有原来六个键；勾选标记板的新会话编码后 `pose_source` 为 `board`、board 为 8×6、22 mm、间距 6 mm、白边 6 mm、`name` 为 `ipad13_8x6_22mm`；不勾选时 `pose_source` 为空串、board 为默认板；两种都能编码 → 解码 → 相等、再编码逐字节相同。给了目录时把两份样本 meta.json 写到 `<目录>/board/` 和 `<目录>/arkit/`。2026-09-23 运行 16 项全部通过。2026-10-03 加 `support` 的检查（选了写 `table` 或 `slender`、没选不写、旧 meta 解码为空串再编码不写、往返相等），40 项全部通过。


重解的回放核对（2026-09-25）：先用 `pipeline/tools/gpu/export_views.py <会话> --out <导出目录> --replay --max-frames 120 --crop anchored ...` 导出最后一次输出前的全部视角与 Python 这一次重解的逐步记录，再运行

```
app/PropScan/Core/Tests/run_resolve_replay.sh <导出目录> [--source] [--out 目录] [--repeat N]
```

它把 `Core/Sources/Recon/*.swift` 编成可执行文件，在 Mac 上用 Swift 重解并与 Python 逐步、逐站比较，写出 `sections.csv` 与 `replay_check.txt`。

### 2.4 实时角度提示的回放检验

```
cd app/PropScan/pipeline
.venv/bin/python tools/dump_guide_testdata.py <桌面模式会话目录> --out <回放数据目录> [--prop-model "APC 11x5 Sport"]
../Core/Tests/run_guide_replay.sh <回放数据目录>
```

第一条命令把会话导出成 320 像素宽的小图、深度、原始 ARKit 位姿，以及 Python 流水线在同一份数据上的桌面平面、桨的位置与覆盖统计。第二条用 `swiftc` 把 `CaptureGuide.swift`、`SessionMeta.swift` 与 `GuideReplay.swift` 编成一个可执行文件，按手机上的节奏逐帧回放并比较。不给数据目录时只做不需要数据的检查（相机模型的左右、分格、缺口范围、提示里的左右、转手机的提示、位置更新后重算）。2026-09-21 用第一次真机采集的 362 帧运行，21 项全部通过，结果见 DESIGN.md §11.3。同日晚增加 2 项不需要数据的检查（桨顺着画面短边时提示转手机），不需要数据的 11 项通过。

板模式（桌面上有 iPad 标记板，2026-09-23）的回放：

```
cd app/PropScan/pipeline
.venv/bin/python tools/dump_guide_testdata.py <带板的会话目录> --out <回放数据目录> --prop-model "APC 11x5 Sport"
../Core/Tests/run_guide_replay.sh <回放数据目录> --board [--board-truth x,y,z] [--board-trace 输出.json] [--board-scan]
../Core/Tests/run_guide_replay.sh <没有板的回放数据目录> --board --expect-no-board
```

`--board` 按 `GuideEngine` 的节奏（定位之前和暂定位置时每 0.25 秒一次，中线法定下后不再找）调用与手机相同的 `BoardGuide.step`，报告第几秒给出暂定位置、第几秒定下、板面高度、板中心、桨的高度与方向。`--board-truth` 是板中心在 ARKit 世界系里的真值（米），可以用 OpenCV 逐帧解 ArUco 板位姿（只读调用 `pipeline/propscan/board.py` 的 `BoardPoseEstimator`）再乘该帧的 ARKit 相机位姿求得，取中位数；给了就核对板中心相差不超过 10 mm、板面高度相差不超过 5 mm。`--board-scan` 另把每一帧单独找一遍板和中线，报告找到的比例与逐帧板中心误差。`--board-trace` 把逐次结果和最后的框（8 个角）写成 JSON，画叠加图用；2026-09-23 晚起每一次的步骤、提示、板外形和当时的框也在里面。另有 10 项不需要数据的板模式检查（构造的视线：绕桨一周定高、只从一个位置看不定高、两种暂定位置、暂定之后改用中线法的位置、板只完整看到 4 次之后只靠板外形范围里的中线定高、板外形范围里的中线按方向取舍、已知的板外形），每次都做。

2026-09-23 晚加的选项：`--expect-provisional-by 秒`、`--expect-settled-by 秒`、`--max-centre-err-mm 毫米` 作验收；`--allow-provisional` 时结束时仍是暂定位置不算失败（操作者没有绕到桨另一侧的会话）；`--expect-no-board` 要求一次都没有认成板；`--board-engine` 不走 `BoardGuide.step`，而是把帧喂给 `GuideEngine`（手机端和 Mac 端实时接收用的就是它），检查发出的状态里有步骤、提示和板外形，`coverage.json` 的 `board` 一节有各种失败原因的次数，状态去掉新加的两个键（旧版手机发来的）也能解码。回放程序同时报告找板失败的各种原因、板没有完整进画面时在投影的板外形里分出的中线数、两侧视角的统计和提示的变化。

2026-09-23 的结果（14:05 试采会话 `20260923_140515_rear_prop`，372 帧；导出时补了型号 APC 11x5 Sport）：

| 项 | 结果 |
|---|---|
| 原来的颜色判据（改前的代码，同一份数据） | 找桨 118 次成功 0 次，没有定位，与手机上的现象一致 |
| 板模式：暂定位置 | 第 9.4 秒（LiDAR 高度约 95 mm，方向按中线，桨心取板中心） |
| 板模式：中线法定下 | 第 16.6 秒；之前操作者一直在桨的同一侧，视线斜率范围到第 12.7 秒才超过 0.25 |
| 板中心与 ArUco 真值 | 相差 0.1 mm（水平）；桨心（板中心加中线求出的 2.5 mm 垂向偏移）相差 2.4 mm |
| 板面高度（按板的尺寸反推） | −344.1 mm，ArUco 解出的是 −346.8 mm，相差 2.8 mm；比 LiDAR 定的桌面高 8.1 mm（iPad 的厚度） |
| 桨的高度 | 比板面高 106.5 mm、比 LiDAR 桌面高 114.6 mm；LiDAR 在板中心上方量到的九成分位中位 100.0 mm |
| 逐帧找板（`--board-scan`） | 追踪正常的 365 帧里 341 帧找到板，漏掉的 24 帧是板被画面下边切掉的低角度画面；逐帧板中心误差中位 1.4 mm、最大 8.8 mm |
| 框是否套住桨 | 按最后的框画了 8 张叠加图（第 30、100、151、200、250、300、340、370 帧），俯视和斜视的画面里桨都在框里 |

桨的高度：任务说明里估计瓶子约 55 mm，这次求出的是比板面高约 106 mm。三处互相印证：各帧中线在 106 mm 处离散只有 0.4 mm，在 55 mm 处约 13 mm；LiDAR 直接量到约 100 mm；比桌面高 114.6 mm，与 9-22 两次用碘伏瓶架桨的结果（真值约 117 mm，DESIGN.md §13.17）一致，画面里的瓶子外观与那个碘伏瓶相同（绿瓶红盖），这一点是看图推断的。所以 55 mm 是估计错了，不是算法的问题。另外按 55 mm 投影时两端距离正好接近 279 mm 的标称长度，是因为叶尖分得不全、分出的两端偏短，这也是定高不用叶尖而用中线的原因。

其它检验：同一份数据把板外的中灰像素改成近黑（按 ArUco 解出的板位姿，只改 iPad 显示区里板外面亮度高于 150 的像素）模拟新的黑底，第 9.1 秒暂定、第 17.5 秒定下，板中心相差 0.3 mm，桨高 105.5 mm；这只改了像素，相机按黑底重新曝光的影响没有模拟。9-22 17:31 那份没有板的数据用 `--board --expect-no-board` 回放，385 次一次都没有认成板（加“凸包里要有 12 个以上像标记的暗块”这一条之前，有 60 次把白色充电宝、地板上的亮斑认成了板）。原来的颜色模式在 9-22 17:31 的数据上回放，除用时一行外输出与改前逐字相同。

顺带发现（给流水线）：用 `BoardPoseEstimator` 解这次的板位姿，368 帧能解出，重投影 RMS 中位 2.7 px、一成分位 2.2 px、九成分位 4.6 px，没有一帧不超过流水线默认的 2 px，所以按默认门槛这次会话在 Mac 端会因“没有通过验收的板位姿”停下。上面的真值用的是 RMS 不超过 10 px 的帧，各帧板中心离中位数的距离中位 1.9 mm。（同日流水线已处理：先估计并补偿标记向内偏差，门槛按本会话残差分布自动定，14:05 会话 364 帧里 333 帧通过，见 §4.7b。）

#### 2026-10-04 晚：框漂移与重新锚定（DESIGN.md §13.37）

```
cd app/PropScan/pipeline
.venv/bin/python tools/dump_guide_testdata.py <带板的会话目录> --out <回放数据目录> --prop-model "APC 11x8E" --board-anchors
#   已经导出过其余回放数据时只补板位姿：再加 --anchors-only
../Core/Tests/run_guide_replay.sh <回放数据目录> --board --prop-model "APC 11x8E" --board-anchors <回放数据目录>/board_anchors.json \
    [--board-trace 输出.json] [--no-reanchor] [--board-scan --board-scan-dump 输出.json]
../Core/Tests/run_guide_replay.sh <回放数据目录> --board-engine --prop-model "APC 11x8E" --board-anchors <回放数据目录>/board_anchors.json
```

#### 2026-10-25：覆盖图只认合格板位姿（DESIGN.md §13.51）

```
cd app/PropScan/pipeline
.venv/bin/python tools/dump_guide_testdata.py <带板的会话目录> --out <回放数据目录> --prop-model "APC 11x5 Sport" --board-anchors
../Core/Tests/run_guide_replay.sh <回放数据目录> --board --prop-model "APC 11x5 Sport" --board-anchors <回放数据目录>/board_anchors.json \
    --expect-rings-full --max-board-skipped-frac 0.5 [--no-board-gate]
../Core/Tests/run_guide_replay.sh <回放数据目录> --board-engine --prop-model "APC 11x5 Sport" --board-anchors <回放数据目录>/board_anchors.json
```

（2026-11-20 起手机改为逐帧按 board_gate_v1 判定，本节的 0.6 秒、8 px 旧规则只留在回放里作对照，见下一节。）Andy 2026-10-25 审期末报告 3.5.1 时定：标记不足 4 个或重投影残差超门槛的帧直接舍弃、不用于重建；App 的覆盖图只对解出合格板位姿的帧计数，不合格的方向在采集时就显示为灰格，由使用者补拍。手机端不是每帧都检测标记：板位姿每 0.25 秒在 1/4 灰度图上解一次（`BoardAnchorSolver`，与重新锚定共用同一次解），所以一帧能不能计入按时间上最近的那次判定（`GuideLogic.boardGate`）：最近 0.6 秒内有一次解出不少于 4 个标记、RMS 不超过 8 px（折算到原图像素，与重新锚定的门槛相同；流水线在 4K 原图上的门槛是 2 到 4 px，口径不同）的板位姿才计入四环与测厚度的格子，否则这一帧不计入、框不画绿、提示栏说原因（“这一帧看不到足够的标记……”“这一帧的标记板位姿不准……”“这一帧没有解出标记板位姿……”）。位置一出现（暂定也算）就开始解板位姿，不等参照定住。`GuideEngine` 与 `GuideReplay --board` 用同一条规则；状态多一个 `boardPoseOK`，`coverage.json` 的 `board.coverage_gate` 记门槛与计入、不计入（没解出、标记不够、残差超）的帧数。颜色模式、没有板位姿求解器（回放不给 `--board-anchors`）时覆盖统计与以前相同。回放新选项：`--expect-rings-full` 要求结束时各圈 360° 都有计入的帧，`--max-board-skipped-frac` 限制因没有合格板位姿不计入的比例，`--no-board-gate` 是改前的对照；`--board-engine` 另检查 `coverage_gate` 与 `boardPoseOK`。不需要数据的检查改为 113 项（加 9 项板位姿判定）。三份会话的回放结果见 `notes/workflow_lab/2026-10-25_no_bridge/REPORT.md`：手机口径的位姿回放（`--poses --board-anchors`）只认合格板位姿后不计入 4% 到 9% 的帧，高圈三份都仍 360°、中圈不变、平视圈少 45° 到 60°；流水线默认不补帧后三份会话第一遍仍选满 120 张，11 站 c/R、β 中位误差变化在 0.35 个百分点、0.25° 以内。引擎回放的“编码后解码不变”一项查出 `GuideStatus` 自定义解码漏了 `boardPoseOK`（Mac 端实时接收会丢这个键），已补。同日顺手补好两处旧问题：`tools/incremental_reconstruct.py` 10-10 起少一行 `load_phone_coverage` 的导入，`run_perframe_replay.sh` 的编译清单改为列出 `Board/` 下需要的四个文件（10-04 加的 `BoardAnchorSolver.swift` 依赖 `CaptureGuide.swift`，编不过）。

手机端覆盖统计文件的查找（2026-10-10，`propscan/phone_coverage.py`）：Mac 端实时接收写的会话文件夹（名字以 `_2` 结尾）里没有手机端的 `coverage.json`，只有 Mac 端按收到的帧自己算的 `coverage_mac.json`（只差几帧，没有 `torch` 一节）；手机自己的 `coverage.json` 在从手机拷来的同名文件夹（没有 `_2`）里。`reconstruct_tabletop.py`、`tools/torch_check.py`、`tools/incremental_reconstruct.py` 改为按“会话文件夹里的 coverage.json → 同名手机文件夹里的 → coverage_mac.json”的顺序找。10-10 00:22 的会话因为只找 `coverage.json`，流水线没读到手机量的桨高，闪光灯检查也没有桨的位置、32 格一格都没算。找位置时的高度（同日定）：先按各帧搜（10-04 以来验证运行的做法）；手机端有低角度定下的高度、搜得的高度与它相差 25 mm 以上或掩码没定出时，再按手机高度重找一次（00:22 的会话桨架在约 10 cm 的瓶子上，按搜得 0 mm、全部不可信，重找后掩码 102 mm、可信 7/11；10-04 笔帽会话一开始就按手机高度反而 8/11 变 2/11，所以不作第一选择）；`--locate-height phone` 只做按手机的那一次。按掩码定高的日志打印各候选高度的比例。**2026-10-11 任务 K 改为默认 `--locate-height auto`（DESIGN §13.46）**：手机端定下的桨高（非暂定、低角度量上下沿）可用就直接按它找位置、不再搜，日志“找位置按手机端定位的 … mm”；没有时按各帧搜。`search` 保留上面“先搜、相差 25 mm 以上再按手机重找”的做法。早先 10-04 按手机变差的副作用在任务 J 把半径改为定高后重求之后不再出现，三个会话找位置高度与最终采用的相差 8 / 3 / 6 mm。没有手机桨高时（旧会话、没传 coverage.json、只有暂定值）按掩码定高改为在 0 到 300 mm 分窗粗搜（窗心每 60 mm 一个、各窗单独做掩码再取比例最高的窗）、不依赖起点，而且不管搜得多少都做，这一步慢约五倍（2026-10-11，DESIGN §13.47；检验用 `--no-phone-height` 可模拟）。退路（同日）：粗外形一端离分割范围边不到 5 mm 就把范围加长 40 mm 重做分割与粗外形，最多两次，只在板模式；型号不知道又垫得高时才会用到，检验用 `--test-roi-half-len-mm` 可触发。结果与日志 `notes/workflow_lab/2026-10-10_recapture_sessions/REPORT.md`。`--contours-out`（10-11）：另按细密站位取一遍截面并保留外包轮廓点，写 `sections_contours.json`，给截面 3D 对比页第二版用（`交付物/52_figures/prop3d_11x5.html、prop3d_11x9.html`，生成脚本在 `notes/workflow_lab/2026-10-11_prop3d_v2/`，带正反拼合视图与闪光灯法压力面轮廓，DESIGN §13.48）；默认不做，正式结果不变。

分割范围的长度与板外分割约束（2026-10-10 任务 I，DESIGN §13.43）：分割范围与粗外形范围的半长原来按找位置得的半径加 45 mm，10-10 00:34 的会话找位置只得 90 到 100 mm（标称 139.7），B 叶尖在范围外、全部站位不可信；现在以标称半径为下限（`--roi-radius max`，默认；`located` 恢复原来的做法），该会话变 10/11 可信。另有两层板外约束，默认不做：`--span-band` 屏幕范围以外只在展向线两端的窄带里认桨、叶尖定准不用叶尖处掩码被截过的视角；`--depth-gate` LiDAR 点离带子超过 `--depth-far-mm`（40 mm）的前景记为不知道。三个会话上两层都不比只加长范围好，第 2 层在侧面低角度帧里会把 LiDAR 量不到的真桨叶记为不知道。实现在 `propscan/seg_constraints.py`。

找位置的半径与桨心（2026-10-10 任务 J，DESIGN §13.44）：找位置只看 iPad 外形以内，桨垫高时叶尖沿视线落在外形以外，各帧选中的块在外形边上断开，按中位数求的半径偏短三成（00:34 100 mm）、桨心偏 8 到 28 mm。现在按掩码定出高度之后由各帧两端每侧第二远的端点重求半径与桨心（`tabletop.extent_from_picks`，不用标称半径，只在板模式），三个会话半径 132 / 139 / 139 mm、桨心离两叶尖中点 3 mm 以内；型号未知时也能用（00:34 不给型号直径 −0.29%，改前 −13.6%）。日志行"按高度 … 由找位置各帧两端重求…"。Swift 端 `PropLocate.extentFromPicks` 相同。找位置选帧的仰角（2026-10-10）：手机端定下的桨高读到时，仰角不低于 30° 这条按桨的高度算（日志"找位置的帧改按桨的高度 … 算仰角"），不够 20 帧时仍按板面；逐步重建与 Swift 端相同（DESIGN §13.45）。

`--board-anchors` 给出每帧的 ArUco 板位姿（`board_anchors.json`，导出时按手机的做法在 1/4 灰度图上解），回放按手机的节奏（参照定住后每 0.25 秒）交给 `BoardGuide.step` 重新锚定；不给时按没有求解器处理，用小图找到的整块板重新锚定。`--no-reanchor` 是对照：不重新锚定，框固定在世界系里（改前的做法，修正规则仍是新的）。`--board-trace` 的每一行多 `box_centre`、`shift`（当时的平移）；`--board-scan-dump` 把逐帧小图找到的整块板（板中心、按尺寸反推的板面高度）写出，核对它与 OpenCV 板位姿的差。回放结束另报重新锚定的次数、门槛不过与等确认的次数、最大平移、结束时的平移与锚定旧了没用的修正测量。不需要数据的检查改为 84 项。10-04 18:09 会话的结果：框心相对按板跟踪的参照，中位 13.0 → 1.9 mm、九成 78.2 → 2.8 mm；定下 76.4 → 68.8 mm，定下后修正 7 次（最高 87.4 mm）→ 0 次。

#### 2026-11-20：手机与流水线同一套板位姿判定 board_gate_v1

Andy 2026-11-20 定：“如果一个照片不可用，应该直接在手机端剔除吧，就是采集的时候，到最后应用，标准应该是完全一样的。”改前手机每 0.25 秒在 1/4 灰度图上解一次、不补偿向内偏差、门槛 8 px，并沿用 0.6 秒内最近一次的结果；流水线在 4K 原图上解、按本会话估计向内偏差、门槛自适应（2 到 4 px）。10-25 的对比里手机只不计入 4% 到 9% 的帧，流水线拒掉 25% 到 34%。现在两端用同一条规则 board_gate_v1，逐步相同：

1. 原图灰度按 4×4 块取平均缩小（整数和加 8 再除以 16）。手机用相机的亮度平面，流水线用保存的 JPEG（`cv2.IMREAD_GRAYSCALE`）。
2. 在缩小图上检测 ArUco（DICT_4X4_50，角点细化 SUBPIX、窗口 3，其余为 OpenCV 默认参数），只留板上有的编号。
3. 角点换回原图坐标（乘 4 再加 1.5），在原图上用 `cornerSubPix` 细化（窗口 5、最多 30 次、移动小于 0.1 px 停）。
4. 标记少于 4 个：不合格（标记不够）。
5. 物方四角按固定的向内偏差 0.22 mm 补偿，先 IPPE 再迭代 PnP，按无畸变针孔模型；解不出：不合格（PnP 失败）。
6. 重投影 RMS（原图像素）超过 4.0 px：不合格（残差超门槛）。
7. 相机不在板面上方：不合格（相机在板下方）。

常数与依据（数据在 `notes/workflow_lab/2026-11-20_board_gate_v1/`）：

| 常数 | 取值 | 依据 |
|---|---|---|
| 缩小倍数 | 4 | 手机要能判定按视角可计入的每一帧。9-23 两份会话的位姿回放里，每秒只判定 10 帧时覆盖图少 30° 到 75°。一帧的判定在 Mac 上 1/4 单线程中位 13.7 ms，1/2 让 OpenCV 多线程也要约 28 ms。1/4 的位姿与流水线原来 4K 直接检测的相机中心相差中位 0.21 到 0.28 mm，1/2 为 0.15 到 0.18 mm |
| 向内偏差 | 0.22 mm | 五份会话流水线估出 0.193、0.195、0.216、0.275、0.287 mm，取中位数 |
| RMS 门槛 | 4.0 px | 论文用的 9-23 21:01、21:09、10-04、10-10 00:34 四份会话自适应门槛都落在上限 4.00 px |
| 最少标记数 | 4 | Andy 2026-10-25 定 |

实现：Swift 在 `Core/Sources/Board/BoardGate.swift`（OpenCV 部分是 `PSOpenCV.mm` 的 `ps_board_gate_v1_corners`），常数只在 `SessionMeta.swift` 的 `BoardGateSpec.v1` 写一次；Python 在 `pipeline/propscan/board_gate.py`。`pipeline/tools/check_board_gate_consistency.py` 读两份源码核对常数，不一致时返回 1。

手机与 Mac 实时接收（`GuideEngine`）：只有本身判定过、且合格的帧才计入四环与测厚度的格子，不再沿用最近一次解算。判定在单独的队列上做，一次一帧；只判定按视角能计入的帧，两次至少隔 0.03 秒（`boardGateInterval`），上一次没做完时这一帧不判定。不合格和没轮到判定的帧照常保存，只是不计入。框的颜色与提示栏按最近 0.5 秒内的判定显示。提示按原因给方向：标记不够且仰角低于 30°，或已知的板有角落到画面下沿以外时，说“镜头略朝下，让桨在画面上部、标记板在画面下部，离桨心约 40 cm”；残差超门槛说“拿稳，移动再慢一点”，不再说“离近一点”。`coverage.json` 的 `board.coverage_gate` 写规则名、门槛和计数：`evaluated`、`evaluated_ok` 是判定过的全部帧；`counted` 与 `skipped_few_markers`、`skipped_pnp_failed`、`skipped_rms`、`skipped_camera_below` 只数按视角本可计入的判定帧；`not_evaluated` 是按视角本可计入但没轮到判定的帧。板模式新会话的 `meta.json` 写 `board_gate`（规则名与全部常数）。重新锚定仍用原来每 0.25 秒一次的 1/4 灰度图解算，没有改。

流水线：`reconstruct_tabletop.py --board-gate auto`（默认）在 `meta.json` 的 `board_gate.name` 为 `board_gate_v1` 时按 v1 判定，合格帧的位姿用同一次解出的；这时不估计向内偏差、不用自适应门槛，`--board-max-rms-px`、`--board-min-markers`、`--no-board-inset`、`--board-undistort` 不能另给。没有这个键的旧会话照原来的做法。`legacy`、`v1` 强制其一，供对照；`reconstruct.py --board-gate` 转给它。`board_poses.json` 多 `gate`、`gate_constants`，`rejection_reasons` 按四种原因分开记。

回放：

```
app/PropScan/Core/Tests/run_board_gate_replay.sh <会话目录> --out swift.json [--frames <帧号清单 JSON>] [--threads 0]
pipeline/.venv/bin/python pipeline/tools/compare_board_gate.py --swift swift.json --python <流水线逐帧 JSON>
app/PropScan/Core/Tests/run_guide_replay.sh --poses <位姿回放.json> --board-gate-v1 <逐帧判定 JSON> [--board-gate-v1-interval 秒] [--board-gate-v1-own-only]
app/PropScan/Core/Tests/run_guide_replay.sh <回放数据目录> --board-engine --board-anchors <board_anchors.json> --board-gate-v1 <逐帧判定 JSON>
```

2026-11-20 的结果（会话目录只读）：

| 项 | 9-23 21:01 | 9-23 21:09 | 10-04 18:09 | 10-10 00:34 |
|---|---|---|---|---|
| 两端逐帧判定一致（Swift 回放对流水线，同一份 JPEG） | 3671/3671 | 2719/2719 | 3903/3903 | 4162/4162 |
| 两端 RMS 最大差 | 1.1e-13 px | 4.6e-13 px | 9.1e-13 px | 7.9e-14 px |
| 流水线候选帧不合格：v1 / 原自适应规则 | 34.0% / 33.5% | 30.3% / 28.0% | 28.3% / 25.2% | 11.2% / 10.6% |
| 手机位姿回放，按视角本可计入的帧里不计入：v1 / 10-25 旧规则 | 13.6% / 8.2% | 10.2% / 4.3% | 21.6% / 6.5% | — |
| 四环（高/中/低/平视）：v1 | 360/330/315/150 | 360/240/285/210 | 360/360/345/255 | — |
| 四环：10-25 旧规则 | 360/330/300/150 | 360/240/300/240 | 360/360/345/300 | — |
| 四环：不按板位姿判定 | 360/330/330/210 | 360/240/300/270 | 360/360/345/345 | — |

流水线 v1 与原规则逐帧一致 81% 到 92%，不一致的帧都在门槛附近：v1 在 1/4 图上检出的标记与 4K 直接检测不完全相同，RMS 相差九成在 1.1 到 1.9 px 以内。输入来源的影响（9-23 21:01，586 帧）：同一帧从 `raw/video.mov` 解出（只压过 HEVC）与 `frames/` 的 JPEG（HEVC 之后再压 JPEG）判定一致 96.2%，22 帧不同里 20 帧是视频帧合格、JPEG 不合格；JPEG 再按质量 85 压一次时一致 98.6%。手机用的是没压过的相机亮度，所以手机可能比流水线略宽：约 3% 的帧手机计入、流水线不用。把手机门槛收紧 0.2 px 只能消掉其中 6 帧，却多拒 3 帧本来两端都合格的，收紧 0.5 px 消掉 11 帧、多拒 44 帧，所以两端门槛保持相同。同一份 9-23 21:01 会话按 `--board-gate v1` 重建：合格板位姿 2422 帧（原规则 2440），11 站可信 11/11，c/R 中位误差对 UIUC 2.87% 变 3.10%、对 PE0 0.84% 变 0.74%，β 中位差对 UIUC 0.69° 变 0.73°、对 PE0 1.63° 变 1.87°。旧会话回归：改后流水线按默认参数重建 9-23 21:01 会话，`sections.csv`、`sections_contours.json`、`sections_pass1.csv`、`board_poses.json`、`alignment.json`、`board_plane_check.json` 与 2026-11-19 的 `r0_base`、`g0_gpu` 逐字节相同，`compare.json` 去掉用时、`tabletop_masks.json` 去掉 `backend` 后相同。

`--poses` 里原始帧没有自己的判定时（判定文件只有保存到 `frames/` 的帧，约三帧一帧），借用 0.05 秒内最近的保存帧的判定，只为估计手机上计入多少帧；`--board-gate-v1-own-only` 只用自己的。不需要数据的检查改为 121 项（加 8 项：按原因的提示、常数、`meta.json` 的 `board_gate`）。结果见 `notes/workflow_lab/2026-11-20_board_gate_v1/`。

#### 2026-10-03 晚：细柱与反光支撑物、桨歪、杂背景（DESIGN.md §13.36）

不需要数据的检查改为 79 项：加 11 项细柱镀铬支撑物的合成画面（直径 12 mm 的镀铬圆柱带夹子、桨不歪或绕弦向、绕展向歪 4°、LiDAR 在镀铬面上量到表面、量到镜中像或没有返回，深度图做 5×5 平均）与整个定位，另有一项记录歪 6° 时的结果（不计入）；正前方通过规则的检查按 20 秒内累计改写。`--profile-scan` 的 JSON 多 `attempts`（每帧的时刻、视角、结果、仰角），回放结束另报“正前方各竖线失败的原因”；新选项 `--profile-dump 输出.json --dump-frames a,b,…` 把这几帧每条竖线的取样点（画面位置、是否前景、颜色）写出，画叠加图用。2026-10-03 13:08 的真机笔帽会话（Mac 收到的前 53 秒）：正前方由 36 秒不通过改为第 16.0 秒通过，中间高度 68.3 mm；t = 14 到 50 秒逐帧有效 264/266（改前 23/266）。

#### 2026-10-03：三个视角定位、低角度量中间高度

```
app/PropScan/Core/Tests/run_guide_replay.sh <回放数据目录> --board --prop-model "APC 11x5 Sport" \
    [--no-end-view] [--expect-mid-mm 毫米 [--mid-tol-mm 5]] [--expect-xz-mm x,z [--xz-tol-mm 5]] \
    [--board-trace 输出.json] [--profile-scan 输出.json] [--plane-guess-offset 米]
```

回放按 GuideEngine 的节奏调用同一个 `BoardGuide.step`，不再要求先有 LiDAR 桌面高度；定下后相机仰角低于 22° 时每 0.25 秒继续量，修正中间高度。新选项：`--no-end-view` 定下时不要求一端通过（9-23 的会话拍摄时没有专门从一端看，只作对照，采集时一直要求）；`--expect-mid-mm`、`--expect-xz-mm` 核对定下时的中间高度（相对板面）与水平位置；`--board-trace` 的 JSON 多一个 `measurements`，逐次低角度测量的各竖线的上下沿像素位置都在里面，画叠加图用；`--profile-scan` 按回放结束时的位置逐帧做低角度测量（不经过多帧定位），统计用；`--plane-guess-offset` 把投影平面的初值故意挪开，检验板面高度未知时按亮块大小反推的那一路。不需要数据的检查改为 57 项（板模式定位的合成检查按三个视角重写，另加用合成画面检查正前方、一端测量的 2 项、高度变 3 mm 以上就重算覆盖的 1 项、第 2 步提示的 1 项）。结果见 DESIGN.md §13.34。

#### 2026-09-28：只用位姿回放覆盖统计（测厚度的格子）

```
cd app/PropScan/pipeline
.venv/bin/python tools/dump_pose_replay.py <已定位的桌面模式会话目录> --out <输出.json>
../Core/Tests/run_guide_replay.sh --poses <输出.json> [--blur-limit 像素] [--per-frame 逐帧.csv]
../Core/Tests/run_guide_replay.sh --poses <输出.json> --saved-only --no-blur --all-frames      # 与流水线逐格比较
```

2026-10-03 起同一个回放还按手机上的做法逐帧走一遍闪光灯按位姿触发（`TorchTrigger`），列出 24 个明暗格各自的帧数分布（在格里、拿稳、可触发即拿稳且整支桨在画面里）、触发次数、估计记到的对数，并检查每次开灯的帧数、开关命令交替、每格次数上限、冷却时间与触发条件；选项 `--torch-burst`、`--torch-delay`、`--torch-stable-mm`、`--torch-stable-deg`、`--torch-stable-frames` 改参数，`--torch-csv 输出.csv` 逐帧写触发状态，`--expect-torch-cells n`、`--expect-torch-bursts m` 作验收；`--prop-centre-track <coverage.json>`（2026-10-08，任务 H）按帧取该文件 location 里重新锚定后的平移，与手机上随时间变化的桨心一致（10-04 数据：固定桨心 28/32 格、31 次，按帧桨心 25/32 格、29 次，后者与 Python 32 格回放逐格、逐次相同）。9-23 两次采集：正面 `--expect-torch-cells 21 --expect-torch-bursts 21`，反面 `--expect-torch-cells 18 --expect-torch-bursts 20`（DESIGN.md §13.33 末尾）。不需要数据的检查另加 11 项（`torchTriggerChecks`：格子与覆盖图三环一致、停在一格里只触发一次、移动或转动太快不触发、开灯中追踪中断算没记到并冷却后重试且最多 3 次、换格要等冷却、不在画面里或不知道位置或仰角太低不触发等）。

第一条读原始记录 `raw/video_frames.jsonl` 的每一帧位姿（约 30 帧每秒），桨的位置直接取手机 `coverage.json` 里定下的位置，不用画面，几秒就完成；同时在 `frames/` 的帧上算一遍流水线的 `coverage_report`（不按模糊筛选、模糊不超过 3 像素各一份）存进同一个文件。第二条按手机上的做法逐帧估计运动模糊（桨上三点）、判断能否计入，喂给 `CoverageTracker`，列出四环的覆盖和测厚度的 8 格各自的位置数、够数的段数、进入次数、够不够；默认从手机给出位置的那一秒起、模糊上限 3 像素，与手机相同。第三条只用 `frames/` 里保存的帧、不按模糊筛选、从第一帧起，与流水线在同一批帧上的结果逐格比较。另有 `--min-passes`、`--frames-per-pass` 改阈值，`--no-whole-prop` 只作对照（测厚度的格子不要求整支桨在画面里）。结果见 DESIGN.md §13.32。

不需要数据的检查另加 11 项测厚度格子的检查（分格、数段、边界上来回不多算段、不计入的帧也能结束一段、提示与小窗文字、四环没够时提示照旧、位置更新后重算、`coverage.json` 与状态的编码、步骤标题），每次都做；2026-09-28 共 52 项通过。`--board-engine` 另检查定位后的状态都带测厚度的段数、`coverage.json` 有 `thickness` 一节。

#### 2026-09-23 晚：分步引导、板被切掉后仍找中线、更早的暂定位置

起因是 16:45 那次真机采集（会话 `20260923_164540_rear_APC_11_5`，板外已是黑底，型号 APC 11×5）：Mac 端实时画面上有框，手机上没有。手机 `coverage.json` 里找桨 104 次、看到板 7 次、没有暂定位置；Mac 端看到板 19 次，按 LiDAR 高度给了暂定位置。看画面：第 0 帧从正上方拍、整块板在画面里；第 5 秒起手机压低到俯角 45° 到 66°、离得近，板的下边被画面底边切掉，之后几乎每一帧都这样，原来的找板要求亮块不碰画面边，这些帧全部失败。操作者一直在 iPad 的同一侧，手机的位置前后只差几厘米，大部分时间只是转动手机。改法见 §3.3 板模式“改法”里“暂定位置”“板已知之后不必再看到整块板”“找板失败分原因”“两侧视角”四条，操作步骤见 §3.3“开始以后怎么拍”。

回放结果（命令同上，回放数据由 `dump_guide_testdata.py` 导出；验收项都用对应选项自动检查）：

| 会话 | 项 | 改前 | 改后 |
|---|---|---|---|
| 16:45（321 帧） | 找桨次数、看到整块板次数 | 101 次、15 次，失败 86 次原因不分 | 101 次、15 次；失败 86 次全是“板被画面边缘切掉” |
| 16:45 | 分出的桨的中线 | 15 条 | 97 条，其中 82 条是板被切掉的帧里在投影的板外形范围内分出的；方向差 20° 以上被丢掉的 0 条 |
| 16:45 | 第一次暂定位置 | 第 10.6 秒 | 第 4.0 秒（前 45 帧板是完整的；桌面高度第 3.1 秒才定下，之后完整看到板 4 次），这一帧就按 LiDAR 高度 96 mm 画框 |
| 16:45 | 中线法定下 | 没有 | 没有。80 条中线全在桨轴线的同一侧，视线斜率范围 0.22（要 0.25），最优高度与 20 mm 外的候选只差 0.16 mm（要 1.5 mm）；操作者没有换位置，按现在的判据定不下是对的。提示从第 4.0 秒起一直是“这一侧已看够。绕到桨的对面（隔着桨与现在相对的一侧）斜着看……” |
| 16:45 | 逐帧（`--board-scan`） | 319 帧里找到整块板 61 帧 | 同样 61 帧；另外 258 帧里 257 帧的原因是板被切掉；按回放结束时已知的板投影，248 帧在板外形范围里分出方向相符的中线 |
| 14:05（372 帧） | 暂定位置、中线法定下 | 第 9.4 秒、第 16.6 秒 | 第 4.3 秒、第 16.6 秒（定下的时刻与结果与改前相同） |
| 14:05 | 板中心与 ArUco 真值 | 0.1 mm | 0.1 mm（`--max-centre-err-mm 1` 通过）；板面高度差 2.8 mm；桨比板面高 106.5 mm，与改前相同 |
| 14:05 板外改近黑的模拟 | 暂定位置、中线法定下 | 第 9.1 秒、第 17.5 秒 | 第 4.3 秒、第 17.5 秒；板中心差 0.3 mm、桨比板面高 105.5 mm，与改前相同 |
| 9-22 没有板（1166 帧） | 认成板的次数 | 0 | 0（找了 385 次）；失败原因大部分是“亮块不像板” |
| 颜色模式（9-22 数据，不加 `--board`） | 输出 | — | 除用时和新加的板模式检查外与改前逐字相同 |

`--board-engine` 在 16:45 的数据上：引擎发出状态 111 次，第 1 步 10 次、第 2 步 101 次，带板外形的 104 次，第一次第 2 步在第 4.1 秒；在 14:05 的数据上第 2 步从第 4.5 秒、第 3 步从第 16.9 秒开始，“已定位”这句显示约 5 秒后换成覆盖图的提示。

叠加图（橙色是认出的板，黄色是暂定的框，绿色是中线法定下的框，下方是当时的步骤和提示）在 16:45 的第 27、32、50、95、125、200、300 帧和 14:05 的第 26、60、120、152、180、250 帧上看过：板的外形画在板上，板被画面底边切掉的帧里也对得上；暂定的框和定下的框都套住桨。例外是 14:05 的第 60 帧（第 7.5 秒）：板刚定下不久，板的外形比实际偏了约 5 到 8 mm（开头几帧桨挡住了板上边的白边，量出的板中心偏向下边），第 10 秒以后与板重合。这只影响画的线和找中线的范围，不影响暂定的框（框仍套住桨）。16:45 暂定的框按 LiDAR 高度（约 98 mm）画，桨在框里；按 14:05 的经验 LiDAR 偏低约 6 mm，所以框略偏低。

试过没有采用的一种改法：按拍摄时相机的位置给中线加权（相距 2 cm 以内的几条合算一条），让操作者停在一处时那一处的画面不压住中位数。这样 16:45 的会话第 14.5 秒就能定下，但得到的桨高是比板面高 96.5 mm，按 LiDAR 与 14:05 的经验推算应在 108 mm 左右；14:05 的会话提前到第 13.3 秒定下，桨高 102.0 mm，比不加权时的 106.5 mm 低 4.5 mm。只从桨的一侧、只改俯角时，分出的中线会随视角系统地偏，求出的高度偏低，所以没有采用，仍要求视角有足够的变化，提示让操作者绕到对面。

耗时（Mac 上回放，含读数据和桌面高度）：16:45 找 101 次共 0.83 秒，14:05 找 45 次共 0.19 秒，9-22 找 385 次共 1.6 秒。找板失败时要多数几次亮块里的标记，板被切掉时还要在板外形范围里找中线，所以比改前慢；手机上没有量过。

### 2.4b 实时采集：全部数据实时传到 Mac

设置里“采集时把全部数据实时发到 Mac”默认打开。后置路开始采集后，手机找 Mac，连上后把每一帧的画面、深度和每帧信息实时发过去；Mac 端边收边存成与手机本地相同格式的会话，同时用同一份 Core 代码找桨、统计视角覆盖，显示在“实时接收”页。连上之后手机的采集画面只留相机画面，右上角有一个视角覆盖图的小窗，下面一行字说明这一帧为什么计入或不计入；点一下画面可以调出卡片。6 秒内连不上就退回原来每秒 10 帧 JPEG 的实时流。手机本地照常保存，作保底。

画面有两种发法，由设置里“实时发送的视频先压缩（HEVC）”选择，默认压缩（Andy 2026-09-21 定）：

| | 压缩（默认） | 未压缩 |
|---|---|---|
| 数据量，4K 30 fps | 约 12 MB/s | 约 380 MB/s |
| 通路 | 优先数据线，2 秒内没有数据线就走 Wi-Fi | 只能走数据线 |
| Mac 端的 `raw/video.mov` | 收到的 HEVC 原样写入 | Mac 压成 ProRes 422 HQ |

做法、包格式和检验结果见 DESIGN.md §13.4 与 §13.6。

2026-10-03 起（Andy 定，DESIGN.md §13.35）：

- 画面只编一遍：手机本地的 `raw/video.mov` 与推流共用一个 VideoToolbox 编码会话，压好的样本原样写本地文件、原样发给 Mac，两边是同一份码流（HEVC，约 50 Mbps，1 秒一个关键帧，不用 B 帧，与原来相同）。推流收不下某一帧时，推流这边之后等关键帧，并请编码器提前出一个；本地文件不受影响，反过来也一样。
- 深度发压缩后的字节（与 `raw/depth.bin` 同一种存法，只压一次，本地记录与推流共用）。帧信息里有 `depth_codec`（`zlib` 或 `none`）、`depth_raw_len`，置信度同理；`LiveBegin.live_protocol` 为 2。Mac 端把收到的字节原样写进 `depth.bin`，只为找桨、`frames/` 与实时建模解压一次；`depth.bin` 与 `depth_index.jsonl` 的格式不变。旧版手机发未压缩深度，Mac 照收；新版手机发给旧版 Mac 则 `frames/` 写不出、`depth.bin` 会是压了两遍的内容，两端要一起更新。
- 假手机 4K 30 fps：深度压缩后推流约 7 MB/s，原来约 11 MB/s。
- 每帧信息的 JSON 只序列化一次，在 ARKit 回调之外做。
- 手机约每秒随帧发一次回调计时的简要（`timing`），Mac 实时接收页多一行“手机回调（最近一秒）：中位、最长、超过 33 ms 的帧数、积压中位”；这个键不写进 Mac 的 `video_frames.jsonl`。

没有手机时的检验：

```
app/PropScan/Core/Tests/run_live_replay.sh <会话目录> [载入帧数=60] [发送帧率=30] [总共发送帧数] [hevc|raw，默认 hevc] [zdepth|rawdepth，默认 zdepth] [本地 .mov 路径]
```

第 6 个参数选深度发法：`zdepth` 与新版手机相同，`rawdepth` 模仿旧版手机。hevc 发法与新版手机一样只编一遍；给出第 7 个参数时，同一次编码的样本另外原样写进这个文件，用来核对本地文件与 Mac 收到的帧数一致。
纯逻辑的自测：`app/PropScan/Core/Tests/run_payload_check.sh`（共用 JSON、深度只压一次、计时汇总、只编一遍时两方各自收帧，26 项，另用 Python 核对压缩格式）。

先打开 PropScanMac。它把已录好的会话的帧按实时采集的协议和速率发过去，会在导入文件夹里留下一个 `live_selftest_<时间>` 会话，检查完可以删。2026-09-21：未压缩发法 450 帧 15 秒，379 MB/s，发送端零丢帧，Mac 端丢 1 帧；压缩发法 450 帧 15 秒，12 MB/s，两端零丢帧，Mac 存出的 HEVC 视频 450 帧都能解码。

### 2.5 会话文件传输与测速

采集结束后，在 iPhone 的会话列表里点“传到 Mac”，整个会话文件夹（含 `raw/`）经网络传到 Mac 端的导入文件夹，Mac 端逐文件核对 SHA-256，两端都显示速度和实际用的网络接口。会话列表底部还有“只测速”：发送 4 GB 空数据，Mac 端不保存。

- 线路：与实时流共用 TCP 端口 47015 和 Bonjour 服务 `_propscan._tcp`。Mac 端按连接开头的 4 个字节区分，`PSCN` 是实时流，`PSXF` 是文件传输，后者由 `FrameReceiver` 交给 `TransferReceiver.adopt`。设置里填了 Mac 地址时直接连这个地址和端口。
- 为什么共用：最初另开了端口 47016 和服务 `_propscanxfer._tcp`，Mac App 里发布第二个 Bonjour 服务时被系统拒绝，错误是 `NWError -65555 NoAuth`；`Info.plist` 里声明了这个服务、去掉点对点选项、重新向系统登记 App 都没有用，原因没有查清。共用之后手机端也不需要新的权限声明。
- 没有复用实时流的帧格式：`StreamParser` 每个包都要搬动整块缓冲，高速时它自己是瓶颈。这里接收端按流写盘，不在内存里拼整包。
- 包格式：`magic "PSXF"(4B) | kind(1B) | header_len uint32 LE | payload_len uint64 LE | header JSON | payload`。kind 1 开始、2 文件、3 校验、4 结束。结束后接收端回一个 `TransferAck`。
- 通路的选法：Bonjour 结果里有有线接口时，手机端先逐个指定有线接口去连（名字以 `en` 开头的排前面，每个最多等 5 秒），再试“只禁 Wi-Fi 与蜂窝、由系统选”，没有打开“只用数据线”时最后退回不加限制。这样做的原因见下面的真机结果。
- 路径安全：接收端拒绝绝对路径、`..`、空段和反斜杠，会话名只能是单级名字。

回环自测：

```
app/PropScan/Core/Tests/run_transfer_loopback.sh [大文件的 MB 数，默认 1024]
```

2026-09-21 在这台 Mac 上运行全部通过，最初 7 项，当晚补上内存峰值一项后是 8 项。回环传文件夹（读盘、两端各算一遍 SHA-256、写盘）约 1000 到 1340 MB/s，纯测速约 3000 到 3500 MB/s，都在 10 Gb/s 数据线的上限附近或以上，所以这份代码在 Mac 一侧不会成为瓶颈。回环速度不代表 Wi-Fi 或数据线的速度。

同日还对运行中的 PropScanMac 做了一次实际收发：用一个命令行发送端经 Bonjour 找到 App，纯测速 2 GB 得到确认，传一个小文件夹后内容逐字节相同，并出现在导入文件夹里；之后用 `pipeline/tools/send_session.py` 发 3 帧，确认实时流在共用端口上照常工作。测试留下的两个文件夹已删除。

真机结果（2026-09-21，iPhone 17 Pro Max，雷电 4 数据线，没有开个人热点；纯测速，发送 4 GB 空数据）：

| 通路 | 结果 |
|---|---|
| 不加限制，系统自己选 | 选了 Wi-Fi（`en0`），平均 39 MB/s，0.31 Gb/s |
| 只禁 Wi-Fi 与蜂窝，由系统选 | 一直停在准备阶段，Mac 端没有收到连接 |
| 指定有线接口 `en2` | 两次分别是 696 MB/s（5.57 Gb/s）和 612 MB/s（4.90 Gb/s）；Mac 端记录的是 697 与 612 MB/s，经 `en44` |

由此确定：第三方 App 不开个人热点也能经数据线上的网络传数据，但必须指定接口；手机在 Bonjour 结果里同时看到 `anpi0` 与 `en2` 两个有线接口，能用的是 `en2`。系统报告这根线的链路速度是 10 Gb/s。无压缩 4K 30 fps 需要约 373 MB/s，这条通路有约 1.6 到 1.9 倍的余量；4K 60 fps 需要约 746 MB/s，不够。这些是纯网络速度，不含手机读盘和算校验。

真机上发现的一个缺陷（已修）：第一次传真实会话，5 GB，传到 3.42 GB 时手机 App 被系统终止。原因是发送端从文件读出来的数据是延迟释放的，发送循环所在的线程在整次传输结束前不会清理，已发送的数据全部留在内存里。纯测速发的是同一块空数据，所以没有暴露。回环自测里做了前后对照：传 2 GB 时修改前内存峰值约 1.8 GB，修改后约 60 MB；自测现在多一项“内存峰值不随传输量增长”。同时给接收端加了 20 秒没有数据就主动断开的检查，因为手机 App 被终止后 Mac 端没有收到断开通知，一直停在接收状态。

排查用的日志：手机 App 写 `Documents/Logs/app.log`，可以用 `xcrun devicectl device copy from --domain-type appDataContainer --domain-identifier com.andy.PropScan --source Documents/Logs/app.log` 从 Mac 上直接取回；Mac App 的接收日志同时写到 `~/Documents/PropScan/PropScanMac.log`。

## 3. PropScan（iOS 采集端）

### 3.1 装到真机

1. 用 Xcode 27 beta 打开 `PropScan.xcodeproj`。
2. 目标 PropScan → Signing & Capabilities：勾选 Automatically manage signing，Team 选 Andy 的 Apple ID（`project.yml` 已写 `DEVELOPMENT_TEAM: ""`，与 PropellerWorkbench 相同；若 Xcode 提示 Bundle ID 冲突，把 `PRODUCT_BUNDLE_IDENTIFIER` 改成任意未用过的字符串）。`PropScanCore` 目标同样自动签名。
3. 用数据线连 iPhone，或在同一 Wi-Fi 下用无线调试；设备列表选 Andy 的 iPhone，按 Run。
4. 第一次运行 iPhone 会提示「不受信任的开发者」：系统设置 → 通用 → VPN 与设备管理 → 信任该 Apple ID。
5. App 第一次启动会请求相机权限与本地网络权限，两个都要允许。本地网络权限拒绝后 Bonjour 找不到 Mac，只能在设置里手动填地址。

免费 Apple ID 的签名 7 天过期，过期后重新 Run 一次即可。

命令行装机（2026-10-25 起可用，不必开 Xcode；手机用数据线或同一 Wi-Fi 配对即可）：

```
cd app/PropScan
xcodebuild-local device -project PropScan.xcodeproj -scheme PropScan -configuration Debug -derivedDataPath build -allowProvisioningUpdates build
xcrun devicectl list devices            # 取 Andy's iPhone 的 UDID
xcrun devicectl device install app --device <UDID> build/Build/Products/Debug-iphoneos/PropScan.app
```

装完手机上正在运行的旧版要退出再打开。

### 3.2 连接 Mac 端

- 自动：iPhone 与 Mac 在同一 Wi-Fi，Mac 端 PropScanMac 发布 Bonjour 服务 `_propscan._tcp`，App 开始采集时自动查找并连接。连接状态显示在采集画面顶部「流：…」一行。
- 手动：设置 → Mac 端连接 → 填 Mac 的 IP 与端口。默认端口 47015，与 Mac 端监听端口相同（两端都取 `PropScanStream.port`）。
- 断线后每 2 秒重连一次；重连成功先补发 `session_start` 包，Mac 端据此重新建会话。
- 网络慢时发送队列最多积压 2 帧，超过就丢新帧，丢帧数显示在画面上。写盘不受影响。
- 不想传的话，设置里关闭「实时流」。

### 3.2a 结束采集与收尾页（2026-09-26）

点击“结束采集”立即进入独立流程页，依次等待相机与定位停止、普通帧保存、原始视频/深度/运动记录关闭、最终覆盖保存、原始实时传输确认、普通实时流发送和收尾清单保存。步骤按真实回调更新：成功绿勾、失败红叉及原因、未启用显示“已跳过”；全部返回结果后才能点“完成”返回，页面不自动关闭。

Mac 接收确认不代表重建完成；普通实时流只有发送完成回调，不能当成 Mac 保存确认。失败时仍继续后续安全清理，本地 `capture_finish.json` 留下各步结果。网络失败提示保留本地文件、稍后传输。

iOS 编译、收尾顺序、真实视频/深度文件及本机普通实时流检查通过；模拟器查询/截图超时，页面视觉及手机实际采集待验证。复现命令和完整边界见 `notes/review/2026-09-26_PropScan结束采集流程.md`（仓库根目录）。

### 3.2b 移除手机绿点预览（2026-09-26）

按 Andy 对预览开销的反馈，移除后置画面的绿点、累积点计数及其后台累积逻辑。原先每帧做深度反投影和 2 mm 体素去重，最多缓存 40 万点；预览每 0.3 秒检查并在点数变化时重建点几何。现在这些计算、缓存和点几何提交均不执行。

相机预览、桨框、标记板轮廓和视角覆盖继续保留；帧录制、深度保存、传输及结束流程不变。iOS Debug 通用模拟器编译通过；尚未安装手机，帧率、内存及功耗的实际改善未测量。

### 3.3 采集步骤

桌面模式（后置路，现在用的方式）：

1. 桨平放在有颜色的桌面上，放在桌角或小凳子上，能绕着走大半圈；桨周围一个半径之内不放东西。
2. 新建会话，填型号（要有直径，例如 APC 11x5 Sport），“桨的摆放”按实际选不垫高或垫高，“标记板”选不用，开始采集。
3. 横着拿手机，让桨顺着画面长边。先从上方对着整支桨，等框线出现；画面清楚后点「锁定曝光」（2026-10-05 起只锁曝光与白平衡，对焦保持自动，见 §3.7）。
4. 按画面底部的覆盖图和提示绕拍，由高到低三圈，每圈约半分钟；桨垫高时再加一圈平视的。整支桨留在框线里，画面上出现“移动太快”时放慢。竖着拿手机时，桨横在画面短边方向，11 英寸的桨要退到约 0.5 m 才放得下，这已经超过“太远”的界限，这时提示会要求把手机转 90°。
5. 覆盖图要求的各环都变绿，或够不到的方向之外都变绿，按「结束采集」。正面朝上采一个会话，翻过来再采一个。翻过来放不稳时可以在桨毂下面垫东西，让两片桨叶悬空。首选比桨毂小、高度约 10 mm 的东西，软件按贴着桌面处理，精度不受影响。也可以垫高的东西，例如瓶子或罐子（2026-09-22 起支持，同日用碘伏瓶做过一次真机采集，见 DESIGN.md §13.14）：手机端用 LiDAR 量桨心附近比桌面高多少，超过 25 mm 就把找桨、框线和覆盖统计都放到那个高度上，但 LiDAR 对架高的桨量得偏低约 25 mm，框线会画在桨下方，覆盖统计仍能用，待改；电脑端由 Vision 掩码求出高度，把支撑物在画面里占的区域当作不是物体。代价是 r/R 小于支撑物半径的站位量不了（可乐罐半径 33 mm，11 英寸的桨约到 r/R 0.25）。用贴着桌面采的数据模拟垫高 60 和 120 mm、遮掉半径 15 和 35 mm 的支撑物，四次运行弦长对 UIUC 中位 3.4% 到 5.2%、桨叶角 0.6° 到 1.6°，与不垫时同一份数据多次运行之间的差别相当。模拟里没有真的罐子，Vision 遇到罐子怎么分、LiDAR 在金属罐顶上准不准都没有试过；建议用红色的罐子，罐顶盖一张有颜色的纸或便利贴。桨绕展向稍微歪一点没有关系，两叶平均后会抵消，但采集过程中不能晃动。

桌面上有 iPad 显示的标记板时（2026-09-23 起，未经真机验证）：

1. iPad Pro 13 英寸装同一个 PropScan（Xcode 里设备选 iPad，按 Run）。在 iPad 上打开 App 直接显示标记板：板外黑色，中间是 8×6 个 22 mm 的 ArUco 标记，含白边 230×174 mm。板外颜色读 `board_ipad.json` 的 `display.background_rgb`，2026-09-23 由中灰 128 改为黑：当天第一次试采里灰色的桨在中灰底上分不出来，黑底与灰色桨的对比最强，也不发光；标记四周有 6 mm 白边，黑底不影响 ArUco 检测（§4.7b 的渲染核对）。左上角的相机图标进原来的采集主界面，主界面的“标记板显示”回到板。
2. 把 iPad 横过来，在控制中心打开屏幕方向锁定，再平放在桌上。采集中界面转向会让板相对桨转 180°，这次会话就不能用。竖屏放不下整块板，界面会用红字提示横过来。
3. 第一次用这台 iPad 时核对尺寸：轻点屏幕，板上方和下方的板外区域出现面板（4 秒没有操作自动收起，再点一下也收起）。首选面板里的“银行卡核对”：换成一页白底的核对图，把一张银行卡（ISO/IEC 7810 ID-1，85.60 × 53.98 mm，公差约 ±0.13 mm，即 0.15%）平放进黑框，卡边落在两条 ±0.5% 的红框之间就不用改；卡明显比黑框大说明每 pt 毫米数偏大，按比例改小，反之改大。这比尺子准：尺子读数误差约 0.5 到 1 mm，量 100 mm 就是 0.5% 到 1%，2026-09-23 Andy 用尺量 100 mm 校准线读到 99 mm 就是这种量法本身的误差。用尺子的话量核对页下方的 200 mm 刻度或板本身（黑白格区域 218 × 162 mm，含白边 230 × 174 mm），距离长相对误差小。要改就把量得的长度填进“校准线量得”按“按量得长度修正”，或直接改“每 pt 毫米”；这个值存在 iPad 上，“恢复机型默认”回到按机型算的值（264 ppi 的 iPad 是 0.19242，iPad mini 是 0.15583）。2026-09-23 傍晚 Andy 用银行卡核对通过（卡边在两条红线之间），尺子读到差 0.5 mm，这在尺子读数误差之内，不改；比例尺误差最多 0.5%，只让弦长和半径同比例变，角度不变，先按机型默认采集，重建后看 `compare.json` 里量得半径与标称的差作核对。面板下方写着识别出的机型（Andy 的 iPad Pro 13 英寸 M5 报 `iPad17,4`，2026-09-23 真机确认识别为 264 ppi）；红字“未识别机型”时一定要核对。板放不进屏幕时界面中间有红字，不会自动缩小板。
   苹果给配件厂商的尺寸图（https://developer.apple.com/accessories/dimensional-drawings/ ，iPad Pro 13-inch (M5)，图纸日期 2025-12-08；M4 同样数字）标的有效显示区（DISPLAY ACTIVE AREA）是 265.19 × 199.14 mm，整机 281.58 × 215.53 mm。按 2752 × 2064 像素折算，像素间距 0.09636（长边）到 0.09648 mm（短边），即 263.3 到 263.6 ppi；按 264 ppi 画的板比它小 0.16% 到 0.28%，100 mm 校准线实际应显示为 100.2 到 100.3 mm。图纸里的有效显示区是否恰好等于像素阵列（还是带一点余量）苹果没有说明，所以 App 默认仍按苹果规格页的 264 ppi，这 0.3% 以内的差别只影响弦长的比例尺，不影响角度。下载的图纸放在 `notes/datasets/apple_dimensional_drawings/`（不进 git）。
4. 亮度默认 0.7，在面板里调；拍出来标记发白或有反光时调低。这个界面里屏幕常亮，离开界面或切到后台时恢复原来的亮度。
5. 桨或垫桨的瓶子放在板中央，叶尖可以伸出板外，四周的标记要露出来。采集中 iPad、桨和支撑物都不能动。面板只出现在板外区域，不盖住标记；采集中不要改面板里的数值。摆放前先按面板里的“锁定”（2026-09-23 加，Andy 发现往屏幕上放东西会触发触控）：锁定后轻点屏幕不再弹面板，左上角变成锁，长按 2 秒解锁。更稳的办法是系统的“引导式访问”：设置 → 辅助功能 → 引导式访问 打开；在标记板界面连按三次顶部按钮，选项里关掉“触控”，按“开始”，整块屏幕就完全不响应触控，也不会被边缘手势拉出控制中心；再连按三次顶部按钮输入密码结束。App 内的锁定只拦 App 自己的轻点，拦不住系统边缘手势。

支撑物的要求（2026-09-23 深夜定，Andy 定的原则：使用者自行选支撑物，程序自己求高度，不让使用者量尺）：

- 高度：桨的中间离板面 60 到 150 mm。低于 60 mm 平视圈拍不到桨的下面；高于 150 mm 容易晃，手机端和电脑端求高度的范围也只到 300 mm。
- 粗细：顶面直径不超过 50 mm，桨下面 45 mm 以内的一段不超过 60 mm。支撑物在画面里占的区域按看不到处理，r/R 小于支撑物半径的站位量不了（11 英寸桨上 25 mm 半径对应 r/R 0.18）。碘伏瓶（盖 25 mm、身 40 mm）可用。
- 顶面要平，桨要放稳、放正：桨相对板面绕展向倾斜 1° 会让两叶桨叶角一个加 1°、一个减 1°，平均值不变但两叶之差变大，站位会被标为不可信。
- 位置：放在板中央，偏离不超过 20 mm；采集中不能动。
- 颜色不限，玻璃、带标签的瓶子都可以（板模式按"应有的画面"找物体，不靠颜色）；不要用透明到能看见板面图案的东西。
- 高度不用量：手机端从低角度看桨的上沿和下沿定桨的中间高度（2026-10-03 起，原来按 LiDAR 与中线一致性），电脑端按掩码求、LiDAR 与一致性核对（README §4.7b、DESIGN.md §13.34）。
- 细柱、反光的支撑物（2026-10-03 起，Andy 定翻面时用镀铬笔帽：高约 6 到 7 cm、直径 10 到 12 mm、带金属夹子，插在毂孔里）可以用，做法见 DESIGN.md §13.36：
  - 手机端：正前方的竖线在桨心两边 0.22R 以外，笔帽本身碰不到；一端看时笔帽正好在近处叶尖的后下方，离桨轴 25 mm 以内、比中间高度低 8 mm 以上的 LiDAR 点不算桨。镀铬面的颜色是周围的倒影，“饱和度低于 70”排除不了它，靠的是这两条和“背景处不能是前景”。
  - 电脑端：支撑物半径对细柱另有一套量法（跨过 5 mm 以内的掩码缺口，宽度 6 mm 起算）；镜面在板判据里大半看成屏幕、掩码断开，原来量不出、按 35 mm 遮掉，现在按量得的半径加 4 mm 遮。
  - 限制：桨毂要在板中心附近（沿展向偏离 15 mm 以内），否则正前方内侧的竖线会落到毂和笔帽上；镀铬面在 iPad 玻璃里的倒影没有处理；没有真机笔帽的整圈采集：电脑端在 9-23 碘伏瓶数据上回归（结果逐字节相同），细柱的量法在模拟和 10-03 13:08 那份 53 秒的笔帽会话上试过（量得 9.2 mm，含夹子；改前量不出、按 35 mm 遮）；一端视角在真机上还没有一次有效测量。
- 桨放歪（2026-10-03 起）：只靠毂孔口架着时常歪几度。手机端正前方按各竖线中点拟一条斜线，桨绕弦向歪 6° 以内都能量（原来 4° 起就判为不一致、永远不通过），量得的倾斜写进 `coverage.json` 的 `board.views.front_tilt_deg`；电脑端在 `compare.json` 的 `meta.prop_tilt` 估计绕弦向、绕展向两种倾斜（§4.7b）。能放平还是放平：绕展向歪 α 时两叶桨叶角一个加 α、一个减 α，平均不变，但两叶之差变大。
6. iPhone 新建会话，“标记板”选“iPad 显示的标记板”（App 记住上次的选择），“桨的摆放”按实际选“不垫高”或“用细长物体垫高”（写进 meta.json 的 `support`；2026-10-03 起，Andy 定：没有纸质标记板，新建会话页不再有“摆放方式”一项，早期专用支架方案停用。起因是同日反面采集时“支架加标记板”被误选，手机整场不找桨）。这样 meta.json 的 `pose_source` 写 `board`，`board` 写 iPad 板的规格（8×6，22 mm，间距 6 mm，白边 6 mm，`name` 为 `ipad13_8x6_22mm`）。必须填型号（含直径，如 APC 11x5 Sport）：打开这个开关而型号里读不出直径时，“开始采集”不可按，旁边红字写着“用标记板时必须填型号（含直径），手机端和 Mac 端都要用直径”。手机端板模式的框按标称半径画，Mac 端的站位与 c/R 按标称直径算；9-23 的试采就是没填型号。开始以后按下面“开始以后怎么拍”的步骤。
7. Mac 端照常点“开始重建”，`reconstruct.py` 按 meta.json 自动改用标记板位姿（§4.7b）。

开始以后怎么拍（2026-10-03 起改为三个视角，原来第 2 步要绕到桨的对面，桌子靠墙时做不到；手机采集画面和 Mac 实时接收页都按步骤提示，写着“第 N 步（共 4 步）”；手机连上 Mac、卡片收起以后，第 1、2、4 步的提示显示在手机画面左下角）：

1. 第 1 步，正上方：找板、看清桨。手机横着拿，站在桨的一侧，把手机举到桨的正上方，离 iPad 屏幕约 40 到 50 cm，镜头朝下，让整块标记板的四条边都在画面里。程序认出板时，板的边上画一圈橙色细线；完整看到板 4 次后出现框（位置暂定，高度先按 LiDAR）。继续在正上方拿稳，整支桨留在画面里，画面上青色的线是程序分出的桨；提示里“已分出 N/6 次”数到 6（其中至少 3 次是从正上方附近，仰角 60° 以上看的）就进入第 2 步。找板不再要求先量出桌面高度，桌上东西多也能开始。
2. 第 2 步，蹲低，从桨的正前方看一次。不用绕到对面，也不要求看见板。2026-10-04 Andy 定：定位只用正上方和正前方两步（正上方给展向和桨心的水平位置，长度按型号里的直径；正前方给中间高度），正前方通过就定下；下面“之二，一端”那一步默认不再要求（三份真机数据里一端一次都没量成），代码留着，回放加 `--require-end` 可以打开作对照。
   - 之一，正前方：站到桨的正前方，桨横在你面前，你对着一片桨叶的中段、与桨垂直（自己这一侧就行）。蹲低，让手机只比桨略高（镜头仰角约 5° 到 15°；16° 以上量的不算数），离桨约 30 到 40 cm，两片桨叶都在画面里，拿稳 2 秒。画面上青色竖线是程序找到的桨的上沿和下沿，没找到时画的是程序在找的范围；最近 20 秒内累计 4 次量到的中间高度相差不到 5 mm 就通过（2026-10-03 晚起，原来要 3 秒内连续 4 次）。没通过时提示按竖线上失败最多的原因说（颜色分不清、只找到一边、贴着别的东西、没认出桨叶）。
   - 之二，一端：走到桨的左端或右端，沿着桨的长度方向看过去，一端正对着你。蹲得更低一点（仰角约 5° 到 15°），离桨心约 30 到 40 cm，拿稳 2 秒；最近 20 秒内累计 3 次量到的中间高度和宽度各相差不到 6 mm 就通过（2026-10-03 晚起，原来要 3 秒内）。正前方通过后，在一端的位置上（提示写“一端位置对了”）累计 15 秒仍没量到，就按正前方的结果定下（中间高度与桨心用正前方的，没有一端的宽度），提示“一端没量到，按正前方的结果定下，继续采集”，`coverage.json` 的 `board.views` 记 `end_timed_out`、`end_attempts`、`end_dwell_s`；等待中的提示写着还要等几秒。
   - 提示会说现在太高或太低（写出现在的仰角）、往左还是往右绕几度、离得太远，或者位置对了但没找到上下沿。两个都通过（加上第 1 步）才定下；定下的框在桨的中间高度上。
3. 第 3 步，绕圈采集。提示变成“已定位。现在可以自由绕圈采集，按覆盖图走”后，按上面桌面模式的第 4、5 步绕圈：由高到低三圈，每圈约半分钟，整支桨留在框线里。绕低圈时，相机在正前方附近、仰角 20° 以下的画面程序还会继续量桨的上下沿，最近几次的中位数与现在的高度差 3 mm 以上就改，覆盖统计按新位置重算。
4. 第 4 步，测厚度（2026-09-28 加，§3.5c）。四环都够了以后提示进入这一步。走到桨的侧面，正对桨的中段、与桨垂直，退到整支桨都在画面里；手机从比桨略高处（仰角约 5°）慢慢抬到约 47°（2026-10-05 起；原来到 33°），再慢慢放低，来回几次，每竖向抬过一次或放低一次算一段，横着绕过或停着不算（2026-10-08 起）；提示只在这一侧还缺的仰角范围里来回；然后绕到桨的对面做同样的事。覆盖图外圈的两段青色弧是这一步的格子，提示会写这一侧和对面还缺哪一段仰角。
5. 一直停在第 2 步时：看提示里的仰角和方位，蹲得再低一点，正对桨叶中段或桨的一端；桨后面不要紧贴着灰色的东西。位置暂定时覆盖统计照常进行，只是框按 LiDAR 或正前方量的高度画。

第 1 步的提示与原因：

| 提示开头 | 原因 | 怎么做 |
|---|---|---|
| 镜头朝下 | 镜头没有朝向桌面 | 镜头朝下对着板 |
| 画面里没有像标记板的亮块 | 画面里没有够大的亮块 | 确认 iPad 显示着标记板、亮度够，镜头对着板 |
| 画面里的亮块不像标记板 | 亮块的大小、形状或亮暗比例不像板，里面也没有几个标记 | 从桨的正上方约 40 到 50 cm 对着整块板 |
| 标记板被画面边缘切掉了 | 亮块里有标记，但碰到画面边 | 后退一点或抬高手机 |
| 标记板被挡住了一部分 | 亮块里有标记，但比板小 | 手和别的东西从板上拿开，桨和瓶子放在板中央 |
| 认出的亮块比标记板大 | 板和旁边白色的东西连成一片 | 板旁边不放白色的东西，iPad 上板外应是黑色 |
| 看不清板上的标记 | 亮块大小、形状像板，但数不出够多的标记 | 拿稳、等对焦清楚，板上不要有反光 |
| 手机离板面只有约 N cm，太近 / 约 N cm，太远 | 找板失败时手机离板面不到 28 cm 或超过 70 cm | 抬高或靠近到约 40 到 50 cm |

太近、太远按手机离板面的高度判断，不按认出的亮块大小：亮块投到板面上量的是毫米，与距离无关。

2026-09-23 第一次带板的真机试采（会话 `20260923_140515_rear_prop`：iPad 平放，板外还是中灰；板中央一个绿瓶红盖的小瓶上架着灰色 APC 11x5 Sport，桨比板面高约 106 mm（§2.4）；深棕色木桌，桌上杂物多；没填型号）：手机端实时找桨全程没有定住，`coverage.json` 里找桨 133 次、成功 75 次、没有定位，所以框和覆盖图一直没有出来。原因是两种颜色判据都假设桌面是单一颜色、桨是唯一的中性色物体：黑白板让饱和度判据直接跳过（范围内饱和度中位 26 到 38，低于 40 的门槛），色度判据把板当成桌面、把棕色桌面当成物体，掩码反了。

改法（手机端与 Mac 端实时接收，Core 的 `CaptureGuide.swift`，“板模式找桨”一节）：会话的 `pose_source` 为 `board` 时不用颜色判据，改按板找桨。

- 找板：画面里最亮的一大块是板，白格、白边和间隙连成一片，黑格是其中的洞。亮度阈值从最亮处往下试几档，桨把白格分成几块时把拼上去仍不超过板大小的亮块并进来；凸包投到水平面上，外接矩形两边要是 230×174 mm 的 85% 到 112%，亮的部分占凸包的 25% 到 85%，凸包不碰画面边，凸包里还要有至少 12 个四周被亮格围住、大小像一个标记的暗块。
- 板面高度：同一个图形投到不同高度的水平面上是以相机为中心的位似，按板的已知尺寸反推板面高度，多帧取中位数，不依赖 LiDAR 在屏幕上的读数。
- 桨心：默认在板中心的正上方，半径用型号的标称半径。所以桨或瓶子一定要放在板中央。
- 方向：板周围亮度介于黑格与白格之间、饱和度低的像素是桨（瓶子是彩色的不算），取最大一块并加上与它共线的块，沿长轴分段取中线。
- 高度（2026-10-03 起）：从低角度看桨的上沿、下沿，投到过桨轴的竖直平面上取中点，得桨的中间高度（DESIGN.md §13.34）。LiDAR 只用来找出桨在画面的哪一段，高度由轮廓算。定下时的水平位置是板中心加上各条中线在这个高度上的垂向偏移。原来的中线一致性只在定下时算一次，写进 `coverage.json` 作核对；它求得的高度偏向桨的上表面（9-23 两次会话比低角度量的高 4 到 6 mm）。
- 暂定位置（2026-09-23 晚改，原来要 LiDAR 5 次加中线 5 次或板看到 60 次，16:45 那次到第 10.6 秒才有）：完整看到板 4 次、板中心一致就给，桨心取板中心。板面高度按板的尺寸反推出 3 个值之前，先用 LiDAR 定的桌面高度。高度：板定下的那一帧就在板中心上方量一次 LiDAR，量到了就按 LiDAR（九成分位，多次取中位数，减 5 mm），量不到（桨贴着板）按贴着板面。方向：分出 3 条以上中线时按中线，之前按板的长边。之后 LiDAR 高度变了 3 mm 以上或中线方向变了 2° 以上就更新框。覆盖摘要后面写着“位置暂定”。中线法定下后替换，覆盖统计按新位置重算。
- 板已知之后不必再看到整块板（同日晚加）：每一帧把已知的板外形按当前相机投到画面里，在放大 1.4 倍的范围里找桨的中线，LiDAR 高度也照样量。为了不把桌上的笔、线当成桨，这样分出的中线方向要与已有中线相差 20° 以内（按现在用的桨高投到水平面上比较）。
- 找板失败分原因：看不到亮块、亮块不像板、板被画面边缘切掉、板被挡住一部分、亮块比板大、看不清标记。“是板，只是被切掉、挡住或连上别的东西”要求亮块里数得出 12 个以上像标记的暗块（16:45 被切掉的板数到 9 到 41 个，一成分位 20；9-22 没有板的会话里别的亮块数到的九成分位是 15 到 23，提示偶尔会说错原因，但不会认成板）。各原因的次数写进 `coverage.json`。提示见上面“开始以后怎么拍”的表。
- 两侧视角：按拍摄时相机在桨轴线的哪一侧（视线斜率绝对值 0.15 以上算一侧）统计保留的中线，一侧占两侧合计 35% 以上且至少 4 条算看够。中线法的离散取中位数，同一处拍的画面占一半以上时换高度离散几乎不变，所以另一侧要占到相当的比例；提示按这个告诉操作者还缺哪一侧。14:05 的会话所有中线都在同一侧，靠从斜上方移到正上方的变化也定下了，所以“看够两侧”不是定高的硬条件，只是提示。
- 限制：桨心不在板中心时，框沿展向会偏；桨的亮度接近黑格或白格（黑色、白色的桨），或者桨是彩色的（饱和度 70 以上）时分不出中线，只能用暂定位置（2026-10-10 起：按 70 找不到时按桌面饱和度的 0.7 放宽一次再找，不超过 200，见下一段）；整块板从来没有完整进过画面时找不到板；只在原地转动手机时中线法定不下；只用 9-23 的两份真机数据（14:05、16:45）和 14:05 改成黑底的模拟检验过，未经真机验证。回放结果见 §2.4。

Mac 端重建流水线的找桨与逐帧掩码在板模式下也已改为按“与应有的屏幕画面不同”判断（同日，`propscan/board_mask.py`，见 §4.7b“板模式找桨与逐帧掩码”），不再只靠颜色。

暖色灯光（2026-10-10）：10-09 夜里的真机会话里暖色灯光把灰色桨叶照成黄褐色（像素 RGB 117、100、48，饱和度 126 到 149；10-04 日光下 59），“饱和度低于 70”把桨叶整体排除，213 次只分出中线 4 次，正上方一直没通过，按板重新锚定没有启动，框跟着 ARKit 漂。改为：按 70 找不到时，取板外形与放大 1.4 倍范围之间（主要是桌面）亮度在桨的范围里的像素的饱和度中位数 s，上限改为 min(200, 0.7 s) 再找一次（`BoardDetector.maxPropSaturationRelaxed`、`propSaturationOfTable`；桌面像素不足 200 个或新上限不比 70 高时不找）。日光下的行为不变（10-04 米色桌面 86，0.7 × 86 = 60，不放宽）。分出的中线带着用的上限（`PropLineSighting.satCap`），低角度量上下沿的 `ProfileSampler.maxSaturation` 按已分出中线里的最大值放宽，`coverage.json` 的 board 一节加 `prop_sat_cap`。回放：10-09 会话中线 3 → 65 次，正上方 2.3 秒、正前方 8.9 秒定下，重新锚定 177 次；10-04 会话逐行相同。不需要数据的检查加 3 项合成小图（日光与暖光两种颜色、封顶）共 101 项；板模式回放另报“暖光下放宽饱和度上限后分出 N 次”，`--board-trace` 每行加 `line_sat_cap`。记录 `notes/workflow_lab/2026-10-10_warm_light_prop_line/REPORT.md`。

支架模式：

1. 桨装在支架上，水平放置，标记板在底板上可见。
2. 新建会话，填型号、选路别，开始采集。桨面处理一项已去掉：正常采集不处理桨面，`meta.json` 的 `surface_prep` 一律写 `none`；做过处理时写在备注里。等画面显示「追踪正常」。
   后置路：手机到了 20–30 cm 的工作距离、画面对焦清楚之后，点「锁定曝光」，之后帧间亮度不再变化（对焦保持自动，内参逐帧记录）。
3. 手机距桨 20–30 cm，缓慢绕桨走三圈，每圈看画面上的「建议路径」提示，走完一圈按按钮切到下一圈：
   - 第 1 圈 上圈：相机俯视，约 +30°。
   - 第 2 圈 平圈：相机与桨面齐平。
   - 第 3 圈 下圈：相机仰视，约 −25°，仍高于支架底板。
4. 三圈都要做。流水线自测表明：桨叶下表面只有从下方拍才能观测到，缺下圈时后缘会多出约 0.45 mm 的假边，桨叶角偏大 1 到 2 度。
5. 后置路查看相机画面并按建议路径补拍；桌面模式另有桨框与视角覆盖提示。前置路屏幕朝外，看 Mac 端实时画面取景。手机绿点预览已移除。
6. 按「结束采集」，等它写完再退出。

### 3.4 实现约定

- 会话文件夹在 App 沙盒 `Documents/Sessions/<session_id>/`。`session_id` = 本地时间 `yyyyMMdd_HHmmss` + 路别 + 型号（非字母数字替换为下划线），由 `SessionMeta.make` 生成。
- `t_sec`：相对本会话第一帧的传感器时间戳，单位秒。
- `intrinsics` 按彩色帧像素给出。深度图分辨率不同，Mac 端按 `depth_size / rgb_size` 缩放内参。
- 彩色 JPEG 与深度图都保持传感器原始朝向（横向），不旋转、不镜像。前置路两者同为传感器坐标，方向一致。
- `pose_arkit` 为 ARKit `camera.transform`，列主序 16 个数；AVFoundation 备用路径写 `null`。
- 后置路 `has_conf` 取决于设置「保存置信度」；前置路始终 `false`，不写 `.conf`。
- 深度值 NaN、Inf、负数一律写 0。AVFoundation 路径深度输出关闭了平滑（`isFilteringEnabled = false`），空洞保留为 0。
- 前置路预览的深度伪彩与 Mac 端同一套（蓝近红远，无效黑），量程 0.10–0.60 m。

### 3.5 功能与文件对应

| 功能 | 文件 |
|---|---|
| I1 会话管理 | `iOS/Sources/Views/NewSessionView.swift`、`iOS/Sources/Models/DeviceInfo.swift`（机型、系统版本；`SessionMeta.make` 的 iOS 包装） |
| I2 后置路采集 | `iOS/Sources/Capture/RearARSource.swift` |
| I3 前置路采集（ARKit 首选） | `iOS/Sources/Capture/FrontARSource.swift` |
| I3 前置路采集（AVFoundation 备用） | `iOS/Sources/Capture/FrontAVSource.swift` |
| I4 后置相机与引导框线预览 | `iOS/Sources/Preview/CaptureSceneView.swift`；2026-09-26 移除绿点累积与渲染 |
| I4 实时粗预览（前置深度伪彩） | `iOS/Sources/Capture/CaptureCoordinator.swift`（调 Core 的 `DepthMap.render`） |
| I5 实时流 | `iOS/Sources/Streaming/StreamClient.swift`（Bonjour、连接、重连、丢帧；打包用 Core 的 `StreamEncoder`） |
| 原始记录（raw/，§3.5b） | `iOS/Sources/Recording/RawRecorder.swift`；三个来源各自在抽稀之前把每帧交给它 |
| 锁定曝光与白平衡（后置路；2026-10-05 起不锁对焦） | `iOS/Sources/Capture/RearARSource.swift`（`setCameraLocked`）、`iOS/Sources/Views/CaptureView.swift` |
| 闪光灯试验（后置路，2026-09-28 固定周期；2026-10-03 改为默认按位姿触发，§3.6） | Core 的 `SessionMeta.swift`（`TorchStrobeSpec`：方式与参数、固定周期每帧计划状态；`TorchCellsSpec`：明暗格子）、`TorchTrigger.swift`（按位姿触发的判断：格子、拿得稳、冷却、每格次数、手机端估计有没有记到一对）、`iOS/Sources/Capture/RearARSource.swift`（`TorchStrober`：开始与锁定、下达命令、记录、结束时关灯）、`iOS/Sources/Views/NewSessionView.swift`（开关、方式与参数）、`iOS/Sources/Capture/CaptureCoordinator.swift`（接线、锁定状态与不能放开、状态文字）、`Mac/Sources/LiveCapture.swift` 与 `ContentView.swift`（显示）；离线检查 `pipeline/tools/torch_check.py` |
| I6 本地录制与导出 | `iOS/Sources/Recording/SessionRecorder.swift`（写盘队列，文件格式用 Core 的 `SessionFolderWriter`）、`iOS/Sources/Recording/SessionStore.swift`、`iOS/Sources/Views/SessionListView.swift` |
| I7 采集提示 | `iOS/Sources/Views/CaptureView.swift`、`iOS/Sources/Capture/CaptureCoordinator.swift`（`distanceHint`） |
| 实时角度提示（后置路桌面模式，§3.5c） | `iOS/Sources/Capture/CaptureGuide.swift`（从 ARFrame 取数据、排时间、汇总状态；算法在 Core）、`iOS/Sources/Views/CoverageDialView.swift`（覆盖图）、`iOS/Sources/Preview/CaptureSceneView.swift`（框线） |
| I8 设置 | `iOS/Sources/Models/AppSettings.swift`、`iOS/Sources/Views/SettingsView.swift` |
| 实时把全部数据发到 Mac（§2.4b） | `iOS/Sources/Streaming/LiveStreamer.swift`；`iOS/Sources/Capture/RearARSource.swift` 每帧调用；发送端在 Core 的 `SessionTransfer.swift`（`LiveSender`） |
| 会话传到 Mac 与测速（§2.5） | `iOS/Sources/Streaming/TransferController.swift`、`iOS/Sources/Views/TransferView.swift`、`iOS/Sources/Views/SessionListView.swift` |
| 像素转换（JPEG、float32、uint8） | `iOS/Sources/Capture/PixelConversion.swift` |
| simd 矩阵 ↔ 数组 | `iOS/Sources/Capture/MatrixConversion.swift` |
| 调度（写盘、发送、预览、统计） | `iOS/Sources/Capture/CaptureCoordinator.swift` |
| 入口与首页 | `iOS/Sources/PropScanApp.swift`（`RootView`：iPad 启动显示标记板，iPhone 启动进主界面）、`iOS/Sources/Views/HomeView.swift` |
| iPad 标记板显示端（2026-09-23） | `iOS/Sources/Views/BoardDisplayView.swift`（全屏、板外颜色按 `display.background_rgb`、面板、亮度、常亮、尺寸换算与放不下时的提示、银行卡尺寸核对页）、`iOS/Sources/Views/BoardCanvas.swift`（画板，只依赖 SwiftUI）、Core 的 `BoardDrawing.swift`（黑格矩形）、`iOS/Sources/Models/DeviceInfo.swift`（`screenDensity`：按机型标识查 ppi）；板的数据是 `fixture/ipad13/board_ipad.json`，`project.yml` 直接把这个文件放进 App 包 |
| 会话里记下“用了 iPad 标记板” | `iOS/Sources/Views/NewSessionView.swift`（开关；打开时型号读不出直径就不能开始采集）、`iOS/Sources/Models/AppSettings.swift`（`tabletopBoard`，记住上次的选择）、Core 的 `SessionMeta.make(poseSource:)` |
| 板模式找桨（2026-09-23，§3.3） | Core 的 `CaptureGuide.swift`（`BoardDetector`、`BoardPropLocator`、`BoardGuide`；`GuideEngine(meta:)` 按 meta.json 的 `setup` 与 `pose_source` 选模式）、`iOS/Sources/Capture/CaptureGuide.swift` 与 `CaptureCoordinator.swift`（按会话 meta 建引擎）、`Mac/Sources/LiveCapture.swift`（Mac 端实时接收同样按 meta） |

导出：会话列表 → 「导出 zip」→ 系统共享面板（AirDrop 到 Mac、存到文件、邮件）。压缩用系统 `NSFileCoordinator` 的 `forUploading` 选项，不引第三方库。会话文件夹也能在「文件」App 或 Mac 访达连接 iPhone 后直接看到（已开启 `UIFileSharingEnabled`）。

### 3.5b 原始记录（raw/）

设置里「保存全部视频帧与深度」打开时（默认开），每个会话文件夹多一个 `raw/`，保存不抽稀的全部内容，供 Mac 端离线重放：

| 文件 | 内容 |
|---|---|
| `video.mov` | HEVC，每一帧；不用 B 帧，1 秒一个关键帧；帧的显示时间 = 传感器时间戳减第一帧的时间戳。后置路 2026-10-03 起只编一遍：与推流共用编码会话，样本原样写入，与 Mac 收到的是同一份码流 |
| `video_frames.jsonl` | 每个视频帧一行：`i` 视频里的帧号、`t` 传感器时间戳、`K` 内参、`pose` ARKit 位姿、`tracking`、`exposure_s`、`exposure_offset`、`ambient_lm`、`lens_pos`、`iso`、`exif`、`frames_index`（这一帧同时写进 frames/ 时的帧号；手机端 JPEG 关掉时一律为 null）、`cb_ms`（后置路，这一帧 ARKit 回调的总时长，毫秒，2026-10-03）。没写进视频的帧 `dropped` 为 true、`i` 为 null。开了闪光灯交替（§3.6）时另有 `torch_k`（交替开始后的帧号，开始前为 null）、`torch_target`（这一帧按计划应处于的状态）、`torch_cmd`（处理这一帧时最近一次已下达的命令）、`torch_cmd_seq`、`torch_cmd_t`（那次命令的序号与下达时刻）；按位姿触发（2026-10-03）另有 `torch_burst_id`（这一帧属于第几次开灯，从触发到判定那一帧；不在开灯里为 null）、`torch_cell_id`（相机所在的明暗格，不在格子里为 null）、`torch_reason`（这一帧触发或不触发的原因：`waiting` 还没锁定、`no_location`、`tracking`、`outside_cells`、`cell_done`、`cell_gave_up`、`cooldown`、`prop_not_in_view`、`unstable`、`burst`、`triggered`）、`torch_cells_done`、`torch_bursts`（已有几格、已触发几次） |
| `depth.bin`、`depth_index.jsonl` | 每份深度（float32 小端，米）与置信度逐份 zlib 压缩（不带头的 DEFLATE）后首尾相接；索引每行有 `t`、`w`、`h`、`off`、`len`、`video_i` |
| `imu.csv` | CoreMotion deviceMotion，100 Hz：线加速度、重力、角速度、姿态四元数 |
| `events.jsonl` | 会话开始时的全部设置、视频格式、换圈、锁定对焦、来源状态；2026-10-03 起后置路另有：`frame_timing`（每秒一条，见下）、`video_encoder`（共用编码会话的尺寸、帧率、码率、关键帧间隔）、`pixel_buffer_colour`（画面缓冲的颜色标注，`extract_raw.py --mac-rule` 换算颜色用）、`max_exposure_duration`（每次设曝光上限：`stage`、设置前后的值、当时的曝光模式与格式允许的范围）、`max_exposure_ignored`（第 3 秒曝光仍超过上限时）；`raw_finish` 多 `forced_key_frames`、`dropped_before_encode`；闪光灯试验时另有 `torch_strobe_start`、每条命令一行 `torch_cmd`（`seq`、`on`、`frame_k`、`t_request` 决定下达的时刻、`t_start` 与 `t_done` 调用开始与结束的时刻、`ok`、`error`、调用后的 `torch_level` 与 `torch_active`；按位姿触发另有 `burst_id`）、`torch_strobe_stop`（按位姿触发时含各格的对数与触发次数）；按位姿触发另有每次开灯一条 `torch_burst`（格子与名称、这一格第几次、触发帧、关灯命令帧、按假定延迟预计看到开灯的帧、判定帧、方位、仰角、距离、平移与转动速度）和一条 `torch_burst_end`（手机端估计有没有记到一对、没记到的原因、这一格的对数、已有几格）；开着闪光灯试验时按锁定按钮想放开会记一条 `camera_lock_refused`。`session_start` 里的 `torch_strobe` 与 `meta.json` 相同（2026-10-03 前漏了 `marker_frames`） |
| `raw_meta.json` | 编码参数与说明 |

实现在 `iOS/Sources/Recording/RawRecorder.swift`。视频帧在来源的回调线程上直接交给编码器，其余写盘在独立队列。后置路每一帧的 `video_frames.jsonl` 与深度要等编码结果（帧号）和回调结束（`cb_ms`）两部分都到齐，再按帧的先后写盘。

`frame_timing` 事件（2026-10-03，`Core/Sources/FrameTiming.swift`）：后置路 ARKit 回调里各阶段的耗时，每秒一条。`window_s` 覆盖的秒数、`frames` 帧数、`over_33ms` 回调总时长超过 33 ms 的帧数、`backlog_ms`（回调开始时刻减这一帧的传感器时间戳，含 ARKit 自己的处理时间：`median`、`p90`、`max`），`stages` 每个阶段的 `median`、`p90`、`max`（毫秒）与次数 `n`。阶段：`torch` 闪光灯交替的逐帧计数（开了才有）、`blur` 运动模糊估计、`depth` 深度与置信度转字节（每帧一次）、`emit` 抽稀写 frames/（JPEG 关掉时只剩交出深度给界面）、`guide` 找桨与覆盖统计、`frame_info` 组装每帧信息、`append_video` 交给共用的编码器、`live_send` 未压缩画面的旧发法交给推流、`callback` 整个回调。结束采集前最后不足一秒的那一段不记。计时的数字要等真机采集才有。
帧率取所选视频格式的最高值；「后置路用 4K 视频」打开时后置路取像素数最多的格式。4K 60 fps 每分钟约 1 GB：用数据线从「文件」或访达拷到 Mac，不走「导出 zip」。
Mac 端用 `pipeline/tools/extract_raw.py`（§4.8）把 raw/ 重新抽成 frames/ 格式的会话。手机端 JPEG 关掉（默认）、又没有连上 Mac 的会话只有 raw/，流水线读的是 frames/，要先在 Mac 上生成：`.venv/bin/python tools/extract_raw.py <会话> --in-place --mac-rule`（在 `app/PropScan/pipeline` 下运行；或把 `--in-place` 换成一个新会话文件夹）。`--mac-rule` 的挑帧、帧号、文件名与 `t_sec` 与 Mac 实时接收时生成的相同，颜色按 Core Image 的做法换算（§4.8）。

### 3.5c 实时角度提示（后置路、桌面模式）

新建会话时路别选后置（2026-10-03 起没有“摆放方式”一项，新会话一律平放桌面），采集画面底部的手动换圈按钮换成实时角度提示，没有设置项。

- 开始后先从上方对着整支桨。手机按颜色和形状找桨，约 8 个画面一致后位置固定，相机画面上出现包住整支桨的框线。找不到时提示会说明原因：桌面颜色太淡，或整支桨没有完全进入画面。桌面颜色太淡时 Mac 端也分不出桨，应换桌面或垫彩色纸后重新采集。
- Mac 端实时接收页的彩色帧上画着与手机相同的框线（手机随帧发来桨的位置，Mac 按这一帧的相机投到画面上），手机屏幕看不到时可以看电脑。
- 覆盖图是从正上方往下看的示意：中心白线是桨，由内到外四环是高圈（仰角 58° 以上）、中圈（35° 到 58°）、低圈（12° 到 35°）、平视圈（−12° 到 12°），绿色已够，灰色还缺。黄点是手机现在的位置，始终在正下方，图上左边的缺口就在操作者的左手边。平视圈只在桨垫高时要求（手机用 LiDAR 量到桨心比桌面高 25 mm 以上）；桨贴着桌面时它画成虚线圈，这时仰角低于 12° 的画面不计入。更低的角度桌面挡着拍不到，不画。垫高时平视圈的画面手机要放到与桨差不多的高度，镜头略低于桨也可以。
- 一帧计入的条件：追踪正常、估计运动模糊不超过 3 像素（2026-09-24 由 5 收紧，`GuideLogic.blurLimitPx`；界面上一直显示当前估计值）、整支桨在框线对应的范围内且完全在画面里、不太远。框线绿色表示这一帧计入，黄色表示不计入，旁边的提示会说明原因。一格变绿需要 3 个计入的相机位置，相邻两个之间至少隔 5 mm，所以停在原地不会变绿；已经计入一部分的格子显示浅绿。
- 运动模糊的估计：桨的位置固定之后，按桨心和两个叶尖在相邻两帧画面里的实际移动来算（2026-09-21 深夜改，原来是相机平移和转动两部分相加的上限）。在第一次真机实时采集的数据上，各格变绿前的停留时间中位由 3.0 秒降到 1.1 秒，见 DESIGN.md §13.6。
- 采集画面支持横屏。横屏时状态卡和操作卡改成上下两条窄条，整个画面宽度和约六成高度留给桨；卡片不放在左右两侧，因为桨顺着长边时叶尖在左右两端，会被盖住。桨顺着画面短边、放不下或已经太远时，提示是“把手机转 90°，让桨顺着画面长边”。
- 模拟器没有相机，进不了采集画面。检查排版用启动参数：`-PropScanLayoutCheck` 放开“开始采集”并填入一份演示用的覆盖状态，再加 `-PropScanForceLandscape` 转成横屏；这两项只在模拟器构建里存在。
- 结束时写 `coverage.json`（桨的位置、各格帧数），原始记录的 `events.jsonl` 里有 `prop_located` 与 `coverage` 两个事件。Mac 端的桌面模式流水线用同一套分格再统计一次，并报告两端定位的差别。（9-26 改收尾流程时 `coverage` 事件漏掉了，9-28 在原始记录关闭前补回，内容与 `coverage.json` 相同。）
- 测厚度的格子（2026-09-28，`ThicknessGrid`，依据 `notes/workflow_lab/2026-09-28_convex_section/reselect/REPORT.md` 4.4 节，设计与回放见 DESIGN.md §13.32）。截面厚度要用视线几乎沿着该站弦线的帧量，这类帧在桨两侧、低仰角处。四环不变，另加 12 格（2026-10-05 起；原来 8 格，DESIGN.md §13.39）：
  - 方位：以展向为 0°，两侧各一个扇区，中心 90° 与 270°，各宽 ±25°。每一侧只对一片桨叶有用，哪一片取决于翻面和转向，所以两侧都要。
  - 仰角：按手机定的桨心算 5° 到 47°，分六段：5–12°、12–19°、19–26°、26–33°、33–40°、40–47°。贴着弦线看的仰角约等于该站的桨叶角，11x9 从 0.90R 的 14° 到 0.30R 的 41°，所以 2026-10-05 把上限从 33° 提到 47°（后两段还没有采集验证）；叶尖各站主要用最低一段，叶根 r/R 0.3 用最高两段。
  - 一格变绿看“段”数，不看帧数：计入的位置落进这一格、这一格没有正在进行的一段时开始新的一段；相机离开这一格超过边界 2°（仰角）或 5°（方位）时这一段结束，这一帧计入与否都算。一段里要有 3 个计入的位置（相隔至少 5 mm），而且这些位置的仰角最高与最低相差至少 4°（2026-10-08 起，任务 H；格高 7°），一格要 5 段。在边界上来回晃不会多算；绕圈时横着经过一格、或停在一格里不动，仰角几乎不变，这一段不算（记在 `rejected_passes`），只有竖向抬过才算。10-04 回放：12 格 39 段里只有 22 段过这条线，被排除的 17 段里 5 段是横向经过、12 段是停着或小幅移动。
  - 一帧计入的条件与四环相同（追踪正常、模糊不超过 3 像素、整支桨在画面里、不太远），只是不按“太低”排除。
  - 覆盖图：四环缩到里面，外圈两段青色弧就是这 12 格（由外到内六层，仰角由低到高；四环缩到外半径的 0.68）；青色已够，淡青已有几段，暗的还没有。手机是旧版、状态里没有这组格子时不画，四环照旧占满。
- 明暗格与四环的格子（2026-10-10，Andy 定“手没停稳没开成灯的格不该标绿，那是放行了不成功的结果”）：闪光灯按位姿触发时，四环低、中、高圈的一格要位置够、而且这一格对应的明暗格记到了开关帧对才算完成、才标绿；位置够了但闪光灯没记到画黄色。四环的一格按方位中点对应明暗格（低、中圈 15° 一格对 30° 一格，高圈 30° 对 45°）。提示：站在位置够、闪光灯没记到的格里时说“停约半秒不动，整支桨留在画面里，等开灯”；四环与测厚度都够、明暗格还缺时列出缺的格（环与方位范围，最多 6 格），32 格都记到才说“可以结束”。状态（`GuideStatus`）多 `torchPairs`、`torchMinPairs`、`torchRingSectors`，手机端 `TorchStrober` 每次对数变化时经 `GuideEngine.setTorchCells` 送给引导，随状态发给 Mac，两端覆盖图相同；旧版手机或不按位姿触发时没有这三项，四环照旧只看位置。10-10 00:34 的真机会话里 32 格记到 19 格，没记到的 13 格是经过时没拿稳（约六成帧）或整支桨不在画面里（约三成），不是闪光灯没执行（46 条命令全部成功）。回放加 3 项检查，共 104 项。
  - 提示：四环没够时提示照旧，这组格子照样计数。四环都够了以后（板模式是第 4 步）：相机在这组格子里时说这一格有几段、这一侧和对面还缺哪一段仰角；不在时说走到桨的侧面、在这一侧还缺的仰角范围里抬（六段都缺时从约 5° 抬到约 47°），并按当前距离写出镜头比桨高几厘米。小窗写“测厚度 n/5 段，本段 m/3”。都够了才是“需要的角度都已覆盖，可以结束”。
  - 记录：`coverage.json` 多 `thickness` 一节（分格、阈值、每格位置数 `frames`、段数 `passes`、是否够、够的格数 `cells_done`）；`events.jsonl` 每一段够数时记一条 `thickness_pass`（格子、侧、仰角段、这一格的段数与位置数、当时的方位与仰角；2026-10-08 起另带 `counted`、`pass_frames`、`el_span_deg`、`min_el_span_deg`、`rejected_passes`，够 3 个位置但仰角范围不到 4° 就离开的一段也记一条，`counted` 为 false、`reason` 为 `el_span_below_min`，按条数统计段数的程序要只数 `counted` 为 true 的）；状态 `GuideStatus` 多 `thickPasses`、`thickFrames`、`thickMinPasses`，旧版 Mac 收到会忽略。
  - 流水线：`tabletop.coverage_report` 的结果多 `thickness` 一节，做法与手机相同（`ThicknessTracker`），日志里每侧一行；两端在 9-23 两次采集的同一批帧上逐格相同（§2.4）。
  - 9-23 正、反面两次采集按手机的规则回放，8 格都不够 5 段，差在侧面没有来回抬的经过、模糊超过 3 像素、离桨太近（DESIGN.md §13.32）。数值由这两次采集反推，要用新的采集验证。
- 桌面上有 iPad 标记板时（会话的 `pose_source` 为 `board`）不按颜色找桨，改按板找，做法与限制见 §3.3；覆盖图与上面相同。2026-09-23 晚起提示分步（2026-10-03 起为：正上方找板看清桨、低角度从正前方和一端看、绕圈采集；2026-09-28 加第 4 步测厚度，四环都够了才进入），手机采集画面和 Mac 实时接收页都在提示上方写“第 N 步（共 4 步）”；第 1、2 步（位置暂定）时提示是这一步的进度和该往哪里站，不是覆盖图的缺口；定下后先显示约 5 秒“已定位。现在可以自由绕圈采集，按覆盖图走”，之后才是覆盖图的提示。手机连上 Mac、卡片收起以后，第 1、2 步的提示显示在画面左下角（原来只有右上角小窗下面的“正在找桨”，看不到原因）。
- 板模式画面上另画一圈橙色细线，是程序认出的标记板：板还没定下时，最近 1.5 秒内认出过板才画（认出的亮块外形投到板面上）；板定下后一直画板的完整外形。手机上和框线一样用世界坐标画在相机画面上；手机随状态把这圈线的世界坐标发给 Mac（`GuideStatus.boardOutline`，还有步骤 `step`），Mac 按收到的每一帧的相机投到实时画面上，两边画同一份；手机是旧版、没发这两项时 Mac 用自己认出的。旧版 Mac 收到新字段会忽略。
- `coverage.json` 多 `mode: board` 和 `board` 一节：板面高度（`board_plane_from_size` 说明是按尺寸反推的还是暂用桌面高度）、板中心、桨比板面高多少、定高的办法（2026-10-03 起 `front_profile_mid`、暂定时 `front_profile_provisional`、`lidar_column`、`board_surface`；原来的 `prop_line_consistency` 不再出现，中线一致性写在 `line_consistency_check` 作核对）、桨轴偏离板中心多少、最近一次中线一致性的离散；2026-09-23 晚起另有找板失败的各原因次数（`board_failures`，另有失败时太近、太远的次数）、完整看到板的次数、中线条数与其中板没有完整进画面时分出的条数、LiDAR 高度样本数、投影范围里找中线的次数与因方向不符丢掉的次数、从第一帧算起第几秒给出暂定位置和第几秒定下（`provisional_at_s`、`settled_at_s`）。2026-10-03 起去掉两侧视角（`sides`），加三个视角的进度与阈值（`views`：是否通过、正前方中间高度、一端中间高度与宽度、有效测量次数）、各视角第几秒通过（`top_passed_at_s` 等）、低角度测量的次数与失败原因（`profile_attempts`、`profile_failures`）、定下后的修正（`refine`）；顶层的 `table_y_m`（LiDAR 桌面高度）只作参考。
- 重新锚定（2026-10-04，DESIGN.md §13.37）：ARKit 的世界系会相对实物漂移（10-04 18:09 的会话里先漂约 20 mm、后漂约 77 mm，追踪状态一直正常），原来框和板外形定下后就固定在世界系里，跟着漂走。现在正上方通过时把板与中线定为参照，之后手机与 Mac 端每 0.25 秒在 1/4 大小的灰度图上解一次 ArUco 板位姿（`Core/Sources/Board/BoardAnchorSolver.swift`，OpenCV），按板相对参照的平移移动框、板外形和低角度测量用的板面；覆盖统计按参照世界系记。跳 10 mm 以上要第二次确认（或连续 3 次都远）才跟，单次解错的板位姿不用。定下后修正只用 1 秒以内重新锚定过的测量，按最近 15 次里最大的一簇（±2 mm，占六成以上）的中位数，差 3 mm 以上才改。`coverage.json` 的 `location` 是参照世界系里的位置，`location_current` 是结束时的，`board.anchor.history` 记各时刻的平移；`events.jsonl` 平移变 5 mm 以上记一条 `board_reanchor`。
- 闪光灯按位置触发（2026-10-03，§3.6）用这里定下的桨的位置分明暗格：覆盖图的低、中圈各按方位分 12 格、高圈 8 格，共 32 格（2026-10-05 起；原来每圈 8 格共 24 格），相机到了还缺开、关帧对的一格、拿稳时开几帧闪光灯。覆盖图上不画这组格子；采集画面状态卡（只留相机画面时左上角）和 Mac 实时接收页各有一行“明暗格 已有 n/32、触发 m 次”。实时角度提示的算法（`CaptureGuide.swift`）没有改。
- 支架模式和前置路没有这个功能：标记板是黑白的，按颜色分不出桨。

分格大小与“每格 3 帧”是按几何关系定的，没有用实验确认过它与测量误差的对应关系。做法与检验见 DESIGN.md §11。测厚度的格子的数值（方位 ±25°、仰角 5° 到 33°、每格 5 段）由 9-23 两次采集反推，见 DESIGN.md §13.32；33° 到 47° 两段按桨叶角推算，见 §13.39。

### 3.6 设置项

| 项 | 默认 | 说明 |
|---|---|---|
| 目标帧率 | 10 | 10 或 15 fps，按传感器时间戳抽稀 |
| 后置路在手机上另存 JPEG 帧（frames/） | 关 | 2026-10-03 起默认关（Andy 定）。关掉时后置路不做 4K JPEG 编码、不写 frames/ 下的 .jpg/.depth/.conf，深度中位数照常显示，帧数显示原始视频的帧数，普通实时流（JPEG 流）也不启动；frames/ 由 Mac 实时接收时生成，或用 `extract_raw.py --mac-rule` 从 raw/ 生成（§3.5b）。打开则与原来相同。前置路总是存 JPEG |
| JPEG 质量 | 0.85 | 0.30–0.95 |
| 保存置信度 | 开 | 仅后置路 |
| 屏幕预览 | 开 | 关掉可省算力 |
| 保存全部视频帧与深度 | 开 | 原始记录，见 §3.5b |
| 后置路用 4K 视频 | 开 | 取像素数最多的视频格式；16:9，视场比 4:3 的 1920×1440 窄；关掉则用 1920×1440 |
| 前置路方式 | ARKit | ARKit 人脸追踪配置或 AVFoundation TrueDepth |
| 实时流 | 开 | 关掉只录本地 |
| Mac 地址 / 端口 | 空 / 47015 | 空则 Bonjour 自动发现 |
| 闪光灯试验（新建会话页，后置路） | 关 | 每次新建会话都是关，不记住上次的选择。见下 |
| 开灯方式（新建会话页） | 按位置触发 | 按位置触发或固定周期（诊断）；每次新建会话都是按位置触发，不记住上次的选择 |
| 每次开几帧（按位置触发） | 4 | 2 到 8 帧；记住上次的选择 |
| 预计延迟（按位置触发） | 2 帧 | 0 到 8 帧；只用来估计这一格记到没有，真机测出实际延迟后再改；记住上次的选择 |
| 每几帧切换一次（固定周期） | 2 | 1、2、3 帧；记住上次的选择 |
| 闪光灯亮度（新建会话页） | 1.0 | 0.1 到 1.0；实际下达时不超过系统当时允许的上限（`AVCaptureDevice.maxAvailableTorchLevel`，过热时会降低） |

采集开始时读一次设置快照，采集中改设置不影响当前会话。

闪光灯试验（光度立体的第一步试验）：2026-09-28 加固定周期交替（DESIGN.md §13.33）；2026-10-03 Andy 定默认改为按位姿触发，固定周期留作诊断（§13.33 末尾“按位姿触发”）。改的原因：固定周期每 1 到 3 帧切换一次，一分钟约 900 次明暗变化，影响 ARKit 追踪和找板的稳定；只在手机到达需要补图的位置时开灯就够了。
- 两种方式共同的：打开后 `meta.json` 多一个 `torch_strobe`（`mode`、`level`、`warmup_s` 2 秒、`lead_frames` 1、`lock_camera` true、`marker_frames`，固定周期另有 `period_frames`）；不打开时 `meta.json` 与之前逐字相同。2026-10-03 之前的会话没有 `mode`，读作固定周期。
- 采集开始、ARKit 追踪正常持续 2 秒后自动锁定曝光与白平衡（与“锁定曝光”按钮同一个做法，按钮随之变成“已锁定”）。对焦不锁（2026-10-05 Andy 定）：手持绕桨时距离一直在变，锁住会虚焦；而且 ARKit 自动对焦开着时原来的 focusMode = .locked 并不生效（10-04 会话锁定后 lens_pos 仍在变，DESIGN.md §13.37），内参逐帧记录、流水线逐帧读取。按位姿触发时这一步在第一次开灯之前，所以每一次开灯都在锁定状态下；开着闪光灯试验时锁定后按钮不能放开（按了只记一条 `camera_lock_refused`）。所以开始前要让整支桨在画面里、对焦清楚。
- 按位置触发：
  - 明暗格子：朝上那一面的三个仰角环，与覆盖图的低圈（12° 到 35°）、中圈（35° 到 58°）、高圈（58° 以上）相同，不含平视圈；低圈、中圈每环按方位分 12 格（每格 30°，方位从桨的展向起算），高圈 8 格（每格 45°），共 32 格（2026-10-05 起，meta 的 `cells.ring_sectors` 为 `[12, 12, 8]`；旧会话的 `sectors: 8` 照读成每环 8 格）。每格要 1 对有效的开、关帧。格子编号按环累加：低圈 0–11、中圈 12–23、高圈 24–31。
  - 触发条件（全部满足）：实时角度提示已给出桨的位置（暂定位置也算）；ARKit 追踪正常；相机在一个还缺开、关帧对的格里，这一格触发不到 3 次；整支桨在画面里、不太远；离上一次关灯已过 1 秒；拿得稳：平移速度低于 20 mm/s、转动低于 10°/s，连续 5 帧（速度按当前帧与约 0.1 秒前的那一帧之差算）。
  - 一次开灯：触发的那一帧下达开灯命令，过“每次开几帧”帧下达关灯命令。
  - 有没有记到一对，两条都要满足：（1）从触发到判定帧（按“预计延迟”估计的关灯后第一张完整关灯帧），每一帧都追踪正常、仍在同一格、整支桨在画面里；（2）亮度检查（2026-10-05 起）：桨框（框线的外接矩形）里 1/4 分辨率的平均灰度，开灯值取触发后一帧到判定帧前一帧里最亮的一帧，关灯值取触发前一帧与判定帧中较亮的一帧（两边比较，拿稳后镜头慢移造成的单调变化不会被算成闪光灯），上升比例 (开 − 关)/关 不低于 `min_flash_ratio`（默认 0.03，由 10-04 数据定：22 次开灯在 0.042 到 0.289，没开灯的 1469 个会触发时刻只有 3 个超过 0.03，见 `notes/workflow_lab/2026-10-05_capture_v2/REPORT_C.md`）。都满足就算记到一对，不再触发；否则冷却后再试，同一格最多 3 次。每次开灯的比例与是否通过记在 `torch_burst_end` 事件和 `coverage.json` 的 `torch` 一节。离线工具另行核对每一次开灯（`torch_check.py` 的逐段统计，与手机端的估计逐段比较）。
  - 没有实时角度提示（前置路，或 2026-10-03 以前的支架模式会话）时手机不知道桨在哪，一直不会开灯。
  - 采集画面状态卡（只留相机画面时左上角）里多一行“闪光灯：明暗格 已有 n/32、触发 m 次（亮度不够没算数 j 次）；命令成功 k 次”；Mac 端实时接收页显示“明暗格 已有 n/32、触发 m 次”与现在开还是关。覆盖图上不画这组格子。
  - 9-23 两次采集的位姿回放（§2.4）：正面会话 24 格里 21 格会记到、触发 21 次，反面会话 18 格、触发 20 次；开灯的帧只占约 1%（固定周期约一半）。只有约一成的帧算拿稳，所以绕圈时要在每个方位停一下。10-04 真机会话按 32 格回放：Swift 位姿回放 28/32 格、触发 31 次，Python 重放（随时间重新锚定的桨心）25/32 格；空格多在低圈停了但整支桨不在画面里、高圈没停（`REPORT_A.md`、`REPORT_C.md`）。第 3 步提示（按位姿触发时）另加：每绕完一圈把手机转 180° 再绕下一圈，让闪光灯换到镜头另一侧（30 cm 处光照方向变 18°，20 cm 处 26°）；低圈离桨约 25 cm、整支桨刚好在画面里（20 cm 放不下整支 11 英寸桨）。
- 固定周期（诊断）：开始后先是起始标记段：连续开 10 帧、再连续关 10 帧，之后按“每几帧切换一次”交替。规则交替是方波，只靠它从画面上只能把开关延迟定到一个周期以内，标记段用来定出确切的延迟。处理第 k 帧时按第 k+1 帧的计划下达命令。采集画面状态卡里的一行是第几帧、命令成功与失败次数。
- 开关在单独的队列上调用 `setTorchModeOn(level:)` 与 `torchMode = .off`，不占 ARKit 的回调。
- 找桨、覆盖统计、测厚度的格子等现有逻辑不变，开、关帧不区别处理。
- 离线检查用 `pipeline/tools/torch_check.py`（§4.8）。

### 3.7 未经真机验证的点

2026-09-21 Andy 在 iPhone 17 Pro Max（iOS 27.0）上做了第一次真机采集（后置路，会话 `notes/datasets/PropScan_sessions/20260921_145128_rear_prop/`，核对结果见该目录 `SESSION_NOTE.md`）。由此确认：第 5 条在 4K 下 10 fps 写盘跟得上（362 帧无缺）；第 9 条约 1 GB 的会话能正常导出 zip；第 10 条 4K 格式下 `sceneDepth` 照常输出，4K 是 30 fps，HEVC 编码同时进行时 1096 帧里 6 帧没写进视频（开头 5 帧与最后 1 帧）；第 11 条 `video.mov` 能正常打开，帧数与 `video_frames.jsonl` 一致。其余各条仍未验证；第 12 条这次没有按锁定按钮，未涉及。前置路两种方式都还没有试过。

会话文件传输（§2.5）写于 9-21 晚，两端编译通过，当晚 Andy 在 iPhone 17 Pro Max 上用雷电 4 数据线做了纯测速，结果见 §2.5。真机上还没有验证的：传真实会话文件夹的速度（手机一侧要读盘并算校验）、传输中切到后台的表现。已知的有利情况：当晚 iPhone 17 Pro Max 用数据线连着这台 Mac，系统报告链路速度 10 Gb/s，Mac 上多出一个只有链路本地地址的有线接口（`en44`，169.254.x.x），很可能就是这根数据线上的网络。

9-21 深夜加的实时采集（§2.4b）：未压缩发法 9-21 22:06 在真机上用过一次，传输和存盘正常，手机端平均只有 23.3 帧每秒（DESIGN.md §13.5）。之后改成默认发压缩视频，9-21 22:47 在真机上用过一次：经数据线 11 MB/s，手机端平均 28.5 帧每秒、丢 15 帧，Mac 端零丢帧；两端存的 JPEG 颜色一致，同一帧平均差不到 0.1 级（DESIGN.md §13.7）。那次采集没有填型号，找桨固定成了半支桨，定位逻辑已改并用那份数据回放验证，未经真机验证。23:00 的又一次采集里手机端仍固定成半支，原因是桌面上的灯光反光被饱和度判据算成了物体；判据已加上“与周围背景比较”这一条，四份真机数据回放通过，未经真机验证（DESIGN.md §13.8）。离线流水线的同一判据还没有改。23:17 完成了第一次覆盖图全满的采集，§13.8 的判据在真机上固定在了整支桨上；但 ARKit 开头送来两帧时间戳相同的画面，两端的完整视频都没有存下来，JPEG、深度和位姿完整。这个缺陷已修，视频写入失败时手机上有红字提示；覆盖图改为由手机随帧发给 Mac，两边显示相同（DESIGN.md §13.9）。这两处改动未经真机验证。仍未经真机验证的还有：走 Wi-Fi 时的表现、右上角覆盖图小窗的样子、按桨上三点估计的运动模糊。

2026-10-03 的采集端运算开销改法（DESIGN.md §13.35）未经真机验证，只做了 iOS 与 Mac 编译、假手机与 Mac 实时接收的自测、纯逻辑自测与 extract_raw.py 的回放核对。要在真机上确认的：手机端 JPEG 关掉后回调耗时降了多少（看 `frame_timing`）；只编一遍时手机本地 `video.mov` 的帧数与 `video_frames.jsonl` 里没丢的帧数一致、与 Mac 收到的一致；推流在途已满时提前出关键帧是否顺利（`raw_finish` 的 `forced_key_frames`）；曝光上限在第一帧后重设是否生效（`max_exposure_duration` 的 `stage` 与 `max_exposure_ignored`）。

2026-11-20 的板位姿判定 board_gate_v1（§2.4）未经真机验证，只做了 iOS 与 Mac 编译（这台 Mac 的 Xcode 27.2 缺 Metal 工具链，编译检查时临时去掉了两个 .metal 文件）、Mac 上的逐帧回放与位姿回放。要在真机上确认的：按视角可计入的帧每帧判定（每帧复制约 8 MB 亮度平面、Mac 单线程判定中位 13.7 ms）是否让 ARKit 回调变慢或掉帧（看 `frame_timing` 与 `coverage.json` 的 `coverage_gate.not_evaluated`）；手机连续判定是否发热降档；覆盖图比改前难填多少。

2026-09-28 加的闪光灯交替（§3.6）未经真机验证，只做了 iOS 与 Mac 编译和合成数据上的离线检查（DESIGN.md §13.33）。要在真机上确认的：ARKit 运行中用 `configurableCaptureDeviceForPrimaryCamera` 控制闪光灯是否被接受（`torch_cmd` 事件的 `ok` 与 `torch_active`）；从下达到画面变化隔几帧；一次调用要多久、会不会排队；卷帘快门下每次切换是否都有一帧上下不一致；锁定后曝光时间、ISO 与 `exposure_offset` 是否真的不变；闪光灯明暗交替是否影响 ARKit 追踪、LiDAR 深度和手机端找板；iPad 屏幕在开灯帧是否反光、过曝；手机连续开关闪光灯多久会发热降档。

2026-10-03 改的闪光灯按位置触发（§3.6）同样未经真机验证：只做了 iOS 与 Mac 编译、9-23 两次采集的位姿回放（§2.4）和合成数据上的离线检查（DESIGN.md §13.33 末尾）。要在真机上确认的另有：拿稳的门槛（20 mm/s、10°/s、连续 5 帧）在手持时是否太严或太松；手机端假定的延迟（2 帧）与 `torch_check.py` 逐段测出的是否一致，不一致时改新建会话页的“预计延迟”；手机端“记到一对”的估计与离线工具逐段比较的一致率；每次开 4 帧时第一张开灯帧是否常常半亮、剩下的完整开灯帧够不够；采集开始约 2 秒就锁定曝光，之后绕到亮处或暗处时画面会不会过曝或太暗。

2026-09-28 加的测厚度的格子（第 4 步、覆盖图外圈的青色弧、提示、`thickness_pass` 事件）未经真机验证：只用 9-23 两次采集的位姿回放过（§2.4），手机与 Mac 编译通过；覆盖图缩小四环后的样子、第 4 步的提示块排版没有在屏幕上看过；按提示来回抬手机能不能在模糊不超过 3 像素的前提下每格拿到 5 段、要多长时间，要一次新的采集才知道。

2026-09-23 晚改的板模式分步引导（三步提示、手机画面左下角的提示块、橙色的板外形、板被切掉后仍找中线、更早的暂定位置）未经真机验证，只用 14:05、16:45 两份真机数据和 9-22 没有板的数据回放过（§2.4），手机上左下角提示块的排版、SceneKit 画的板外形在屏幕上的粗细都没有看过。

2026-09-23 傍晚改的三处都未经真机验证：板外改黑（iPad 上的样子、相机对黑底怎么曝光）、用标记板时必须填型号、手机端板模式找桨（只用 9-23 下午那份真机数据回放过，§2.4）。实际耗时没有在手机上量过；Mac 上回放 9-23 的数据找了 45 次共用 0.3 到 0.5 秒，没有板的 9-22 数据找了 385 次共用 3.6 秒，两者都含读数据和桌面高度的计算。

2026-09-23 加的 iPad 标记板显示端与新建会话里的标记板开关都未经真机验证：iPad 上板的实际尺寸（面板里的 100 mm 校准线要用尺量）、Andy 那台 iPad Pro 13 英寸 M5 的机型标识（9-23 真机确认：`iPad17,4`，识别为 264 ppi，这一项已验证）、隐藏状态栏和 Home 指示条后板外区域是否仍然留得下面板、亮度设置与离开界面后的恢复、屏幕反光对标记检测的影响、屏幕显示层与玻璃顶面之间的厚度。模拟器里也没有打开过这个界面，只做了编译和 Mac 上的渲染核对（§4.7b）。

9-21 晚又有两处改动未经真机验证：实时找桨增加色度判据，两种判据每次各做一遍，两份真机数据回放通过；实时流改为优先走数据线，连接成功后状态里写出实际用的接口。见 DESIGN.md §13。

9-21 晚的第二次真机采集（DESIGN.md §12）确认了两件事：实时角度提示的找桨与定位在真机上是工作的，其中暴露的定位漂移已修；后置路 1/500 秒的曝光上限无效，设置成功但 ARKit 不理会，每一帧仍是 1/100 秒。

这次采集之后又加了四处 iPhone 端改动，写的时候均未经真机验证：后置路把最长曝光时间限制到 1/500 秒（`limitExposureDuration`）；采集画面的“移动太快”提示；新建会话页的“摆放方式”；实时角度提示（§3.5c）。实时角度提示的算法用这次采集的帧在 Mac 上回放检验过（§2.4），9-21 晚 Andy 在真机上试用后反馈：竖着拿、让整支桨进入画面时提示“太远”。这个提示只在桨的位置固定之后才会出现，由此推断找桨和定位在真机上运行起来了；定位准不准、覆盖图与框线是否正常、耗时多少，仍未确认。横屏排版只在模拟器里用演示状态看过；真机上手机接近水平时系统自动转屏是否会来回翻转，没有试过。


1. ARKit 人脸追踪配置下，画面里没有人脸时 `frame.capturedDepthData` 是否仍有值。Apple 文档只说它在人脸追踪配置下可用、因深度与彩色帧率不同可能为 nil，没有写是否要求有人脸。App 里连续约 3 秒没有深度会在画面上提示，提示后到设置里切换到 AVFoundation 备用路径。
2. `ARFaceTrackingConfiguration.isWorldTrackingEnabled` 在 iPhone 17 Pro Max 上是否可用（代码里先查 `supportsWorldTracking`），以及此时 `camera.transform` 是否为可用的 6 自由度位姿。
3. ARKit 前置路彩色帧与深度图的分辨率与宽高比。代码优先选 4:3 视频格式；实际尺寸写在每帧 header，采集画面顶部也会显示，宽高比不一致时会标注「Mac 端需核对视场对齐」。
4. AVFoundation 路径下彩色与深度的同步输出帧率，以及能否稳定达到 10 或 15 fps。
5. 后置路 1920×1440 JPEG 编码加写盘在 15 fps 下是否跟得上；跟不上时 ARKit 会自行丢弃回调，帧号仍连续但 `t_sec` 间隔变大。
6. AVFoundation 路径的内参来源：优先读样本缓冲附带的内参矩阵（`isCameraIntrinsicMatrixDeliveryEnabled`），读不到时用 `AVDepthData.cameraCalibrationData` 按参考尺寸缩放；两条都取不到时 `intrinsics` 为四个 0，Mac 端要检查。
7. 桨框与标记板轮廓在手机移动时是否保持与相机画面对齐。绿点预览已移除，不再检查点云叠加。
8. Bonjour 在 iOS 26 上的本地网络权限弹窗时机。
9. `NSFileCoordinator` 打包一个几 GB 的会话文件夹需要的时间与内存。
10. 后置路 4K 视频格式下 `sceneDepth` 是否照常输出，帧率是 30 还是 60；4K 帧的 JPEG 编码加 HEVC 编码同时进行是否跟得上，ARKit 是否因帧缓冲被占用而告警。
11. 原始记录写出的 `video.mov` 能否正常打开，`video_frames.jsonl` 的行数与视频帧数是否一致；`AVAssetWriter` 在采集被中断时能否正常收尾。
12. ARKit 运行中通过 `configurableCaptureDeviceForPrimaryCamera` 锁定曝光与白平衡是否被系统接受，锁定后追踪是否受影响（10-04 真机：曝光 1/500 s、ISO 408 全程不变，已接受；对焦当时虽然也下了锁定命令但没生效，2026-10-05 起不再锁对焦）。
13. ARKit 与 AVFoundation 给出的主点用哪种像素中心约定。流水线按"像素中心在整数坐标"理解；若实际以图像左上角为原点，彩色帧差半个像素，25 cm 处约 0.05–0.1 mm。
14. AVFoundation 样本时间戳与 CoreMotion 时间戳是否同一原点（ARKit 与 CoreMotion 都是开机以来的秒数）。

## 4. PropScanMac（Mac 接收与重建端）

### 4.1 环境安装

Python 流水线（Python 3.9，用系统自带的 `/usr/bin/python3`；原因见 §4.7 第 1 条）：

```
cd app/PropScan/pipeline
/usr/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

`requirements.txt`：`numpy<2`、`opencv-contrib-python`、`open3d==0.18.0`、`matplotlib`、`scikit-image<0.25`。2026-09-13 在新位置重建过一次：numpy 1.26.4、OpenCV 4.11.0、Open3D 0.18.0。

Mac App 的编译见 §1。

### 4.2 运行

1. 启动后自动在 TCP 端口 **47015** 监听并发布 Bonjour 服务 `_propscan._tcp`。第一次运行 macOS 会弹本地网络权限，允许。
2. 「实时接收」页显示监听状态、连接数、当前会话、帧率、最近一帧的彩色图与深度伪彩（蓝近红远，0.10–0.80 m，黑为无效）、当前帧有效深度比例。
3. 收到 `session_start` 时在导入文件夹（默认 `~/Documents/PropScan/sessions/`，可在设置里改）建 `<session_id>/`，写 `meta.json`；每帧写 `frames/NNNNNN.json/.jpg/.depth/.conf`；`session_end` 结束会话并刷新列表。没有 `session_start` 就来帧时自动建 `unnamed_<时间>` 会话。
4. 会话列表：侧栏列出导入文件夹里所有含 `meta.json` 的子文件夹。「导入文件夹…」（⌘I）选 AirDrop 传来的会话文件夹（或装有多个会话的文件夹），复制进导入文件夹。
5. 「重建」页：可指定 PE0 与 UIUC 参照文件，留空则按 `meta.json` 的 `prop_model` 在数据集目录里自动匹配（例如 `APC 10x7E` → `10x7E-PERF.PE0` 与 `apce_10x7_geom.txt`）。附加参数原样传给 `reconstruct.py`。进度条按 8 步显示，日志实时显示。
6. 「结果」页：验收表（r/R 0.35–0.85 的 c/R 中位绝对相对误差、β 中位绝对差，与 PLAN.md §6 的 5% / 1.5° 线比较）、两张 PNG、逐站位表。「并排比较」下拉可选另一个有结果的会话并排显示。
   页底「叶素动量估算」（2026-10-11，`Mac/Sources/BEMTView.swift`）：用主结果截面（`c_R_recon`、`beta_recon`）按叶素动量第二版、标定后全样本参数算各转速的 CT、CP、推力（g、N）、功率（W），转速可改（默认 3000–7000 rpm 每 1000）；有 UIUC 参照时并排给出 UIUC 几何的值。截面来源按 `out/compare.json`、`live_recon/strict/`、`live_recon/final/` 的顺序取第一个存在的，可在下拉里换；只有 `live_recon/` 的会话在结果页也显示这一块。取法照 `bemt_1004_11x9.py` 的“重建原样”：缺值站位去掉、中间缺的线性插值，积分到最外一个有值站位为止（通常 0.95，以外不计入、不用 PE0 补），桨毂半径比与叶片数取 compare.json 记的 PE0 文件。界面上有固定说明：这是估算，翼型参数按 76 支 APC 桨标定，APC 留出检验每支桨误差中位约 CT 6.8%、CQ 7.5%，其他品牌未检验。
7. 「打开输出文件夹」打开 `<session>/out/`；「导出…」把整个 `out/`（PLY、CSV、JSON、PNG）复制到所选文件夹。

设置里的「流水线文件夹」默认是 `~/Desktop/Study/2026S2C/AERO2711/app/PropScan/pipeline`（也可用环境变量 `PROPSCAN_PIPELINE_DIR` 指定）。曾经用旧路径 `app/PropScanMac/pipeline` 运行过的 Mac，UserDefaults 里存的还是旧值，要在设置里改一次或删掉 `ps.pipelineDir` 键。

没有 iPhone 时可用本机模拟发流：

```
cd app/PropScan/pipeline
.venv/bin/python tools/send_session.py <session_dir> --host 127.0.0.1 --port 47015 --fps 10
```

注意（2026-09-24）：Mac 端按收到的 `session_id` 建文件夹，文件夹已存在时直接写回同一个文件夹。`send_session.py` 从这天起默认把 `session_id` 改成 `<原 id>_replay_<时分秒>`，重放写到新文件夹；要沿用原 id 必须显式传 `--session-id`。当天上午为截汇报页用的 Mac 端画面重放 `20260923_210107_rear_APC_11_5` 时，前 1500 帧的四个文件和 `meta.json` 被写回原文件夹：接收端把收到的 jpg、depth、conf 字节原样写入，json 与 meta 用同一套编码重写，与 `raw/video_frames.jsonl` 交叉核对第 0、818、1499 帧的时间、内参、位姿相同，`raw/`、`coverage.json`、`coverage_mac.json` 没有动，所以内容没有变，只是这些文件的修改时间变成了 9-24。Mac 端遇到已存在的文件夹应拒绝写入或另起名字，待改（`FrameReceiver.startSession`、`LiveCapture.init`）。

### 4.3 流水线用法

```
cd app/PropScan/pipeline
.venv/bin/python reconstruct.py <session_dir> --ref-pe0 <file> --ref-uiuc <file> --out <dir>
```

八步（对应 FEATURES §4；第二版在第 2 步后加了深度跟踪补位姿，在第 6 步加了轮廓法）：

| 步 | 做什么 | 模块 |
|---|---|---|
| 1 | 读会话（meta.json、frames/） | `propscan/session.py` |
| 2 | 每帧在彩色图检测 ArUco 网格板，solvePnP 得相机位姿；没有标记的帧用 ARKit 位姿经时间最近的已解算帧链接补入（默认允许相隔 3 s），否则丢弃 | `propscan/board.py`、`propscan/poses.py` |
| 2b | 仍然没有位姿的帧（前置路 AVFoundation 路径、看不到标记板）：以帧号最近的已有位姿帧为初值，把深度点云配准到粗模型上；残差不超过正常值 1.3 倍才收下（`--no-tracking` 关闭） | `propscan/track.py` |
| 3 | Open3D `ScalableTSDFVolume` 融合，体素 0.3 mm，截断 1.5 mm，后置路只用置信度 2 的像素；随后用融合模型做两轮"帧对模型"点到面 ICP 精修位姿并重新融合 | `propscan/fusion.py`、`propscan/refine.py` |
| 4 | 在板坐标系裁掉底板、立柱与销，保留最大连通块 | `propscan/geometry.py` |
| 5 | 对齐：毂中心为原点，展向 Z，推力轴 X（板 Z）；随后在桨叶区域做非对称截断的细融合 | `propscan/geometry.py`、`propscan/fine_tsdf.py` |
| 6 | 截面：r/R 0.15–1.00 每 0.05，网格与平面精确相交（±0.25 mm 预筛），投影后取最远点对为弦线，输出 c/R 与 β；两叶分别提取再平均 | `propscan/geometry.py` |
| 6b | 轮廓法：深度粗模型投影出物体范围 → GrabCut 按颜色精修外形 → 各站位外包区域给出弦线 → 逐帧定前后缘处的边界线、求公共点，得到前缘点与后缘点（`--no-silhouette` 关闭） | `propscan/silhouette.py` |
| 7 | 参照：PE0 复用 `g18lib.parse_pe0` / `pe0_rows_rR`（只读），UIUC 读三列文本 | `propscan/refs.py` |
| 8 | 输出 `compare.json`、`sections.csv`、`cR_vs_rR.png`、`beta_vs_rR.png` | `propscan/report.py` |

主结果（`compare.json` 的 `c_R_recon`、`beta_recon`，Mac 端验收表用它）默认取法：轮廓法有值的站位取轮廓法，否则取深度法，每站 `source` 写明；`--primary depth|silhouette` 可改。两种方法各自与参照的比较在 `summary.methods`。

输出文件夹内容：`alignment.json`（板系到桨系的变换与 R，外部工具用）、`poses.json`（每帧位姿来源与矩阵）、`poses_refined.json`、`icp_stats.json`、`mesh_board_frame.ply`（粗融合全场景）、`prop_mesh_coarse.ply`、`prop_mesh_prop_frame.ply`（细融合桨叶）、`prop_cloud.ply`、`sections.csv`、`compare.json`、两张 PNG、`log.txt`。

轮廓法参数：`--sil-max-frames 90`、`--sil-step-mm 0.1`、`--sil-outliers 1`（外包区域允许几帧的掩码判错）、`--sil-tol-px 0.5`（掩码边界的量化余量）、`--sil-band-mm 2.0`（GrabCut 精修带半宽）、`--sil-no-grabcut`、`--sil-debug`（每 8 帧存一张掩码叠加图到 `out/sil_debug/`，橙线为深度投影范围，绿线为精修后的外形）。

常用参数：`--voxel-mm 0.3`、`--trunc-mm 1.5`、`--icp-rounds 2`、`--back-mm 0.45`、`--w-back 0.3`、`--no-fine-tsdf`、`--section-method mesh|slab`、`--hub-xy x y`（毂轴在板坐标系里的位置，默认板中心）、`--fixture <json>`（支架尺寸，默认见 `geometry.DEFAULT_FIXTURE`）、`--chain-window-sec 3`。

坐标约定：板坐标系原点在板中心，X 沿列向右、Y 沿行向上、Z 从印刷面朝外（贴在底板上即朝上）；桨坐标系按 FEATURES 第 5 步。所有长度 mm。

### 4.4 功能对应文件

| 编号 | 功能 | 文件 |
|---|---|---|
| M1 | Bonjour 服务、接收流帧、写会话文件夹、连接状态与帧率 | `Mac/Sources/FrameReceiver.swift`（解析用 Core 的 `StreamParser`，写盘用 Core 的 `SessionFolderWriter`） |
| M2 | 实时彩色帧、深度伪彩、有效深度比例 | `Mac/Sources/DepthImage.swift`（Core 的 `DepthMap.render` 包成 NSImage）、`Mac/Sources/ContentView.swift`（`LiveContent`） |
| M3 | 会话列表、导入文件夹 | `Mac/Sources/AppModel.swift`（`scanSessions` 用 Core 的 `SessionFolder.scan`、`importFolders`）、`Mac/Sources/ContentView.swift`、`Mac/Sources/SessionDetailView.swift`（`SessionInfoView`） |
| M4 | 调用 Python 流水线、进度与日志 | `Mac/Sources/PipelineRunner.swift`、`Mac/Sources/SessionDetailView.swift`（`ReconstructContent`） |
| M5 | 结果页、并排比较 | `Mac/Sources/ResultsView.swift`、`Mac/Sources/Models.swift`（`SessionInfo`、`CompareResult`）；叶素动量估算 `Mac/Sources/BEMTView.swift`（计算在 Core 的 `Perf/BEMT.swift`） |
| M5b | 三维预览（2026-10-11）：结果页“三维预览…”；量到的端点与外包轮廓、按截面补出的桨面（Clark Y、假设厚度比、假设毂），可选“另一面”合并显示；旧会话“补算三维点”（结果写到 `~/Documents/PropScan/recon3d/<会话名>/`，不写回会话文件夹；环境变量 `PROPSCAN_RECON3D_DIR` 或设置键 `ps.recon3DDir` 可改） | `Mac/Sources/Preview3DView.swift`、`PropSurface.swift`、`SectionSources.swift`（结果在哪里找、`SessionSections.mergedSections` 接口）、`Backfill3D.swift`、`Preview3DAutoshot.swift`（只供截图核对的自动打开） |
| M6 | 打开输出文件夹、导出 | `Mac/Sources/AppModel.swift`（`exportResults`、`openFolder`）、`Mac/Sources/ResultsView.swift` |
| §4 | 流水线 | `pipeline/reconstruct.py`、`pipeline/propscan/*.py` |
| §5 | 板与支架 | `fixture/make_board.py`、`fixture/stand.scad` |
| §6 | 自测 | `pipeline/selftest.py` |

### 4.5 流水线自测（selftest.py）

```
cd app/PropScan/pipeline
.venv/bin/python selftest.py                       # 默认 18 帧/圈，四圈 66 帧，约 4 分钟
.venv/bin/python selftest.py --frames-per-ring 6   # 22 帧，约 2 分钟，只用来确认能运行
.venv/bin/python selftest.py --frames-per-ring 36  # 132 帧，约 10 分钟
.venv/bin/python selftest.py --keep --out DIR      # 保留会话与输出
```

做法：按 `apce_10x7_geom.txt` 的 c/R、β 造 NACA 0012 薄叶片桨（R = 127 mm，两叶，毂圆柱），放在带 ArUco 板的支架模型上，用 Open3D 射线投射渲染四圈相机（仰角 +40°、+15°、−12°、−25°，距离 240–260 mm，默认每圈 18 帧、+15° 圈 12 帧）的深度帧（640×480，加 0.15 mm 高斯噪声）与彩色帧（1280×960，2 倍超采样），按 §3 写成会话，ARKit 位姿用另一个任意刚体变换下的真值，下圈里若干帧故意抹掉彩色图以测试 ARKit 链接。然后走完整流水线，比较提取的 c/R、β 与输入表。判定：r/R 0.15–0.95 各站 |Δc/R|/c/R ≤ 2% 且 |Δβ| ≤ 0.5°；r/R 1.00 只记录（PLAN.md §6 也不把 > 0.90 计入验收）。

#### 自测结果（2026-09-21，`selftest.py`，4 圈 66 帧，第二版）

r/R 0.35–0.85 共 11 站，验收线 c/R 中位 5%、β 中位 1.5°：

| 方法 | c/R 中位 | c/R 最大 | β 中位 | β 最大 |
|---|---|---|---|---|
| 深度融合 | 1.18% | 3.03% | 0.86° | 1.37° |
| 轮廓法（正式流程：GrabCut 掩码 + 估计位姿） | 0.55% | 0.98% | 0.17° | 0.89° |

外侧站位 c/R：0.90 站深度法 +4.00%、轮廓法 −1.75%；0.95 站深度法 −23.05%、轮廓法 −1.40%。
逐站严格线（2% 与 0.5°）仍未全过：17 站里 11 站通过，未过的主要是 β 差 0.6° 到 2.4°（0.20 以内与 0.85 以外）。用时约 290 s，其中轮廓法约 35 s。
合成彩色帧的背景是纯色，GrabCut 这一步没有受到考验；这些数字不能当作真实精度。

2026-09-21 修正了生成器的一处错位：Open3D 的 `create_rays_pinhole` 让像素 (x, y) 的光线穿过 (x+0.5, y+0.5)，而本项目内参按整数像素中心理解，原来渲染出的深度与彩色帧相对内参整体偏半个像素；同时把深度图内参改成四角对齐的缩放（`session.Frame.depth_intrinsics`）。下面 9-13 的两组数字是在带错位的合成数据上得到的，保留作记录，不再引用。

另两项自测：

```
.venv/bin/python tools/test_raw_roundtrip.py <带 frames/ 的会话> <工作目录>    # raw/ 格式与 extract_raw.py：7 项全部通过
.venv/bin/python tools/test_tracking.py <会话> <流水线输出目录>               # 深度跟踪的收敛范围：三档扰动共 66 次，没有收错位姿
```

#### 自测结果（2026-09-13，`selftest.py --frames-per-ring 18`，4 圈 66 帧，搬迁前）

严格线（逐站 |Δc/R|/c/R ≤ 2% 且 |Δβ| ≤ 0.5°）**未通过**；PLAN.md §6 的验收线（r/R 0.35–0.85 的中位数）通过：
c/R 中位绝对相对误差 1.74%（线 5%，最大 6.01%），β 中位绝对差 0.54°（线 1.5°，最大 0.97°）。
R 量得 127.83 mm（真值 127.00）。位姿来源：板解算 26 帧、ARKit 链接 40 帧；流水线用时 168 s。完整逐站表在 `pipeline/selftest_out_full.log`。

误差分布：r/R 0.20–0.80 弦长误差在 ±3% 内（其中 11 站 ≤ 2%），β 误差 ≤ 1.0°；0.85 以外弦长偏短 6–10%，0.95 站 β 偏 2.9°；0.15 站 β 偏 2.1°。
外侧偏短的原因（自测过程里逐一核对过的）：外侧截面厚度约 1 mm，与细融合的后带宽度（0.45 mm）同量级，前后缘附近的体素只有少数视线能在带内观测到；位姿精修后仍有约 0.05° 的残差（桨尖处 0.1 mm）与 0.15 mm 深度噪声叠加。加大帧数、降低噪声（真实 TrueDepth 噪声比 0.15 mm 大）都会改变这个数字，自测只证明流水线在中段站位的算法是对的。

#### 搬迁后的快速确认（2026-09-13，`--frames-per-ring 6`，4 圈 22 帧）

8 步全部运行完成，用时 108 s；vs UIUC：c/R 中位相对误差 0.74%，β 中位差 0.29°；严格逐站线同样未通过（与上一条同一原因）。

### 4.6 支架与标记板（fixture/）

- `make_board.py`：生成 ArUco 网格板 PDF（A4，DICT_4X4_50，标记 20 mm、间距 5 mm，6×4），打印后贴底板；同时输出板的几何 JSON（`board.json`）供流水线读。生成好的 `board_A4.pdf`、`board.png` 也在目录里。
- `ipad13/`：13 英寸 iPad 显示的标记板（8×6，22 mm，间距 6 mm，白边 6 mm），`board_ipad.json` 里每个标记带 `bits` 黑白格，`display.background_rgb` 是板外颜色（2026-09-23 起为黑，`make_board.py --ipad-background-rgb R G B` 可改，网页版的底色跟着改）。iOS App 直接把这个 `board_ipad.json` 打进 App 包按它画板（§3.3），网页版 `board_display.html` 改为备用。
- `stand.scad`：参数化 OpenSCAD 支架，底板 200×150 mm，立柱高 120 mm，顶端销径参数默认 6.35 mm（1/4 英寸，等桨到手量毂孔后改）。

### 4.7 已知限制

1. Python 用 3.9：miniconda 的 3.13 没有 Open3D 安装包；`/usr/bin/python3`（3.9.6）能装的最高版本是 Open3D 0.18.0，numpy 须低于 2。
2. 平面靶标 PnP 在 25 cm 距离的位姿误差约 0.1–0.5°、1–3 mm（自测里用真值核对），足以把桨叶融合成双影；流水线用两轮帧对模型 ICP 精修，自测里精修后转角误差中位约 0.04°。真实数据里 ICP 依赖深度质量，后置 LiDAR（256×192、约 1 cm 噪声）预计不够。
3. 对称截断的 TSDF 对厚度小于截断距离的薄物体会向外膨胀（自测里 R 多 1.7 mm、0.95 站位弦长多 6%），所以截面不直接取自 Open3D 网格，而是取自桨叶区域的非对称截断细融合（`fine_tsdf.py`）。细融合用 numpy 实现，桨叶区域约 900 万体素，每帧 1–2 s。
4. 桨叶下表面靠后缘的部分只有从下方拍摄才看得到；观测不到时后缘会多出最长 0.45 mm（后带宽度）的一小段，β 偏大 1–2°。采集时必须有从下方拍的一圈（相机仍在板面之上）。
5. ARKit 链接假设相邻 3 s 内 ARKit 位姿漂移可忽略；真实数据里漂移是毫米量级，链接的帧只作补充。
6. 毂中心在旋转平面内垂直展向的位置取支架名义值（板中心），展向位置取两叶尖中点；R 取两叶尖距的一半。板贴歪时用 `--hub-xy` 修正。
7. 弦线定义为截面最远点对（前后缘连线），与 PE0 的"模具分型线弦长"定义不完全相同。
8. M2 的画面在本机只做了数据流核实（`tools/send_session.py` 发 20 帧，写出的文件与源文件逐字节相同），没有截图核对（本机无屏幕录制权限）。合并后未再重复这项核实。
9. 没有 OpenSCAD，`stand.scad` 未渲染核对；`make_board.py` 生成的 PDF 用 Quick Look 渲成图核对过版式，PNG 加白边后 24 个标记全部检出。
10. 未做：M6 的 PLY 是网格顶点点云，没有法向与颜色；Swift 侧只有 §2.3 的往返自测，没有 XCTest。App 图标已于 2026-09-23 接入 iOS 与 Mac 资源，见 §1.1。
11. 自测严格线（逐站 2% / 0.5°）未通过，见 §4.5；外侧（r/R ≥ 0.85）弦长偏短 6–10%。
12. 细融合里表面前后样本权重相等（`--w-back 1.0`）；试过后方权重 0.3，会把表面向内推 0.3–0.5 mm，弦长整体偏短。
13. 板解算位姿互检（`poses.py`）依赖 ARKit 位姿；前置路若没有 ARKit 位姿，互检与链接都不生效，只能靠板解算本身。

14. 轮廓法的掩码依赖叶片与背景的颜色差别。真实房间背景下 GrabCut 的表现没有验证；背景与叶片同色处会判错，`--sil-outliers` 只容忍少数帧。备选是在支架后放一块反差大的纯色板，或用 `--sil-no-grabcut` 直接拿深度投影范围当掩码。
15. 轮廓法求的是外形上的前缘点与后缘点。前缘是圆的，各帧边界线与前缘圆相切而不共点，求出的点在前缘点外侧，量级为前缘半径的零点几倍，没有修正。
16. 轮廓法需要有视线与弦线夹角足够大的帧。内侧站位桨叶角大（40° 以上），只有俯视角高的帧才满足；三圈的仰角为 +30°、0°、−25° 时内侧站位可用的帧少，结果的 `chord_views_*_sil` 列给出每个端点实际用了多少帧。
17. `summary.methods.projection` 是外包区域外接矩形的两边，含截面厚度，β 偏大 1° 到 4°；它与 PropellerScanner 的量法是否一致没有核对，只作记录。
18. 深度跟踪补位姿（`track.py`）只在合成数据上用人为扰动的初值检验过收敛范围；合成会话相邻帧相隔 20°，整个补位姿流程没有端到端运行过。

### 4.7b 桌面模式（2026-09-21）

默认使用 ARKit 位姿：桨平放在有颜色的桌面上、手持后置路绕拍，不用支架和标记板。做法、适用条件与第一份真实数据上的结果见 `notes/workflow_lab/2026-09-21_propscan_image_depth/DESIGN.md` §10 与 `pipeline/propscan/tabletop.py` 开头的说明。

```
cd app/PropScan/pipeline
.venv/bin/python reconstruct_tabletop.py <session_dir> --out <dir> [--prop-model APC 11x5 Sport] [--diameter-in 11] [--mask-source auto|vision|colour] [--posefix|--no-posefix] [--chord-aligned-per-station 5] [--chord-aligned-rounds 3] [--chord-aligned-mode aligned|random] [--chord-aligned-seed 0] [--chord-aligned-targets compare.json] [--chord-aligned-balance] [--debug]
.venv/bin/python tools/merge_tabletop.py <正面的输出目录> <反面的输出目录> --out <dir>
```

- `reconstruct.py` 会自动转到桌面模式：`meta.json` 的 `setup` 为 `tabletop`，或者没有这个键而抽查 12 帧都看不到标记板。Mac 端不用区分。
- `meta.json` 的 `setup` 为 `tabletop` 且 `pose_source` 为 `board` 时（iPhone 端勾选了“桌面上有 iPad 显示的标记板”，2026-09-23 起），`reconstruct.py` 把 meta 里的 `board` 按 `propscan.board.board_json` 写成输出目录里的 `board_from_meta.json`，转给 `reconstruct_tabletop.py` 时加上 `--pose-source board --board <输出目录>/board_from_meta.json`，见下面“标记板位姿”一节。没有写 `setup` 的会话和其它情况与以前相同。`board` 字段缺 `cols`、`rows`、`marker_mm` 或 `gap_mm` 时返回 2，不运行。转到桌面模式时日志里有一行写出完整参数。
- 型号在采集时没填的话用 `--prop-model` 补，用来找参照文件和标称直径；型号可以带空格，不用加引号，`reconstruct.py` 也认这个参数，所以 Mac App 的“附加参数”里可以直接写 `--prop-model APC 11x5 Sport`。知道标称直径时，站位与 c/R 按标称半径算，量得的半径写在 `compare.json` 的 `meta.R_measured_mm` 里作核对；`--measured-radius` 改用量得的半径。
- 原始视频里的帧比 frames/ 多三倍，先用 `tools/extract_raw.py <会话> <新会话> --every 1` 全部抽出来再运行，可挑的视角更多。
- `--debug` 把掩码叠加图存到 `out/tabletop_debug/`：橙线是搜索范围，绿线是分出的桨。
- 日志里有“视角覆盖”几行，按手机端实时提示的同一套分格（§3.5c）列出各圈已覆盖的度数和还缺的方位范围，方位以展向为 0°、从上往下看逆时针为正；同样的内容在 `compare.json` 的 `meta.coverage`。会话里有手机端写的 `coverage.json` 时，还会报告两端定位的差别。
- 输出与支架模式相同（`compare.json`、`sections.csv`、两张 PNG），主结果取轮廓法，没有深度法一栏。`meta.frame_selection` 记了视角覆盖与估计运动模糊，`meta.tilt_about_span_deg` 保留旧字段名，实际只是两叶桨叶角之差一半的中位数，不能据此认定整桨倾斜或误差已由平均抵消。
- 桌面模式输出的逐站不确定度诊断：`sections.csv` 和 `compare.json.stations` 都有 `beta_ab_gap_deg = |β_A−β_B|`（度）、`c_R_ab_gap = |c_A/R−c_B/R| / ((c_A/R+c_B/R)/2)`（无量纲，乘 100 得百分比），以及 `ab_reliable`。两叶弦长与角度都有有限值、弦长为正、角差 ≤ 1.5°、两叶外包区域均闭合才可信；若该站提供 `reliable_A_sil` 或 `reliable_B_sil`，还要求所提供的标志为真。缺值、缺闭合证据或求解不可信均不通过。没有求解可信列的旧结果可照常使用。这些差是两叶的全差，不是标准不确定度或置信区间；两叶共同偏差不能由此排除，不据此修正量测值。
- `summary.ab_quality` 的 `n_reliable_stations` 和 `unreliable_r_R` 统计 r/R 0.35–0.85；带 `_all_radii` 的字段覆盖所有输出站位。`summary.vs_uiuc`、`summary.vs_pe0` 保持全部站位的主结果（仍限于上述半径范围，有值才计入），`summary.primary_result = all_stations`；新增 `vs_uiuc_reliable`、`vs_pe0_reliable` 只用可信站位作参考，零站时误差为 null。日志同时打印两版，不能用筛站后的参考结果代替主结果。
- `beta_vs_rR.png` 与 `cR_vs_rR.png` 画两叶均值曲线，竖线两端是 A、B 的值；空心菱形表示不可信站位，实心表示可信。两叶缺值时不能画完整的 A–B 竖线，仍保留已有均值与不可信标记。
- `tools/merge_tabletop.py` 的主量测仍取各次扫描、各叶有效值的中位数，输出 `sections_merged.csv`；两项逐站差各取输入扫描中的最大值，`ab_gap_source = max_across_runs`（单次为 `blade_pair`）。仅当每次扫描该站都存在且可信时，合并站才可信；缺失扫描的差不当作零。合并图以中位数为中心，桨叶角竖线宽度为最大角差，弦长竖线宽度为最大相对差乘合并弦长；它们表示输入扫描的两叶差尺度，并非合并后的真实 A、B 或置信区间。原有四值极差列仍保留。旧版 CSV 没有新增列时从两叶原值重算。
- 两叶检查：`compare.json` 的 `summary.blade_A_vs_B` 按各站位实际采用的方法计算，记录最大角差、可检查站数及是否每站都不超过 1.5°；缺叶或外包区域开口时不通过。它与对 UIUC 的平均值误差是不同检查。`sections.csv` 的 `n_views_A/B_sil` 是截面网格的可见帧数中位数；实际端点帧数看 `chord_views_P/Q_A/B_sil`，二维能否定准看 `chord_two_d_P/Q_A/B_sil`，最后一次更新量看 `chord_last_update_mm/deg_A/B_sil`。更新量大说明不能把固定两轮更新视为已经收敛。`extract_sections(keep_contours=True)` 的 `chord_A/B` 保存最终端点，采用各叶统一后的切向坐标，与 `contour_A/B` 一致。
- 分出桨的办法（`--mask-source`，默认 auto）：在 macOS 上用系统自带的前景物体分割（Vision），不依赖颜色；`pipeline/tools/vision_mask.swift` 第一次用时由 `swiftc` 编译到 `pipeline/.build/`，要装有 Xcode 或命令行工具。Vision 不可用时退回按颜色分割，也可以用 `--mask-source colour` 指定。原因与对比见 DESIGN.md §13.10：2026-09-21 23:17 那份数据按颜色分割量得直径短 38%，换成 Vision 并修正慢漂移后弦长对 UIUC 中位 2.6%、桨叶角 0.63°。
- 按颜色分割有两种判据：饱和度（桨比桌面更接近灰色，并且低于周围背景的 0.6 倍）和色度（桨的颜色与桌面不同）。每个会话先用 14 帧试两种，日志里有一行“分出物体的判据”说明选了哪种；`compare.json` 的 `meta.split_method` 记着实际用的办法，用 Vision 时是 `vision`。两种判据各有失效的光照：灯下偏蓝的阴影、桌面反光、桨叶反射桌面颜色。找桨的位置那一步仍按颜色。
- 位姿慢漂移修正（`propscan/posefix.py`）：按桨自己的外形，分段修正 ARKit 位姿在几十秒以上的慢漂移。不写参数时自动决定：用 Vision 分割且选用帧的方位覆盖不少于 270° 才做，日志里有一行说明；`--posefix` 强制做，`--no-posefix` 强制不做。覆盖一整圈的两份真机数据修正后明显变好，只扫半圈的一份修正后弦长变差。用按颜色分割的掩码时它会把叶尖削掉，因为掩码本身常缺叶尖。
- 桨垫高时（翻面采集，下面垫着瓶子或罐子）：不用加参数，日志里有一行“桨的高度：按掩码 … mm”和一行“桨不在桌面上”。高度以 Vision 掩码为准，LiDAR 对离桌面十几厘米的小物体量得偏低 15 到 25 mm，只作核对。支撑物当作过桨心的竖直圆柱（求各站位前后缘点时挪到两叶尖中点下面，见下面“前后缘点迭代到收敛、支撑物圆柱放到两叶尖中点下”一节），半径由掩码量，它在画面里占的区域当作不是物体，所以 r/R 小于圆柱半径的站位量不了。`--on-table` 强制按贴着桌面处理（2026-10-03 起 `reconstruct.py` 在 meta.json 的 `support` 为 `table` 时自动加上；为 `slender` 或没记时照旧求高度）；`--support-radius-mm` 指定半径。第一次真机数据（2026-09-22 用碘伏瓶）弦长对 UIUC 2.05%、桨叶角 1.07°、直径短 6.8%，做法与排查见 DESIGN.md §13.11、§13.14。细柱支撑物（笔帽一类，2026-10-03）：跨过 5 mm 以内掩码缺口量的宽度中位数小于 20 mm 时按细柱处理（粗的支撑物原来量不出时也改用这组宽度，`meta.support.bridged`），日志“支撑物半径”一行后面注明“细柱”，`meta.support` 多 `thin`、`thin_widths_median_mm`、`thin_widths_n`；粗的支撑物结果与原来逐位相同。量得的直径超过 60 mm（§3.3 支撑物要求的上限）时不可信（2026-10-04）：侧视帧里 iPad 外形以外用 Vision 掩码，人在桨后面时身体、手臂也算前景，掩码求的桨心沿展向又会偏（10-04 会话偏约 27 mm），量的那一行不过支撑物，那次量得 93.8 mm、按它遮掉后所有视角都对不上，流水线在第 5 步停下。这时改按每帧离轴最近、宽 6 到 60 mm 的一段，各帧离轴距离取中位数、只留差 8 mm 以内的帧，宽度取八成分位，`meta.support.nearest_segment` 记被拒的半径与离轴中位数；日志另有一行“支撑物宽度”（两组宽度的一成、中位、九成）。Swift 版 `Geometry/SupportRadius.swift` 同步。9-23 正面（碘伏瓶 29.8 mm，直径 59.6 mm）不触发，`sections.csv` 与 `alignment.json` 与改前逐字节相同。整桨倾斜（2026-10-03）：日志“整桨相对板面的倾斜”一行与 `meta.prop_tilt`，绕弦向由同一 r 上两叶弦中点的高度差求，绕展向由两叶桨叶角差求（另与原点沿展向的偏差一起拟合）；`--tilt-correct chord|both` 按估计值把桨系转正后重取截面（默认不转），`--test-tilt-deg 绕弦向 绕展向` 只供检验。展向线筛视角（`filter_views_by_span`）另按 −8° 到 8° 的斜线试，平均落在掩码内的比例高 0.05 以上才按斜线判（桨不歪时不变）。见 DESIGN.md §13.36。
- 贴着弦线看的帧（2026-10-05，两遍法，`notes/workflow_lab/2026-10-05_capture_v2/REPORT_D.md`）：第一遍用按视角分格选的 120 帧算出各站弦线，再在 r/R 0.30–0.90 每站每叶补最多 `--chord-aligned-per-station`（默认 5）张视线离该站弦平面 3° 以内、方位与展向夹角 60° 以上的帧，分割后掩码面积超过原视角中位 1.8 倍或展向线不在掩码里的帧去掉、按排名往后补（最多 `--chord-aligned-rounds` 轮），与原视角一起重取各站前后缘点；补的帧在 `tabletop_masks.json`、`board_poses.json` 里标 `chord_aligned`，加帧前的截面写在 `sections_pass1.csv`。10-04 会话：对 PE0 11x9 的 c/R 中位差 0.43% → 0.24%、β 0.89° → 0.86°、chord_spread 中位 0.574 → 0.508 mm，但两叶角差超过 1.5° 的站由 1 个变 3 个（可信站 10/11 → 8/11）；140 张候选只留下 45 张，去掉的多是桨叶后面的笔记本电脑、手臂、衣服被分进了掩码，所以采集时低处侧面的桨叶后面不要有东西。写 0 关掉，结果与以前相同。对照运行（2026-10-08，任务 G，`REPORT_G.md`）：同样的两遍流程、每站每叶同样张数改补不贴弦的随机帧（`--chord-aligned-mode random`，张数按 `--chord-aligned-targets` 取一次贴弦运行的 compare.json），c/R 中位 0.64%、chord_spread 0.652 mm，比加帧前还差，所以 c/R 的改善来自帧贴着弦线，不是帧数增加；β 中位随机组 0.64° 反而比贴弦组小，但贴弦组把外段的最大差从 2.41° 压到 1.71°。可信站 10/11 → 8/11 不是两叶张数不对等造成的：0.40、0.60 两站加帧前的两叶角差已是 1.46°、1.47°，紧贴 1.5° 线，加任何一批帧都会动 0.1° 到 1.4°；两叶张数取较少的（`--chord-aligned-balance`）只回到 9/11，不设为默认。新查到：给一叶补的贴弦帧主要抬高的是另一叶的 β（只加 A 叶 18 张时 βA 几乎不动、βB 在 0.60–0.80 升 0.44° 到 0.72°，反过来也一样），看图发现这些帧里远处那片桨叶的掩码会沿 iPad 黑边框延伸，原因待查。汇报可信站数时要同时列每站两叶角差。
- `--min-elevation`（默认 15）：只用仰角不低于这个值的帧。平视圈的帧现在会把结果变差，原因未查清，先不用；写 0 全部用上。
- 适用条件：找桨的位置要求桌面与桨的颜色分得开；桨周围一个半径之内没有别的东西；视角要绕够一整圈，只扫半圈时桨叶角会差十几度；要有 ARKit 位姿，所以只支持后置路和前置路的 ARKit 方式。
- 已知限制：位姿取 ARKit 未精修；桨的下表面看不到，只出弦长与桨叶角；外段 r/R 0.75 以外的桨叶角目前偏小 2° 到 5°；按颜色分割时 GrabCut 精修在 4K 下每帧要几秒，可用 `--no-grabcut` 跳过，用 Vision 时不做 GrabCut。

#### 标记板位姿（2026-09-23 起；第一份带板真机数据只从一侧拍，几何结果未验收）

Mac App 里照常点“开始重建”即可：会话的 meta.json 记着 `pose_source` 为 `board` 时，`reconstruct.py` 自动改用标记板位姿（2026-09-23 接入，见上一节列表）。`reconstruct.py` 本身不接受 `--pose-source` 参数，不要把它填进附加参数；用不用板由 meta.json 决定。要在同一个会话上比较两种位姿，直接调用 `reconstruct_tabletop.py`，不写 `--pose-source` 就是原有的 ARKit 流程：

```sh
cd app/PropScan
pipeline/.venv/bin/python pipeline/reconstruct_tabletop.py /path/to/session \
  --out /path/to/result --prop-model APC 11x5 Sport \
  --pose-source board --board fixture/ipad13/board_ipad.json
```

显示端首选 iPad 上的 PropScan App（§3.3）：App 包里的 `board_ipad.json` 就是 `fixture/ipad13/board_ipad.json`，按其中每个标记的 `bits` 黑白格画矢量矩形。13 英寸 iPad 用的板有 8×6 个 DICT_4X4_50 标记，编号 0–47（编号 = 行 × 8 + 列，第 0 行在上），标记边长 22 mm、间距 6 mm；标记区域 218×162 mm，含四周 6 mm 白边为 230×174 mm。整块板应在屏幕内，不会自动缩小。`--board` 用 `fixture/ipad13/board_ipad.json`，或者重建输出目录里由 meta 生成的 `board_from_meta.json`，两者标记编号与四角坐标相同；都不能换成 A4 版的 `board.json`。

App 画法的核对（2026-09-23，`pipeline/tools/check_app_board.py --out <目录>`）：用 `swiftc` 把 App 的 `BoardDrawing.swift`、`SessionMeta.swift`、`BoardCanvas.swift` 与 `render_board_check.swift` 编在一起，画三张图，再用 OpenCV 检测。结果：CoreGraphics 一次填充、10 像素/毫米的图和 SwiftUI `ImageRenderer` 渲染 `BoardCanvas`（1376×1032 pt、每 pt 0.19242 mm、2 倍）的图，48 个标记全部认出，按位置分行分列后编号 = 行 × 8 + 列；四个角与按 JSON 算出的位置最大差 0.06 像素和 0.40 像素，后者主要是 SwiftUI 把整块板对齐到整像素，去掉整体平移后最大 0.15 像素（0.015 mm）；相邻黑格共边处 1660 处全黑（最大灰度 0）。逐个矩形分开填充的对照图在共边处最大灰度 64，说明这项检查查得出白缝。这只核对画法，不代表 iPad 屏幕上的实际尺寸，真机上仍要用尺量 100 mm 校准线。9-23 傍晚板外改黑后加了一项：三张图四角的灰度要等于 JSON 的 `display.background_rgb` 换成的灰度（差不超过 3），`render_board_check.swift` 的板外颜色也改为读 JSON；重跑结果 48 个标记全部认出、编号对、角点最大差 0.06 与 0.40 像素、一次填充的共边全黑，四角灰度都是 0。

网页版改为备用：`fixture/ipad13/board_display.html` 是同一块 8×6 板，复制到 iPad 用浏览器打开，不需要联网。`make_board.py --out <目录>` 不带 `--ipad-*` 参数时生成的是另一套 7×5 板（24 mm，编号 0–34，含白边 216×156 mm），不能与 8×6 的 JSON 混用。网页版的用法：iPad 横屏，浏览器缩放 100%，先选常见 264 ppi / 2× 的 `0.19242 mm/CSS px`，或 mini 326 ppi / 2× 的 `0.15583`；型号未知时必须用尺核对下方 100 mm 线。若实际量为 L mm，把输入值乘以 L/100 再量一次。点击“全屏并隐藏界面”，双击恢复；浏览器不支持全屏时只隐藏界面，需再次确认整块板可见。预设和桌面渲染验证不能替代真机尺量。

桨直接放在板中央，或把架桨的瓶子放在中央；叶尖可以伸出屏幕。保留四周分散的标记，采集中固定 iPad、桨和支撑物的位置。仍保留会话中的 ARKit 和深度数据供选帧、遮挡补位姿及高度核对使用。找桨与分割在板模式下先按“与应有的屏幕画面不同”判断（2026-09-23 起，见下面“板模式找桨与逐帧掩码”），不再只靠颜色；这套判据失败时才退回颜色判据。视角要绕满一圈，只从一侧拍的会话能走完全流程，但弦长和桨叶角没有意义（见下面 14:05 会话的结果）。

2026-11-20 起，`meta.json` 带 `board_gate`（`board_gate_v1`）的会话按与手机相同的规则判定与解位姿：1/4 缩小图检测、原图细化角点、固定向内偏差 0.22 mm、固定门槛 4.0 px（`propscan/board_gate.py`，§2.4）；下面说的是没有这个键的旧会话的做法，结果不变。板模式在 4K 原图上解位姿，默认至少 4 个标记；重投影 RMS 的门槛默认按本会话的残差分布定（中位数加 3 倍稳健标准差，限制在 2 到 4 px，2026-09-23 定，见下面“板位姿残差的来源与门槛”），`--board-max-rms-px` 可指定固定值，`--board-min-markers` 可调标记数。解位姿前先估计并补偿标记黑框的向内偏差（默认做，`--no-board-inset` 关掉，见下面“标记向内偏差”）。板坐标原点在板中心，+X 向显示页右、+Y 向上、+Z 朝屏幕外，桌面固定为 z=0。LiDAR 只核对法向夹角与板中心处高度差，不改变该平面。没有通过门槛的帧（标记不足 `--board-min-markers` 个或 RMS 超门槛）默认不补、不进入选帧与重建（`--board-bridge none`，2026-10-25 Andy 定；结果见 `notes/workflow_lab/2026-10-25_no_bridge/REPORT.md`、DESIGN.md §13.51）：`board_poses.json` 仍逐帧记它们的标记数、RMS 与拒绝原因，`source` 为 `rejected`、`used_for_reconstruction` 为 false，不写板世界系矩阵；候选帧按报告的 `accepted_session_offsets` 过滤，之后的桌面核对、找位置、选帧、贴弦补帧与覆盖统计都见不到这些帧。`--board-bridge arkit` 是对照（2026-10-25 之前的默认做法）：从时间上最近的合格板帧按 ARKit 相对运动补出，来源记为 `arkit_bridged`，补帧跨度越大保留的 ARKit 漂移可能越大，需核对 `anchor_dt_sec`。两种都在全程没有合格板帧时停止，不能悄悄改用 ARKit 世界系；`none` 时有合格板位姿的帧不足 12 张也停止。Mac App 经 `reconstruct.py` 调用时用默认值，`reconstruct.py --board-bridge` 可转给它。`tools/incremental_reconstruct.py` 与 Swift 的 `BoardPoseTracker`（Mac 端逐步重建）仍按 ARKit 补帧，没有一起改。板模式默认关闭外形位姿修正，`--posefix` 可强制打开。

输出 `board_poses.json` 逐帧记录检测矩阵、最终矩阵、标记数、RMS、来源（`board`、`rejected`，对照时 `arkit_bridged`）、拒绝原因、是否用于重建、补帧参照帧和时间差；成功选帧后还记录 `selected_for_reconstruction`。顶层另有 `bridge`、`n_board`、`n_rejected`、`n_candidates`、`rejection_reasons`（按原因计数）与 `accepted_session_offsets`（2026-10-25 加）。矩阵名带 `_mm` 或 `_m` 表示平移单位，旋转无单位。`arkit_board_drift.png` 用第一张合格板帧对齐两套世界系，画 ARKit 减板位姿的相机中心 XYZ 差和相对转角；灰色叉号为补帧，不能当成独立漂移测量。`board_plane_check.json` 在找桨前保存 LiDAR 核对值，成功重建时 `compare.json` 的 `meta.table_plane.lidar_check` 也保存同一结果。`board_poses.json` 另有 `marker_edge_inset_mm`（补偿用的向内偏差）、`marker_edge_inset`（逐帧估计值）、`rms_summary`（RMS 分布，含不补偿时的中位数）和 `distortion_check`（镜头畸变诊断）；逐帧另记 `reprojection_rms_px_uncompensated`、`inset_camera_shift_mm`、`inset_rotation_change_deg`。`board_inset_effect.png` 按时间画补偿前后的 RMS、相机中心的距离和相对转角。`compare.json` 的 `meta.board_poses` 带这些汇总，`meta.board_occlusion` 记板判据用的屏幕与外形尺寸。板厚、屏幕显示层与玻璃顶面之间的距离未作标定，这些偏移需真机核对。

离线验收脚本 `pipeline/tools/test_tabletop_board.py` 从 HTML 中的实际 SVG 栅格化，检查全部标记（个数按 board json 取，13 英寸版 48 个）的编号和角点朝向，再生成 56 个 3840×2160 视角，距离 0.3–0.5 m、仰角 15–80°，加入高斯噪声、轻微模糊、JPEG 压缩及部分遮挡。该脚本生成的是只有板、没有桨的会话；它不验证两种位姿下的弦长 0.5% / 桨叶角 0.2° 一致性，也不代表真机屏幕尺寸、反光或滚动快门已验收。

```sh
pipeline/.venv/bin/python pipeline/tools/test_tabletop_board.py \
  --display /path/to/board/board_display.html --board /path/to/board/board_ipad.json \
  --out /path/to/board_test
```

##### 标记向内偏差

2026-09-23 14:05 第一次带 iPad 板的真机会话（`20260923_140515_rear_prop`，372 帧 4K）里，每帧检出 32 到 40 个标记，但按板文件的名义四角解 PnP，重投影 RMS 中位 2.69 px，364 帧里没有一帧不超过 2 px，流水线在第 2 步停下（返回码 3）。残差不是镜头畸变、卷帘快门或过曝造成的，而是固定在板上：每帧同一角点的残差方向一致，按角点平均后四角都指向标记中心，即每个 22 mm 的标记看起来小约 0.4 mm。换 OpenCV 的角点提取方法（不细化、亚像素窗 3/5/9、轮廓、AprilTag），向内偏移都在 0.18 到 0.32 mm，所以是屏幕显示或成像使黑格的边向内缩了一点。画面上能看到原因之一：白格的光晕把邻近的黑格抬亮，黑格离白格 5 px 处灰度约 55，25 px 处约 25（全分辨率，约 0.16 mm/px）。

补偿方法（`propscan/tabletop_board.py` 的 `estimate_marker_inset`、`propscan/board.py` 的 `BoardPoseEstimator.marker_inset`）：在追踪正常的候选帧里均匀取检出不少于 16 个标记的 40 帧，每帧把检出的角点与名义四角拟合一个单应，把角点用单应的逆映回板面，映回点减名义位置，按四角各自指向标记中心的方向取分量，全部角平均再除以 2，得到每条边向内缩的毫米数 s；各帧取中位数。单应只吸收整块板的透视，吸收不了每个标记各自缩小，所以缩进量留在残差里。之后所有帧按"每个标记四角都向内移 s"的板几何解位姿。运动模糊大的帧估出的 s 偏大（模糊不到 2 px 的帧中位 0.195 mm，超过 16 px 的帧 0.433 mm），中位数不受少数这样的帧影响。

14:05 会话的结果：s = 0.216 mm（逐帧 10% 到 90% 分位 0.180 到 0.410 mm）；RMS 中位 2.69 → 2.06 px，不超过 2 px 的帧 0 → 168/364；补偿前后相机中心相差中位 0.54 mm、最大 5.56 mm，转角相差中位 0.061°、最大 0.748°，所以这项偏差要补偿，不能只放宽门槛。板与 LiDAR 桌面的核对：法向夹角 2.17°，板中心处高度差 −7.2 mm（iPad 厚 5.1 mm 加玻璃，且 iPad 因后摄凸起平放时略翘）。合成数据（`tools/test_tabletop_board.py`，标记没有向内偏差）估出 0.016 mm，位姿误差仍在验收线内，说明这一步不会凭空造出偏差。

##### 板位姿残差的来源与门槛

补偿后仍有 196/364 帧超过 2 px。固定 2 px 的门槛会把这些帧改成按 ARKit 相对运动补出，反而把 ARKit 的漂移带回来，而这些帧的残差主要是角点噪声和运动模糊（不是位姿解错：只拟合单应的 RMS 与 PnP 的 RMS 逐帧相关 1.00），所以门槛改为按本会话的残差分布定：中位数加 3 倍稳健标准差，限制在 2 到 4 px（这份数据 3.47 px），只拒绝残差明显高于本会话大多数帧的（运动模糊大的）。`--board-max-rms-px` 给了数值就按数值。剩下的残差按来源：

- 几乎都是非透视的部分：只拟合单应（不用内参）的 RMS 中位 1.76 px，与 PnP 的 RMS 逐帧相关系数 1.00，说明不是内参或位姿解错了，而是角点本身偏离一个平面透视。
- 运动模糊：模糊不到 2 px 的 175 帧 RMS 中位 1.94 px（100 帧不超过 2 px），4 到 8 px 的 2.25 px，8 到 16 px 的 2.74 px，超过 16 px 的 30 帧 3.39 px、一帧都过不了。
- 镜头径向畸变：用一半的清楚帧估 k1 k2（各帧内参先换成同一个参考内参），另一半核对，RMS 中位 2.01 → 0.98 px，不超过 2 px 的比例 43% → 76%。以像心为中心的径向模型比以板中心为中心的模型解释得好（各只估一个参数、取最好的值时，模糊不到 4 px 的 245 帧 RMS 中位 0.94 对 1.30 px；板中心离像心最远的四分之一帧 0.86 对 1.48 px），而且以板中心为中心的模型要每 100 mm 外移 0.6 到 0.8 mm，屏幕像素不会这样，所以是镜头，不是屏幕。抽查 3 帧单独拟合的径向系数（board_mask.py 的对准改正）为 0.055 到 0.091，与整段只估 k1 的 0.082 一致。

##### 镜头径向畸变（诊断；`--board-undistort` 可选，默认不做）

每次板模式运行都在日志和 `board_poses.json` 的 `distortion_check` 里报告本会话估出的 k1、k2 和核对帧 RMS 的变化。这一步最多用 160 帧（标记不少于 16 个的帧里按时间均匀抽样，标定与核对各半，`DISTORTION_CHECK_MAX_FRAMES`）：OpenCV 标定把每个视图的 6 个外参一起解，矩阵大小随帧数平方增长，2026-09-23 晚 3683 帧的整圈采集曾在这一步停了 35 分钟没有结果、占 3 GB 内存；抽样后几秒完成，位姿不受影响。14:05 会话：k1 +0.179、k2 −0.490（只估 k1 时 +0.082），离像心 600 px 处径向偏移约 4.8 px。按带畸变的模型解位姿，相邻帧相对运动与 ARKit 相对运动之差（231 对清楚的相邻帧）由中位 0.36 mm、0.044° 降到 0.31 mm、0.034°，达到"RMS 中位再降 0.3 px 以上且位姿更平滑"的条件；但两种模型解出的相机中心相差中位 4.5 mm、最大 9.3 mm，转角相差 0.29°，差得不小。

流水线其余部分（找桨、掩码、粗外形、截面）的投影全按无畸变针孔模型，所以不能只在 PnP 里加畸变。按这份数据的 k1 k2 算桨所在高度（板面以上约 98 mm）的点：现在的做法（针孔位姿加针孔投影）与带畸变的真实位置相差中位 5.1 px、叶尖 6.3 px；只在位姿里加畸变、投影仍按针孔，叶尖处变成 16.6 px。一致的做法是读图时先去畸变，`--board-undistort` 就是这样做的：只估 k1（k2 为负，外推到画面四角会反折），位姿按带畸变的模型重解，每帧读图（`tabletop.read_bgr`）先去畸变、内参不变，检出的角点也换成去畸变后的坐标。14:05 会话上它使 RMS 中位变成 1.14 px、270/364 帧不超过 2 px，LiDAR 核对为 2.00°、−6.1 mm。因为这份数据只从一侧拍，弦长和桨叶角都没有意义（见下），它对几何结果的影响没有验收，所以默认不开。ARKit 模式用的是同一台相机，同样没有考虑这项畸变，ARKit 模式未改动。

##### 板模式找桨与逐帧掩码

原来的两种颜色判据假设"桌面单一颜色、桨是唯一的中性色物体"，黑白板不满足：14:05 会话里饱和度判据因范围内饱和度中位只有 26 到 38 而跳过；色度判据把板的无彩色当成桌面，掩码完全反了；在逐帧分割时饱和度判据把整块 iPad 当成物体，而且各视角面积很一致（离散 0.02），按原来"面积一致优先"的规则会被选中。Vision 在侧视、背景杂乱的帧里分得很好，但俯视的帧会把一整块黑白板当成前景，用它求桨的高度得到 23 mm（实际约 98 mm）。

板模式（`--pose-source board`）改为按"看到的和应该看到的不一样"找遮挡物（`propscan/board_mask.py`），默认开启，`--no-board-occlusion` 关掉：

- 应有的画面：按板 json 的 markers（bits：1 白 0 黑，含外圈黑边，行 0 在上，每格 marker_mm/6；json 没有 bits 时按 ArUco 字典生成，与 fixture 的 bits 48 个全同）、白边 display.margin_mm（含白边 230×174 mm）、板外屏幕区域、屏幕可显示区 265.19×199.14 mm、整机外形 281.58×215.53 mm（苹果尺寸图，§3.3，都以板中心为中心）画出区域图，按每帧的板位姿投到画面里。机身厚 5.1 mm，斜着看时露出的侧面、外形和屏幕的圆角当作两种区域都可能。
- 对准：位姿按针孔模型解，镜头畸变使远离像心处差几个像素，所以每帧用本帧检出的标记角点拟合一个改正场（仿射加一个 r² 径向项），抽查的清楚帧对准残差由 2.2 px 降到 0.7 px，模糊的帧改善较少（4.4 → 3.3 px）；被桨挡住的标记检不出来，那里靠外推，离检出的标记越远允许的对准误差越大（3、6、10 px 三档，模糊的帧按残差放大）。
- 各区域在画面里的颜色每帧从画面本身量，不用设定值。黑格、边框的亮度按离最近亮区的距离分档量（上面说的光晕）；暗区只看"比应有的亮了多少"（灰度高出 35 算遮挡物），因为黑色玻璃上常有偏色但不亮的环境反光（14:05 会话边框上一块偏青的反光约 BGR [55, 42, 16]，桨约 [99, 111, 115]）。亮区看颜色差（阈值 30 到 60）。落在相邻两区颜色连线上的像素（边缘的混合色）不算遮挡物；中性灰的桨在黑白格边缘附近几个像素内因此判不出来，留下的细缝用闭运算补上。
- 板外屏幕区域的颜色也从画面量；`--board-background-gray` 只在这一区域量不出来时用来推算，不写时取板 json 的 display.background_rgb（现在是黑 0），没有就取 128。14:05 会话采集时 App 显示的是中灰 128，运行时传 `--board-background-gray 128`。
- iPad 外形以外（桌面）：默认（macOS 上 `--mask-source auto`）用 Vision 的掩码，屏幕以内仍按板判据；外形边上一圈也用 Vision。`--mask-source colour` 时桌面部分按"与桌面颜色不同"判断（先饱和度，再色度），桌面模型只用外形以外的像素估计，只在紧贴桨的一条带子里找物体，外形边上一圈判不了的像素记为"不知道"（掩码里当作看不到，找与毂相连的那一块时当作连通的，叶尖越过 iPad 外形时中间隔着这一圈）。14:05 会话里颜色判据在杂乱的桌面上会漏掉叶尖或把键盘连进来，Vision 在这些帧里分得干净，所以默认用 Vision。
- 用到的地方：找桨（`locate_prop` 先只用板判据，失败再用颜色判据）、求桨的高度（`height_by_masks` 用板判据的掩码代替 Vision）、量支撑物半径、逐帧掩码（`colour_views`；板判据的边界已由应有的屏幕画面定出，不做 GrabCut）。`choose_split_method` 在板模式下只要板判据在试的帧里多数成功就用它，不按面积一致程度选。瓶子仍按原来的支撑物逻辑处理。ARKit 模式完全不变：改动后 2026-09-22 17:31 会话（`--mask-source` 默认，不带 `--pose-source`）的 `sections.csv` 与改动前逐字节相同（19 行 45 列），`compare.json` 除用时外相同，日志除时间外相同。
- 其它参数：`--view-bin-deg AZ EL` 是按视角挑帧的分格大小（默认 10 8，与原来相同），只扫了一小段方位的会话默认分格选出的帧不足 12 张时可以改小。
- 限制：屏幕尺寸按 iPad Pro 13 英寸写死（json 的 display 里有 `screen_mm`、`outer_mm` 时用它们），圆角半径未核对；桨在黑格上、紧贴黑白格边缘平行走的一段边界判不出，靠闭运算补；屏幕以内的边界没有做亚像素细化，目测半分辨率叠加图，黑格上个别地方偏出 1 到 3 个像素（全分辨率 2 到 6 px），没有逐像素量过；每帧掩码在 4K 全分辨率上算，比只用 Vision 慢，14:05 会话整条流程约 8 分钟。

##### 整圈采集的找桨失败与图案判据（2026-09-23 晚）

2026-09-23 21:01（正面，3683 帧）与 21:09（反面，2728 帧）两份整圈采集，板位姿都正常（2440、1957 帧通过，门槛自动定到 4 px），但都在"在桌面上找到桨"这一步结束。画出找位置用的 41 帧的掩码（`pipeline` 之外的诊断脚本，未入库）看到两个原因：

1. 板外按颜色判"桌面上的东西"时，杂乱的桌面（木纹、键盘、笔、纸、衣服）整片被判成物体，与叶尖连成一块或者比桨大而被选中；整圈采集里慢慢移动的低圈、平视帧最清楚，按清楚程度挑帧会把这些帧都挑进来，而这些帧里桨根本不在屏幕范围内。
2. 屏幕以内逐像素比颜色差要求应有画面与实拍对准到几个像素以内。整圈采集离得远（每像素约 0.28 mm，一格 3.7 mm 只有 13 像素，找位置时再缩到四分之一）又有运动模糊，每个黑格的边缘都被判成一圈"物体"，连成网接到桨上，最大的一块细长比只有 1.5 到 2.4（要求 3）。放宽对准误差没有用：放到 8 px 后白格的核心被腐蚀光，量不到白色，整块板都被判成物体。

改动（`propscan/board_mask.py`、`propscan/tabletop.py`、`reconstruct_tabletop.py`）：

- 找位置只用从上往下看（相对板中心仰角不低于 30°）的清楚帧，且只看屏幕外形以内（`table_roi` 置空）；求高度用的逐帧掩码（`_board_masks`）同样只看屏幕以内。
- 屏幕以内加"图案判据"（`occlusion_mask(pattern=...)`）：在约一格半的窗口里算应有 0/1 图的局部标准差（应有对比）和实拍亮度按白格、黑格颜色归一后的局部标准差（实际对比），应有对比不低于 0.25 而实际对比不到它的 0.4 倍就是被挡住；对准差几个像素、模糊几个像素都不影响，阴影只按比例压低对比也不影响；应有对比很低的地方（白边、黑底、大块同色格内部）仍用颜色差。`"only"` 只用图案判据（粗，边界精度约半格；找位置、求高度用），`"gate"`（缺省，轮廓用）把颜色差判出的像素只保留离图案判据结果一格半以内的，远处的格边网去掉，桨边上仍是颜色差的精度。
- 找位置时桨的高度先按手机端 `coverage.json` 里 `board.prop_above_board_used_m`（2026-10-03 前是手机 LiDAR 与中线一致性定的，之后是低角度量的中间高度），后面按掩码再求；只看屏幕以内时叶尖伸出屏幕的部分丢掉，按两端一致性搜高度会搜到 50 mm。板判据下两端距离的下限由 1.5R 放到 1R（反面按手机端的 111.5 mm 换算后全部短于 1.5R）。
- 镜头畸变核对最多取 160 帧（见上一节）。

正面 21:01 会话（`reconstruct.py <会话> --out <目录> --prop-model APC 11x5 Sport --sil-debug`，用时 679 s）：找位置用 937 帧里的 41 帧、7 帧一致；高度按掩码 88 mm（一致性 104、LiDAR 毂顶 100、手机 103.5，哪一个更准未核）；按视角选 120 帧，覆盖 360°；面积和位置筛掉 46 个视角剩 74 个；直径 10.774 in（−2.06%）。r/R 0.35 到 0.85 弦长对 UIUC 中位相对误差 2.91%、桨叶角中位差 0.67°，对 APC PE0 0.66%、1.17°，两项都在验收线以内（5%、1.5°），第一次带板通过；可信 5/11 站（0.65 到 0.85），0.35 到 0.60 两叶角差 1.6° 到 4.9° 记为不可信；0.80、0.85 弦长比 UIUC 大 7.2%、9.8%，与 PE0 差 0.4%、0.6%。反面 21:09 会话（用时 556 s）：找位置 12 帧一致；高度按掩码 97 mm（一致性 112、LiDAR 104、手机 111.5）；直径 10.654 in（−3.15%）；对 UIUC 弦长中位 2.89%、桨叶角 0.94°，对 PE0 0.55%、1.62°（桨叶角对 PE0 超线 0.12°）；可信 7/11 站。正反面合并（`tools/merge_tabletop.py`）：对 UIUC 2.87%、0.76°，对 PE0 0.61%、1.31°；可信 4/11 站（两面都可信才算）。0.80、0.85 弦长两面都比 UIUC 大 7% 到 10%、与 PE0 差不到 1%，是参照之间的差别。（2026-10-03 补：这里的掩码高度 88、97 mm 后来查明有误。`notes/workflow_lab/2026-09-25_height_freeze/REPORT.md` 查出 87.5 mm 是打分缺陷造成的错解，修正后掩码高度为 98.5、101.5 mm，最终掩码上展向线的平台中心为 100.5、102.0 mm；手机低角度量的中间高度为 99.8、105.4 mm，见 DESIGN.md §13.34。）

桨的高度对结果的影响（2026-09-23 深夜，`--prop-height-mm` 检验用参数）：三种高度的口径不同，LiDAR 量的是毂顶，掩码和一致性求的是桨的中间高度，毂顶比中间高度高约 8 mm；按同一口径比，正面掩码 88 / LiDAR 折算 92、反面 97 / 96，相差不到 5 mm。同一份正面数据把高度由求得的 88 mm 改成 100 mm 再算一遍：r/R 0.50 到 0.85 弦长相差不超过 1.1%、桨叶角不超过 1.0°，0.55 和 0.60 的两叶角差由 4.5°、2.4° 降到 0.9°、0.7°，可信站 8/11；但支撑物半径由掩码量成 52.9 mm（88 mm 时 24.0 mm），r/R 0.35 到 0.45 被当作支撑物遮住而丢失。掩码法求高度本身有约 10 mm 的运行间波动（同一份数据两次运行 88 与 97 mm，找位置那一步选的帧不同）。结论：高度差 10 mm 对 0.5 以外的截面影响在验收线的五分之一以内，主要通过支撑物遮挡和内段站位起作用；下一步的做法见 `DESIGN.md` §13.28 补记（由外壳本身量毂顶和桨的中间高度，再定截面平面；支撑物半径只在紧贴桨下面的一段量）。

回归：14:05 会话（只从一侧、372 帧）用新代码找到桨（19 帧），高度按掩码 82 mm（原 94、LiDAR 95），按视角只选出 11 帧（原 28）不足 12 张而结束；这份数据本来就不够（覆盖 60°，原结果弦长误差 55%），不作验收依据。

##### 前后缘点迭代到收敛、支撑物圆柱放到两叶尖中点下（2026-09-24）

依据是两叶桨叶角差的分析（`notes/workflow_lab/2026-09-21_propscan_image_depth/abgap_2026-09-23.md` 第 3.1、3.2、4 节）：正面、反面两份整圈采集的两叶角差以逐站位的随机误差为主，查明的来源有三个。

1. 各站位的前后缘点没有算到收敛。原来固定算两遍，第 2 遍只在第 1 遍端点外 3 mm 以内找边界，求公共点的 Huber 尺度固定为 0.1 mm，远小于各视角边界线的离散（0.65 到 1.4 mm）。第 2 遍相对第 1 遍的变化中位 0.6° 到 2.9°，接着算下去会在两个值之间来回。
2. 支撑物圆柱按找桨步骤给的桨心放。这个桨心偏离两叶尖中点时，看不到的区域偏向一叶。
3. 支撑物半径在顶面（桨的中间高度）以下 12、25、40 mm 处量。桨高求对时，12 mm 那一档会量到叶片。按当前代码不指定桨高重新处理正面（front5），半径量成 66.5 mm，r/R 0.35 到 0.45 两叶都没有值，0.50 的 A 叶只有 3 个视角。

改动（`propscan/silhouette.py`、`propscan/tabletop.py`、`propscan/report.py`、`reconstruct_tabletop.py`）：

- 前后缘点最多算 12 遍，两端移动都小于 0.05 mm 就停。每遍在上一遍端点外 6 mm 以内找边界。Huber 尺度取各线到当前点距离中位数的 1.5 倍，不小于 0.3 mm。第 3 遍起每遍只朝新结果走一半。
- 算到 12 遍仍在动的站位，取最后两遍的平均，并记为未收敛：`sections.csv` 的 `chord_converged_A/B_sil` 为 False，`chord_passes_A/B_sil` 记遍数；`compare.json` 的 `summary.sil_unconverged` 列出这些站位；日志有一行“前后缘点迭代”。
- 第 1 遍有一端取不到边界，或一端用到的视角不到另一端的一半时，外包区域的离群数加倍重雕，最多到 4 倍。实际用的离群数记在 `sections.csv` 的 `carve_outliers_A/B_sil`，日志有一行“外包区域离群数由 … 加大后重雕的站位”。
- 叶尖定准、桨系原点移到两叶尖中点之后，`recentre_support` 把支撑物圆柱挪到两叶尖中点下面，用 `colour_views` 存下的切掉圆柱之前的掩码重算各视角看不到的区域。粗外形和位姿修正仍用原来的位置。日志有一行“支撑物圆柱：找桨步骤给的轴离两叶尖中点 … mm”，`compare.json` 的 `meta.support` 记 `axis_offset_before_mm`、`axis_to_hub_mm`。
- 支撑物半径改在顶面以下 25、40、55 mm 处量；低于支撑物底面以上 5 mm 的一档不量。交给 Vision 分桨的裁剪带只到桨下 20 mm，量不到这几档，所以对侧视的帧另用一条下沿在顶面以下 65 mm 的带子再分一次，只用来量半径。板判据量半径用的带子也放到同样低。
- 只改桌面模式。支架模式的截面仍按一遍、3 mm、0.1 mm 算；叶尖定准的 Huber 尺度仍为 0.1 mm。

阻尼和重雕两项是在缓存上比较之后加的，依据如下：

- 阻尼：在正面的视角缓存上（`abgap/perview_diag.py` 存的 76 个视角），不加阻尼时 8 遍内仍有 11 个站位-叶没有停下（r/R 0.35 到 0.85 里 7 个），最后一遍变化最大 0.43°。加阻尼、最多 12 遍后剩 3 个（范围内 1 个），最大 0.14°。
- 重雕：最早改完的正面结果里，r/R 0.55 和 0.85 的 A 叶分别是 6.5° 和 0°（B 叶 17.2°、10.2°）。原因是支撑物半径量对之后，面积和位置筛选留下的视角由 58 个增加到 100 个。其中方位 266° 到 343°、仰角 16° 到 43° 的 6 个以上视角把这两个站位的 A 叶判为物体以外，离群数 5 时外包区域只剩 2.5 到 12 mm。离群数放到 10 就正常。旧的两遍算法在同一批视角上结果更差：弦长对 UIUC 21.8%，两叶角差的标准差 6.1°。

验收：正面 21:01、反面 21:09 两份会话，命令同上一节，依次运行。“改前”是当前代码不指定桨高的输出：正面 front5，反面 back4。

| 项目 | 正面 改前 | 正面 改后 | 反面 改前 | 反面 改后 |
|---|---|---|---|---|
| 支撑物半径（量得） | 66.5 mm | 24.5 mm | 27.9 mm | 23.8 mm |
| 圆柱轴离两叶尖中点 | 3.8 mm | 0 | 4.8 mm | 0 |
| 最后一遍变化超过 0.1° 的站位-叶（r/R 0.35–0.85） | 14/14 | 1/22（0.40B，0.14°，未收敛） | 20/22 | 3/22（0.35A 0.19°、0.50B 0.12°、0.80A 0.10°） |
| 两叶角差一半的固定部分 | −0.18°（8 站） | +0.57° | +0.55° | +0.70° |
| 扣掉固定部分后的标准差 | 3.17°（8 站） | 0.18° | 0.94° | 0.58° |
| 弦长对 UIUC 中位相对误差 | 5.39%（8 站） | 2.65% | 2.89% | 3.02% |
| 桨叶角对 UIUC 中位差 | 0.61° | 0.45° | 0.94° | 0.69° |
| 可信站 | 6/11 | 9/11 | 7/11 | 6/11 |

- 正面扣掉固定部分后的标准差用报告第 2 节的算法：固定部分取 r/R 0.35 到 0.85 的 Huber 稳健均值。改前 front3 为 1.17°。
- “圆柱轴离两叶尖中点”改前一栏是找桨步骤给的轴到改后求得的两叶尖中点的距离；改前的运行没有记这个数。
- “最后一遍变化小于 0.1°”没有全部做到：正面 1 个、反面 3 个站位-叶在 0.10° 到 0.19° 之间，其中正面 0.40B、反面 0.35A 和 0.80A 到 12 遍仍在动，取了最后两遍的平均。
- 两叶在 r/R 0.35 到 0.60 用到的视角数相近：正面 56/61 到 70/69，反面 41/44 到 52/55（改前 32/44 到 47/50）。
- 反面改前 0.75 A 叶 8.78°（第 2 遍端点移动 3.66 mm，超出 3 mm 的搜索范围），改后 13.41°（B 叶 13.39°）。
- 两面的固定部分都在 +0.5° 到 +0.7°，所以正面 0.70、0.80 的两叶角差为 1.6°，仍按“超过 1.5° 不可信”判为不可信。反面 0.40 到 0.60 的一半角差为 +0.83° 到 +1.83°，比改前（+0.32° 到 +0.94°）大，这 5 站判为不可信，原因没有查。

ARKit 模式回归（2026-09-22 17:31 会话，`reconstruct.py <会话> --out <目录> --prop-model APC 11x5 Sport`）：改前的 `sections.csv` 与 09-23 那次回归逐字节相同。这份会话也垫着瓶子，所以支撑物的两项改动也起作用，差别不只来自前后缘点迭代。分开看：

- 只改前后缘点的算法（含重雕；用只换了 `silhouette.py`、`report.py` 和调用参数的代码副本运行）：r/R 0.35 到 0.85 各叶桨叶角变化中位 1.34°、最大 5.29°，最大的是 0.40 的 B 叶，由 28.15° 变为 22.87°；弦长相对变化中位 0.87%、最大 4.31%。对 UIUC 由 0.74%、1.23° 变为 0.22%、0.88°。叶尖和量得的半径不变。
- 再加支撑物的两项：半径由 21.8 mm 变为 21.7 mm，圆柱挪了 6.5 mm。半径差 0.1 mm 使位姿慢漂移修正的结果变了，叶尖定准的 R 由 135.28 mm 变为 132.55 mm。与只改前后缘点相比，各叶桨叶角变化中位 0.26°、最大 1.29°，弦长中位 0.36%、最大 1.68%。对 UIUC 为 0.43%、0.68°。
- 位姿慢漂移修正对支撑物半径这么敏感，是原有的问题，这次没有处理。

**叶尖定准选高度改为 0.5 mm 格找峰加抛物线顶点（2026-09-26，DESIGN.md §13.31）。** 两端共用的切片高度不再在 1 mm 格之间二选一，改为 0.5 mm 格找可用视角的峰再求连续顶点；9-23 反面直径不再在两个解之间跳，事后一次算可信站 10/11 → 11/11。`refine_tips(rule="grid1mm")` 保留原规则作对照。

**叶尖定准改线与两项保底检查（2026-09-24 晚，DESIGN.md §13.29）。** 上表反面直径量短 4.33%、r/R 0.40 到 0.60 两叶角差变大，原因查明是叶尖定准：原来沿“粗外形毂中心 ± R × 主方向”这条线找叶尖，这支桨两个叶尖的最外点在线两侧各偏约 5 mm，线在叶尖前 5 到 9 mm 从叶片侧边穿出，叶尖定在侧边上，A 叶尖只剩 8 个可用视角；A 叶尖比 B 叶尖短得多，桨系原点（两叶尖中点）偏向 B 叶 2.9 mm，内段两叶就在相差约 6 mm 的两个半径处取截面。改动（`propscan/tabletop.py`）：

- 搜索线改为过粗外形两端“叶尖最外点”的连线。叶尖最外点是每端沿展向离毂最远 2 mm 以内的粗外形点的 xy 平均，“最远”按这一端的 99.8% 分位算。高度从粗外形叶尖高度出发，在 ±2 mm 内按可用视角最多再选一次。日志有“粗外形两端的叶尖最外点”和“叶尖定准：高度 …”两行，`compare.json` 的 `meta.tips` 记最外点、各候选高度的两端视角数、最终高度。
- 每端至少 20 个可用视角、两端相差不超过一倍；不满足的一端退回粗外形最外点，日志一行 `!`，`meta.tips.fallback` 记原因。
- 桨轴核对（默认做，`--no-hub-axis-check` 关）：在仰角 60° 以上的选用帧里找桨毂中心孔、交会成桨轴，日志“桨轴核对”一行和 `meta.hub_axis_check` 写出两叶尖中点离桨轴的沿展向、横向距离和两叶尖各自离轴的距离，沿展向超过 1 mm 报警。只核对，不改原点；找不到孔写原因跳过。只对有通孔、从上面看得到孔的桨有效。`--debug` 时 `tabletop_debug/hub_hole.jpg` 是检出的孔。

反面 21:09 同一命令重跑（结果在会话 scratchpad `tipfix/back`）：直径 11.021 in（+0.20%）；两叶尖中点离桨轴 0.23 mm；叶尖可用视角 A/B 67/62；可信 10/11 站（只有 0.85 不可信）；对 UIUC 弦长 2.89%、桨叶角 0.57°，对 PE0 0.78%、1.26°；r/R 0.40 到 0.60 两叶角差 0.10° 到 1.50°（改前 1.65° 到 3.65°）。正面 21:01（`tipfix/front`）：直径 10.976 in（−0.22%）；离桨轴 0.60 mm；叶尖可用视角 86/80；可信 10/11 站（只有 0.75 不可信）；对 UIUC 2.44%、0.44°，对 PE0 1.19%、1.19°。两面量得直径由相差 3.5% 变为相差 0.4%。ARKit 模式 17:31 会话（同一支桨，叶尖同样偏离主方向线）：直径由 10.437 in（−5.12%）变为 10.691 in（−2.81%），对 UIUC 由 0.43%、0.68° 变为 0.28%、0.55°，各叶桨叶角变化中位 0.14°；这份数据每站两叶角差约 2°、内外段一样，原点离桨轴只有 0.93 mm，不是原点造成的，可信站仍为 0/11。支架模式的合成自检（`selftest.py`）`sections.csv` 与改前逐字节相同。细节见 DESIGN.md §13.29。

**更正**：上表“两叶角差一半的固定部分”两面都在 +0.5° 到 +0.7°，以及 `abgap_2026-09-23.md` 里“两面同号的固定偏移”，应改读为桨系原点沿展向的偏差（反面 1.7 到 2.9 mm、正面 1.9 mm）造成的，不是桨放歪、也不是两叶本身不同：原点移到中心孔后一半角差的均值反面由 +0.73° 变为 +0.14°、正面由 +0.55° 变为 +0.01°（诊断报告第五节），叶尖定准改线后反面这次重跑为 +0.05°。

**边拍边算的逐帧增量原型（2026-09-24 晚，`pipeline/tools/incremental_reconstruct.py`，报告 `notes/workflow_lab/2026-09-24_incremental_recon/REPORT.md`）。** 同一套函数按帧到达顺序调用：每帧检测标记、解板位姿；每 10 s 采集时间按 `reconstruct_tabletop.py` 的规则在已到帧上重选帧，只对新选中的帧做图像处理并缓存掩码（记着算它时的几何条件，超容差才重算），再重解步骤 5、6。正面会话最后输出一次时 `sections.csv` 与事后一次性算逐字节相同（2026-10-05 起批量运行默认加贴弦帧的两遍法，增量原型没有跟着改，要比较时批量运行加 `--chord-aligned-per-station 0`；默认 `--crop anchored`；`--crop tight` 省内存，但 `cv2.remap` 的取样坐标舍入不同，逐站 β 可差 0.2° 到 0.7°，汇总只差 0.03 个百分点和 0.05°）。用时与内存见报告 §5、§6（每帧约 75 ms，每个选中视角约 2.4 s，每次重解 65 到 75 s），移植清单见 §7。只供试验，不接进 Mac App。另：这台机的 OpenCV 用 GCD 并行，`cv2.setNumThreads` 只认 0（单线程），设 3 或 1 仍是 10 线程。

**板判据掩码的 GPU 版（2026-09-24 晚，`pipeline/tools/gpu/`，报告 `notes/workflow_lab/2026-09-24_gpu_boardmask/REPORT.md`）。** `occlusion_mask` 的逐像素部分放到 Metal（高斯模糊、两个倒角距离变换、膨胀腐蚀闭开、直方图、颜色差、图案判据的盒式滤波），渲染应有画面、标量逻辑和桌面颜色判据留在 Python；常驻小程序 `board_mask_server.swift` 由 `propscan/board_mask_gpu.py` 用 `swiftc` 编译到 `pipeline/.build/`，着色器 `kernels_boardmask.metal` 运行时编译（编译选项 safe、precise，关掉乘加合并，才与 numpy 逐位相同）。掩码与 CPU 版逐像素相同（正面会话 225 次调用，另核 5 帧）；每个选中视角 2.0 s → 38 ms，求桨高帧 3.0 s → 127 ms，找桨 171 ms → 18 ms。环境变量 `PROPSCAN_BOARD_MASK_GPU=1` 时 `BoardMasker` 走 GPU 版（GPU 不可用退回 CPU），不设时与原来完全相同。2026-11-20 起默认走 GPU 版，`PROPSCAN_BOARD_MASK_GPU=0` 才只用 CPU：9-23 21:01 会话按同样参数重建，`sections.csv`、`sections_contours.json`、`board_poses.json` 与 CPU 版逐字节相同，`compare.json` 只差用时一项，整次 1689 s → 812 s（`notes/workflow_lab/2026-11-19_bblade_offset/runs/g0_gpu`）。核对与计时：`pipeline/tools/gpu/check_board_mask_gpu.py <会话> --run <增量输出目录> --out <json> --n 10`。

**重解取样的 GPU 版（2026-09-25 凌晨，`pipeline/tools/gpu/`，报告 `notes/workflow_lab/2026-09-24_gpu_sampling/REPORT.md`）。** 重解步骤 5、6 的带符号距离图（复现 OpenCV 5×5 倒角距离）、粗外形与截面雕刻的"所有视角里第 k 小"、逐帧边界线的取样放到 Metal；常驻服务 `gpu_server.swift` 由 `propscan/gpu.py` 用 `swiftc` 编译到 `pipeline/.build/`，着色器 `kernels_sampling.metal` 运行时编译（safe、precise）。`silhouette.GPU` 为 `None`（缺省）时全部走 CPU，与原来完全相同；原型 `tools/incremental_reconstruct.py --gpu` 时改走 GPU，`--gpu-check-cpu` 在最后一次输出后用 CPU 对同一批视角再解一次并逐项比较。正面会话端到端与事后一次算逐字节相同；一次重解（120 个视角）72.8 s → 2.6 s。核对：`pipeline/tools/gpu/check_gpu_sampling.py <export 目录> --out <json>`（导出由 `tools/gpu/export_views.py` 生成）。

**求桨高的修正与增量原型的"稳定后保持"（2026-09-25 清晨，报告 `notes/workflow_lab/2026-09-25_height_freeze/REPORT.md`，DESIGN §13.30）。** `height_by_masks` 在板模式下只数投到 iPad 外形以内的展向线点（原来外形以外的点算作不在掩码里，使俯视帧把打分拉低，正面在 87.5 与 96.5 mm 两处之间换）；9-23 正面、反面事后一次算的桨高变为 98.5、101.5 mm，截面结果变化在噪声范围内。增量原型加 `--hold-outputs`、`--hold-inset-mm`、`--hold-height-mm`、`--hold-centre-mm`、`--hold-lateral-mm`、`--hold-dir-deg`（`--no-hold` 关掉）与 `--tol-probe-mm`；开两项 GPU（`--gpu` 加 `PROPSCAN_BOARD_MASK_GPU=1`）后正面 368 s 的采集整次 950 s，每 10 s 一次的输出中位 9.7 s，严格收尾与事后一次算逐字节相同。

##### 2026-09-23 14:05 会话的结果（`--prop-model APC 11x5 Sport --board-background-gray 128`）

- 位姿：见上，s = 0.216 mm，168/364 帧不超过 2 px，其余由 ARKit 相对运动补出。
- 找桨：板判据在 31 帧里找到桨。桨的高度按板判据的掩码为 99 mm；按各帧轮廓一致性 60 mm、LiDAR 量毂顶 88 mm，两者都偏低；由两帧人工点出毂顶中心再交会，约 105 mm（毂顶，比桨的中间高度高几毫米），与 99 mm 相符。所以瓶子比原先以为的 55 mm 高，按此推算约 90 mm，没有实测。支撑物半径由掩码量得 22.8 mm。
- 掩码：`--debug` 的叠加图（5 帧，含一张背景是键盘和杂物的低视角帧）里整支桨（瓶盖以上）都在掩码里，黑格没有被当成桨。
- 视角：这次只从 iPad 的一侧拍，全部 365 帧相机在板坐标里的方位只落在两个 30° 格里（约 −120° 到 −60°），仰角 44° 到 87°，距离 372 到 450 mm；以桨为中心算方位覆盖约 30°。按默认分格只选出 11 帧，流程在第 5 步前以“可用的视角不足 12 个”停下（返回码 3）；加 `--view-bin-deg 5 4` 选出 28 帧，能走到截面输出。
- 截面（`--view-bin-deg 5 4`，默认掩码 vision+board）：量得直径 10.431 in（短 5.2%）；r/R 0.35 到 0.85 对 UIUC 弦长中位相对误差 52.6%、桨叶角中位差 32.4°，对 PE0 45.8%、33.7°；两叶桨叶角差中位 7.7°、弦长相对差中位 36%；可信站 0/11。只用板判据（`--mask-source colour`）是 50.2%、33.7°、直径短 2.7%；加 `--board-undistort` 是 68.2%、34.4°、直径短 4.5%。
- 这些截面结果没有意义，原因是视角：轮廓法求前后缘点要有从截面两侧、沿弦线方向掠过前后缘的视线，只从一侧 30° 方位内拍，各站位定前后缘用到的帧只有 0 到 4 张，r/R 0.2 到 0.95 的桨叶角都落在约 42° 到 51° 之间（UIUC 在 0.75R 为 12.4°），与掩码好坏无关。要验收板模式的弦长和桨叶角，需要带板、绕桨一整圈（§3.3 的覆盖图各环都变绿）的会话。

### 4.8 附加工具（第二版）

| 工具 | 用途 | 验证情况 |
|---|---|---|
| `pipeline/tools/extract_raw.py <会话> <新会话> [--every N｜--fps F] [--start S] [--end S] [--scale 0.5]`；`extract_raw.py <会话> (<新会话>｜--in-place) --mac-rule [--colour auto｜709｜none]`（2026-10-03） | 把 raw/ 重新抽成 frames/ 格式的会话，再交给 `reconstruct.py`。`--mac-rule`：按 Mac 实时接收的规则挑帧（距上一张不少于 0.0999 秒、写进了视频、深度完整），帧号、文件名、`t_sec` 与 Mac 生成的相同；颜色默认按 `raw/events.jsonl` 的 `pixel_buffer_colour` 换算（标注为 ITU_R_709_2 时按 1.961 次幂解码再按 sRGB 编码，与 Core Image 相同；没有这条事件时按 ITU_R_709_2）。`--in-place` 直接写进原会话（已有 frames/ 时拒绝） | Mac 端读取经 `test_raw_roundtrip.py` 核对（7 项通过）。`--mac-rule` 在 9-23 16:45 会话（961 帧）上与 Mac 实时生成的 frames/ 比较：321 帧、1284 个文件名相同，`t_sec` 差 0，深度、置信度逐字节相同，位姿差在 float32 舍入以内；彩色平均差 0.9 级、中位差 0（不换算时中间亮度差约 10 级）。帧头多一个 `raw_video_i` |
| `pipeline/tools/export_colmap.py <会话> <流水线输出> <目标目录> [--masks]` | 导出 COLMAP 已知位姿模型（世界系 = 标记板坐标系，mm），可带轮廓法掩码；目标目录里的 `NEXT_STEPS.txt` 有后续命令 | 本机没有 COLMAP 与 OpenMVS，只核对了文件格式。COLMAP 的稠密重建要 CUDA，这台 Mac 上要用 OpenMVS |
| `tools/objcap/build.sh`，`tools/objcap/objcap <照片文件夹> <输出文件夹> [--detail medium] [--high-sensitivity]` | 用 Apple Object Capture 重建，输出 OBJ | 只确认能编译。Apple 说明含很薄结构的物体不适合，结果只作对照 |
| `pipeline/tools/dump_guide_testdata.py <会话> --out <目录> [--board-anchors [--anchors-only]]` | 导出实时角度提示的回放数据，给 `Core/Tests/run_guide_replay.sh` 用（§2.4）；`--board-anchors`（2026-10-04）另写 `board_anchors.json`：每帧在 1/4 灰度图上解的 ArUco 板位姿（世界系板原点、x 轴、法向、标记数、RMS），做法与手机端 `BoardAnchorSolver` 相同 | 2026-09-21 在第一次真机采集上运行过；`--board-anchors` 在 10-04 18:09、9-23 两次、10-03 13:08 会话上导出过，Swift 求解器与导出文件在 10-04 会话 178 帧上板原点差中位 0.00 mm、最大 0.35 mm |
| `pipeline/tools/sections_from_mesh.py <网格> --pipeline-out <目录> --frame board｜unknown --label <名字>` | 给外部网格取截面并与参照比较，写 `compare_<名字>.json`。`unknown` 时用带缩放的 ICP 配准到深度法网格，尺度因此不是独立量出的 | 没有外部网格可试，未运行 |
| `pipeline/tools/incremental_reconstruct.py <会话> --out <目录> --prop-model ... [--every-sec 10] [--crop anchored｜tight] [--gpu] [--no-hold]`；`incremental_analyse.py <增量输出> --batch <事后输出> --out <目录>`；`incremental_bench.py`；`incremental_vision_server.swift` | 边拍边算的逐帧增量原型、与事后一次性算的逐站对照和收敛曲线、机器空闲时逐项量用时、常驻 Vision 分割小程序（只用于测量） | 2026-09-24：正面会话最后输出一次与事后一次性算逐字节相同；每 10 s 输出的完整运行见 `notes/workflow_lab/2026-09-24_incremental_recon/REPORT.md` §4 |
| `pipeline/tools/gpu/check_board_mask_gpu.py <会话> --run <增量输出目录> --out <json> [--n 10] [--offset 0]` | 板判据掩码 GPU 版与 CPU 版的逐像素核对与计时（三种用法各 n 帧） | 2026-09-24：225 次加 15 次全部逐像素相同 |
| `pipeline/tools/torch_check.py <会话> --out <目录> [--scale S] [--max-pairs N] [--max-pair-gap 4] [--board-background-gray 0] [--plane-height-mm H] [--support-radius-mm 15] [--no-support-exclusion] [--ring-sectors 12,12,8]` | 2026-10-03 晚起相减时去掉支撑物区域（竖直圆柱，轴过桨心，从板面到桨心以下 6 mm，默认半径 15 mm）并把过曝像素向外放大 3 像素，镀铬笔帽的镜面高光不算进桨的差值；`--no-support-exclusion` 恢复原来的做法。2026-10-04 起：只要求各段拟合范围里的帧都算得出区域（整段采集里桨框常出画面，原来要求每一帧都有，真机会话直接退出）；读 `coverage.json` 的 `board.anchor.history` 逐帧平移桨框与支撑物圆柱；每个帧对另报高光（开灯帧新过曝或线性亮度差超过 0.3）落在支撑物圆柱以内的比例（`torch_check.json` 的 `highlights`）。闪光灯试验采集的离线检查，两种方式都能用（2026-10-03 改成不依赖固定周期）：按每条开灯命令与其后的关灯命令分段，逐段定延迟；按位姿触发时每段单独拟合只用关灯帧的基线、按 t 值最大选延迟、每段各自定开关阈值；固定周期沿用 9-28 的分类（两个周期的滑动平均）。找出上下不一致与亮度居中的帧；每段的开灯帧（去掉第一张）与前后最近的完整关灯帧按板位姿对齐相减，报桨上闪光灯差值的平均与标准差、与环境亮度之比、同状态同间隔帧对的噪声与信噪比、开关两类帧的标记板识别率与过曝比例；按明暗格统计段数与有效帧对数，按位姿触发时与手机端的估计逐段比较；写 `summary.txt`、`torch_check.json`、`frames.csv`、`segments.csv`、`brightness.png`、`pairs/` 叠图。判断标准见 DESIGN.md §13.33 | 合成数据（`torch_synth.py`，9-28 五组；10-03 按位姿触发两组、固定周期一组，见 DESIGN.md §13.33）；2026-10-04 第一次真机数据（18:09 会话，Mac 收到的视频加手机的 events.jsonl）：22 段延迟 1 帧 18 段、2 帧 4 段，21/24 格有帧对，桨上闪光灯/环境 0.60，逐像素信噪比 31，曝光与 ISO 全程不变，见 DESIGN.md §13.37 |
| `pipeline/tools/front_depth_check.py <会话> --out <目录> [--mode plane|prop]` | 前置路（TrueDepth）深度试验的离线检查（2026-10-08）：报位姿帧数、深度尺寸与帧率、有效比例、量程；平面会话拟合平面报残差 RMS、95 分位、碗形项、静止段逐像素随时间的标准差；桨会话出彩色帧、深度伪彩、中线剖线的拼图。步骤与判断线见 `notes/workflow_lab/2026-10-08_front_truedepth_test/步骤.md`。只在 10-04 后置路会话上试运行过，前置路真机数据还没有 | 2026-10-08 |
| `pipeline/tools/torch_normals.py extract/led/calib/solve/synth …` | 闪光灯光度立体第一版（2026-10-05）：开关帧对相减、iPad 玻璃反光定闪光灯位置、逐点解压力面法向、沿弦向积分成凹面轮廓、合成自测；2026-10-05 晚并入 `solve --chord-shift-mm ±2`（弦线沿弦面法向挪动后重解，看凹深变多少）、`--tag`、贴线帧覆盖统计（`coverage.csv`）；用法见文件头。真实数据只到定性结论（弦线挪 ±2 mm 时逐站凹深变化最大 0.39 mm，不过 0.1 mm 线，`notes/workflow_lab/2026-10-05_capture_v2/REPORT_E.md`），整体倾斜定不准，对比与采集改法见 `notes/workflow_lab/2026-10-05_photometric_concave/REPORT.md`。2026-10-08 并入不用参考卡定整体倾斜的两个选项（`REPORT_F.md`）：`--sym`（两叶对称约束，每次把叶面法向绕展向整体转到两叶倾斜之差中位为 0；要配 `--global-iters 40`，10 次不收敛）在 10-04 数据上把两叶去掉的倾斜中位从 +5.2° / −4.6° 变成 −0.5° / −0.3°，残差不变，但它定的是两叶之差、两叶之和不受约束，结果来自"两叶截面相同"的假设，不是测量值；`--hub-weight`（桨毂顶面外环当已知法向参照）收敛后两叶倾斜反过来变成 −5° / +6°，毂面各段残差 ±10% 到 45%，在这份数据上不能用；弦线挪 ±2 mm 的敏感性没有因此降低。默认输出不变，凹深仍按去掉线性项后的量报 | 2026-10-08 |
| `pipeline/tools/torch_synth.py make <源会话> <新会话> [--mode periodic｜pose] [--burst 4] [--bursts 12,47,...] [--amp-support A] [--support-radius-mm 6] [...]`；`torch_synth.py verify <新会话> <torch_check 输出>` | 从已有会话取一段，按闪光灯试验的记录格式造一份合成会话（固定周期或按给定触发时刻表的按位姿触发；已知延迟、半亮帧、随光源方向变化的亮度项；按位姿触发时每帧的格子按位姿算，与手机相同），再把 `torch_check.py` 的结果与真值逐项比较（按位姿触发时另比逐段延迟、每段的格子、手机端估计与工具逐段一致） | 2026-09-28 在 9-23 21:01 会话上造了五组；2026-10-03 造了按位姿触发两组、固定周期一组，全部通过，结果见 DESIGN.md §13.33 |
| `pipeline/tools/gpu/check_gpu_sampling.py <export 目录> --out <json>`（导出：`tools/gpu/export_views.py`） | 重解取样 GPU 版与 CPU 版逐项核对（距离图、取样、粗外形、圆柱挪位、截面雕刻、逐帧边界线、`extract_sections`）与计时 | 2026-09-25：正面会话 20 个视角全部逐位相同（核对两次） |

## 5. 合并记录（2026-09-13）

原来是两个工程 `app/PropScan`（iOS）与 `app/PropScanMac`（Mac），各自有一份帧格式、meta.json、深度伪彩的实现。合并成一个工程三个目标，共用代码只保留一份在 `PropScanCore`：

- 帧格式：原 iOS `StreamClient.packet` 与原 Mac `FrameStreamParser` 合成 `StreamEncoder` / `StreamParser`；header 由 `JSONEncoder` 直接生成，不再经 `JSONSerialization` 转手。
- meta.json：原 iOS 的必填字段版本与原 Mac 的全可选版本合成一个 `SessionMeta`（字段必填，解码宽松）。
- 会话文件夹：原 iOS `SessionRecorder` 的写文件部分与原 Mac `SessionWriter` 合成 `SessionFolderWriter`；原 iOS `SessionStore.list` 与原 Mac `scanSessions` 的目录扫描合成 `SessionFolder.scan`。
- 深度伪彩：原 iOS `DepthColorizer`（红近蓝远，HSV）与原 Mac `DepthImage`（蓝近红远，五段线性）统一为 Mac 的配色，输出 `CGImage`；iOS 前置路预览颜色因此改为蓝近红远。
- 只在一端用、没有抽出的代码：iOS 的 `PixelConversion`（CVPixelBuffer → 字节，依赖 CoreVideo/AVFoundation）与 `MatrixConversion`（simd）；Mac 的 `PipelineRunner`、`compare.json` 模型、`Fmt`。
- 旧目录 `app/PropScanMac/` 已删除；`pipeline/`、`fixture/` 原样搬入本目录，`.venv` 重建。
