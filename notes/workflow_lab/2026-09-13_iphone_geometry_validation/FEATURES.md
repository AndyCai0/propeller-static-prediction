# 功能清单 v1（2026-09-13，Andy 确认机型 iPhone 17 Pro Max 后定稿）

2026-09-13 晚 Andy 定：合并为一个工程 `app/PropScan/`，三个目标 PropScanCore（共用框架）、PropScan（iOS）、PropScanMac（macOS）。以下原文写的两个工程按此理解。

原两个工程：`app/PropScan`（iOS 采集端）与 `app/PropScan`（Mac 目标 PropScanMac）。数据格式见 §3，两边必须一致。

## 1. iOS 采集端 PropScan

| 编号 | 功能 | 说明 |
|---|---|---|
| I1 | 会话管理 | 新建会话：桨型号、路别（rear/front）、备注；自动记录机型、iOS 版本、时间 |
| I2 | 后置路采集 | ARKit 世界追踪，开启 sceneDepth 与置信度；每帧保存深度、置信度、彩色 JPEG、内参、ARKit 位姿 |
| I3 | 前置路采集 | 首选 ARFaceTrackingConfiguration 开 isWorldTrackingEnabled，取 capturedDepthData 与位姿；若深度必须有人脸才输出，退到 AVFoundation TrueDepth 深度输出加同步彩色帧，位姿留空由 Mac 端标记解算 |
| I4 | 实时粗预览 | 后置路用 ARKit 位姿把深度反投影成点，按 2 mm 体素累积显示，提示覆盖情况；前置路显示深度图与有效像素比例 |
| I5 | 实时流 | Bonjour 发现 Mac 端服务 `_propscan._tcp`，Network.framework TCP 连接，按 §3 帧格式逐帧发送；断线自动重连 |
| I6 | 本地录制 | 每帧同时写入会话文件夹，格式与 §3 相同；结束后可通过系统共享导出整包 |
| I7 | 采集提示 | 屏幕显示帧数、时长、距离提示（后置路按深度中位数）、建议路径（上圈、下圈） |
| I8 | 设置 | 目标帧率 10 或 15、JPEG 质量、是否保存置信度、Mac 端地址手动输入 |

不做：纯照片重建、手机端细重建、服务器。

## 2. Mac 端 PropScanMac

| 编号 | 功能 | 说明 |
|---|---|---|
| M1 | 服务与接收 | 发布 Bonjour 服务，接收 §3 帧流，写入会话文件夹；显示连接状态与帧率 |
| M2 | 实时画面 | 显示彩色帧、深度伪彩、当前帧有效深度比例；前置路操作者靠这个取景 |
| M3 | 会话列表 | 扫描导入文件夹（含 AirDrop 传来的整包），列出会话与元数据 |
| M4 | 重建 | 调用 Python 流水线（§4），进度与日志显示 |
| M5 | 结果页 | 弦长比与桨叶角随 r/R 的曲线，与 PE0 和 UIUC 参照并列；误差表；两路会话可并排比较 |
| M6 | 导出 | 点云 PLY、截面 CSV、对比 JSON、图 PNG |

## 3. 数据格式（两端共同遵守）

会话文件夹：
```
<session_id>/
  meta.json      {"session_id","prop_model","route":"rear"|"front","device","os_version","created_utc",
                  "depth_format":"float32_le_meters","board":{"type":"aruco_grid","dict":"DICT_4X4_50",
                  "marker_mm":20,"gap_mm":5,"cols":6,"rows":4},"notes"}
  frames/NNNNNN.json  {"index","t_sec","intrinsics":[fx,fy,cx,cy],"rgb_size":[w,h],"depth_size":[w,h],
                       "pose_arkit":[16 个数，列主序 4x4，可为 null],"has_conf":bool}
  frames/NNNNNN.jpg   彩色帧
  frames/NNNNNN.depth float32 小端，depth_w*depth_h，单位米，0 表示无效
  frames/NNNNNN.conf  uint8，仅后置路，ARKit 置信度 0/1/2
```
实时流帧格式：`magic "PSCN"(4B) | header_len uint32 LE | header JSON(与 frames/NNNNNN.json 相同，另加 "jpg_len","depth_len","conf_len") | jpg | depth | conf`。会话开始先发一帧 header 含 `"type":"session_start"` 与 meta.json 内容；结束发 `"type":"session_end"`。

深度图与彩色帧尺寸可以不同，内参按彩色帧给出，深度图按同一视场缩放对齐（ARKit 与 AVFoundation 都保证深度与彩色同视场）。

## 4. Python 重建流水线（Mac 端调用，`app/PropScan/pipeline/`）

1. 读会话；2. 每帧在彩色图检测 ArUco 网格板，solvePnP 得相机位姿，无标记的帧用 ARKit 位姿经相邻帧配准补入或丢弃；3. Open3D TSDF 融合，体素 0.3 mm，截断 1.5 mm，只用置信度 2 的像素（后置路）；4. 用板坐标系裁掉板与支架，保留桨；5. 对齐：毂中心为原点，展向为 Z，推力轴为 X，与 W037 一致；6. 截面：r/R 0.15 到 1.00 每 0.05，切片 ±0.25 mm，投影后取弦线，输出 c/R 与 β；7. 参照：解析 PE0（复用 `notes/workflow_lab/2026-08-23_G18_apc_geometry_solidity/g18lib.py` 的读法）与 UIUC geom 文件；8. 输出 JSON、CSV、PNG。

环境：`python3 -m venv app/PropScan/pipeline/.venv`，装 numpy、opencv-contrib-python、open3d、matplotlib。

## 5. 支架与标记（`app/PropScan/fixture/`）

- `make_board.py`：生成 ArUco 网格板 PDF，A4，标记 20 mm、间距 5 mm，6×4，打印后贴底板；同时输出板的几何 JSON 供流水线读。
- `stand.scad`：参数化 OpenSCAD 支架，底板 200×150 mm，立柱高 120 mm，顶端销径参数默认 6.35 mm（1/4 英寸，等桨到手量毂孔后改）。

## 6. 构建与验证

- iOS：`xcodebuild-local generic -project app/PropScan/PropScan.xcodeproj -scheme PropScan build`；工程用 xcodegen 从 project.yml 生成，与 PropellerWorkbench 一致。真机安装由 Andy 在 Xcode 签名完成。
- Mac：`xcodebuild-local mac -project app/PropScan/PropScan.xcodeproj -scheme PropScanMac build`，先确认 scheme 支持该目标。
- Python 流水线：附合成数据自测，用一个已知形状（圆柱加平板）生成假深度帧验证融合与截面提取。

## 7. 第二版增补（2026-09-21）

Andy 9-21 说明重建要把图片结合进来、不只依靠 LiDAR，并要求能记录 4K 高帧率视频与全部信息。增补如下，详见 `notes/workflow_lab/2026-09-21_propscan_image_depth/DESIGN.md` 与 `app/PropScan/README.md`。以上各节的原文不改。

| 编号 | 功能 | 说明 |
|---|---|---|
| I9 | 原始记录 | 会话文件夹里多一个 `raw/`：不抽稀的 HEVC 视频、每份深度、IMU、每帧相机信息、操作事件；帧率取所选格式的最高值 |
| I10 | 后置路 4K 与锁定对焦曝光 | 设置里可选 4K 视频格式；采集画面有锁定按钮 |
| I11 | 桨面处理 | `meta.json` 增加 `surface_prep`：`none`、`marker_grid`、`spray`、`other`；旧会话没有这个键，读作未记录 |
| M7 | 两种方法对照 | 结果页并排显示深度融合与轮廓法各自对 UIUC 的误差，逐站位表写明主结果取自哪种方法 |
| P1 | 轮廓法 | 流水线第 6b 步，彩色帧外形加位姿求前后缘点 |
| P2 | 深度跟踪补位姿 | 流水线第 2b 步 |
| P3 | 附加工具 | `extract_raw.py`、`export_colmap.py`、`sections_from_mesh.py`、`tools/objcap` |

§3 数据格式的变化只有两处，都向后兼容：`meta.json` 多一个可选键 `surface_prep`；会话文件夹可以多一个 `raw/` 子文件夹，流水线不读它。§1 里"不做：纯照片重建"仍然成立：轮廓法用的是外形边缘加已知位姿，不是靠特征点匹配的照片重建。

2026-09-21 下午再增补（桌面模式）：`meta.json` 多一个可选键 `setup`，取 `tabletop` 或 `stand`；旧会话没有这个键时，流水线按画面里有没有标记板判断。I12 后置路限制最长曝光时间为 1/500 秒；I13 采集画面的移动过快提示；P4 桌面模式流水线 `reconstruct_tabletop.py` 与合并工具 `tools/merge_tabletop.py`。

2026-09-21 晚再增补（实时角度提示，Andy 提出）：I14 后置路桌面模式下，采集时在画面里找到桨并画出框线，按方位与仰角分格统计已有可用画面的视角，用覆盖图和一句提示说明还缺哪些角度；算法在 Core 的 `CaptureGuide.swift`，可用录好的帧在 Mac 上回放检验。会话文件夹可以多一个 `coverage.json`（桨的位置、各格帧数），流水线只用它核对自己的定位，没有它不影响处理。P5 桌面模式流水线用同一套分格输出视角覆盖与还缺的方位范围。

2026-09-21 晚再增补（Andy 定正常采集不处理桨面）：I11 从新建会话页去掉。`meta.json` 的 `surface_prep` 键保留，格式不变，新会话一律写 `none`；Mac 端只在旧会话记了别的处理方式时才显示这一行。
