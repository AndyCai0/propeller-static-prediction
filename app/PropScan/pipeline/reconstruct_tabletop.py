#!/usr/bin/env python3
"""桌面模式重建：桨平放在桌面上手持绕拍，可选 ARKit 或标记板位姿。做法与适用条件见 propscan/tabletop.py。

用法：
  reconstruct_tabletop.py <session_dir> --out <dir> [--prop-model "APC 11x5 Sport"] [--diameter-in 11]
                          [--ref-pe0 <file>] [--ref-uiuc <file>] [--no-grabcut] [--debug]
--prop-model 用来找参照文件（meta.json 里没填型号时用）；--diameter-in 是标称直径，用来定搜索范围并与量得的直径核对。

进度行格式与 reconstruct.py 相同：PROGRESS <step>/<total> <文字>
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from propscan import __version__  # noqa: E402
from propscan.session import Session  # noqa: E402
from propscan import tabletop as TT  # noqa: E402
from propscan import posefix as PF  # noqa: E402
from propscan import silhouette as SIL  # noqa: E402
from propscan import visionmask as VM  # noqa: E402
from propscan import geometry as G  # noqa: E402
from propscan import refs as RF  # noqa: E402
from propscan import report as RP  # noqa: E402
from propscan.phone_coverage import load_phone_coverage  # noqa: E402
from propscan import tilt as TL  # noqa: E402
from propscan import seg_constraints as SC  # noqa: E402

TOTAL = 8


def guess_diameter_in(model: str):
    m = re.search(r"(\d+(?:\.\d+)?)\s*[xX×]", model or "")
    return float(m.group(1)) if m else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pose-source", choices=["arkit", "board"], default="arkit",
                    help="默认使用 ARKit；board 使用标记板坐标系与 z=0 板平面")
    ap.add_argument("--board", help="board 模式必填：显示页对应的 board_ipad.json 或打印板 board.json")
    ap.add_argument("--board-max-rms-px", type=float, default=None,
                    help="板位姿重投影 RMS 上限，原图像素。不写时按本会话的残差分布定：中位数加 3 倍稳健标准差，限制在 2 到 4 px（见 README §4.7b）")
    ap.add_argument("--board-min-markers", type=int, default=4, help="板位姿至少需要的标记数，默认 4")
    ap.add_argument("--board-bridge", choices=["none", "arkit"], default="none",
                    help="没有通过板位姿门槛（标记不足 --board-min-markers 或重投影 RMS 超门槛）的帧怎么办。none（默认，2026-10-25 Andy 定）：不补，"
                         "这些帧不进入选帧与重建，board_poses.json 里仍逐帧记拒绝原因；arkit（对照，之前的做法）：按时间上最近的合格板帧加 ARKit 相对运动补出")
    ap.add_argument("--board-gate", choices=["auto", "legacy", "v1"], default="auto",
                    help="板位姿判定。auto（默认）：会话 meta.json 的 board_gate.name 为 board_gate_v1 时按 v1（与手机采集时同一套规则，"
                         "固定门槛 4.0 px、向内偏差 0.22 mm，见 propscan/board_gate.py），否则按原来的做法（本会话估计向内偏差、自适应门槛）；"
                         "legacy、v1 强制其一，供对照（2026-11-20）")
    ap.add_argument("--board-background-gray", type=float, default=None,
                    help="板模式找遮挡物时，板外屏幕区域显示的灰度（0 到 255）。不写时取 --board 文件 display.background_rgb 的平均，没有这一项取 128。"
                         "只在这一区域在画面里量不出来时用；2026-09-23 14:05 那份数据采集时 App 显示的是 128，之后改为黑 0")
    ap.add_argument("--no-board-occlusion", action="store_true",
                    help="板模式不用'与应有的屏幕画面不同'的判据找桨和分割，只用原来的颜色判据（供对照）")
    ap.add_argument("--board-undistort", action="store_true",
                    help="板模式：由本会话的板帧估计镜头径向畸变 k1，位姿按带畸变的模型解，读图时先去畸变（默认不做，尚未用绕满一圈的数据验收，见 README §4.7b）")
    ap.add_argument("--no-board-inset", action="store_true",
                    help="不补偿标记黑框的向内偏差（默认补偿：先由本会话的板帧估计每条边向内缩多少毫米，见 README §4.7b）")
    ap.add_argument("--prop-model", nargs="+", default=None,
                    help="型号，可以带空格，例如 --prop-model APC 11x5 Sport；meta.json 里没填型号时用它找参照文件和标称直径")
    ap.add_argument("--diameter-in", type=float, default=None)
    ap.add_argument("--ref-pe0", default=None)
    ap.add_argument("--ref-uiuc", default=None)
    ap.add_argument("--pe0-root", default=str(RF.PE0_ROOT))
    ap.add_argument("--uiuc-root", default=str(RF.UIUC_ROOT))
    ap.add_argument("--max-frames", type=int, default=120)
    ap.add_argument("--max-blur-px", type=float, default=8.0, help="按 ARKit 位姿估计的运动模糊超过这个值的帧不用；视角不够时自动放宽一倍")
    ap.add_argument("--mask-source", choices=["auto", "vision", "colour"], default="auto",
                    help="怎么分出桨：vision 用 macOS 自带的前景物体分割，colour 按颜色；auto 在 macOS 上用 vision，别处用 colour")
    ap.add_argument("--no-grabcut", action="store_true", help="只按饱和度阈值分割，不做 GrabCut 精修（快很多）")
    ap.add_argument("--sil-step-mm", type=float, default=0.1)
    ap.add_argument("--contours-out", action="store_true",
                    help="另按 r/R 0.18 到 0.98 每 0.02 一站重取一遍截面并保存外包轮廓到 sections_contours.json（3D 对比页用，2026-10-11）；默认不做，正式结果不变")
    ap.add_argument("--sil-outlier-frac", type=float, default=0.05, help="外包区域允许多大比例的帧判错（可信帧不占这个名额）")
    ap.add_argument("--sil-trust-deg", type=float, default=SIL.TRUST_DEG_DEFAULT,
                    help="可信帧（2026-10-11 Andy 定）：视线与该站弦平面夹角不超过这个角度的帧在外包区域里直接算数、不占判错名额，"
                         "每 4 张允许 1 张判错；ARKit 桥接位姿的帧不算可信；按上一遍截面的弦线定，所以第一遍之后总会再取一遍。"
                         "0 = 关掉，回到只按数目丢离群")
    ap.add_argument("--sil-tol-px", type=float, default=1.0)
    ap.add_argument("--measured-radius", action="store_true",
                    help="站位与 c/R 用量得的半径；默认在知道标称直径时用标称半径（直径是目录里已有的参数），量得的半径只作核对")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--posefix", dest="posefix", action="store_true", default=None,
                    help="用桨自己的外形修正位姿慢漂移（propscan/posefix.py）。不写时自动决定：用 Vision 分割、方位覆盖不少于 270° 时做")
    ap.add_argument("--no-posefix", dest="posefix", action="store_false", help="不做位姿慢漂移修正")
    ap.add_argument("--on-table", action="store_true", help="桨一定贴着桌面：不去求桨离桌面的高度")
    ap.add_argument("--locate-height", choices=["auto", "search", "phone"], default="auto",
                    help="找桨位置那一步桨的高度：auto（默认）手机端在板模式下低角度量上下沿定下了桨高（非暂定）就按它、不再搜，没有时按各帧搜；"
                         "search 一律先按各帧搜（2026-10-10 任务 K 之前的默认：搜得的偏低，与手机相差 25 mm 以上或掩码没定出时再按手机重找）；"
                         "phone 手机端有值（暂定的也算）就按它")
    ap.add_argument("--test-roi-half-len-mm", type=float, default=None,
                    help="检验用：分割范围与粗外形范围的半长不按规则算，按这个值（用来触发“粗外形贴着范围边就加长范围”的退路）")
    ap.add_argument("--no-phone-height", action="store_true",
                    help="检验用：不读手机端定位的桨高，当作没有（看旧会话或手机没定下桨高时的路径）")
    ap.add_argument("--prop-height-mm", type=float, default=None,
                    help="检验用：桨的中间高度（桌面以上 mm）不求，按这个值；用来看高度对截面结果的影响")
    ap.add_argument("--view-bin-deg", type=float, nargs=2, default=[10.0, 8.0], metavar=("AZ", "EL"),
                    help="按视角挑帧时方位、仰角分格的大小（度），默认 10 8，每格取最清楚的一帧。只扫了一小段方位的会话分格太粗时选出的帧不足 12 张，可以改小")
    ap.add_argument("--min-elevation", type=float, default=15.0,
                    help="只用仰角不低于这个值（度）的帧。2026-09-22 架桨的数据里，平视（15° 以下）的帧现在会把结果变差：桨叶角中位差由 1.65° 变成 3.07°，"
                         "量得直径由短 6.8%% 变成短 10.9%%，原因还没有查清；先不用它们，写 0 可以全部用上")
    ap.add_argument("--support-radius-mm", type=float, default=None,
                    help="桨下面垫着的支撑物（罐子）的半径；不写时由掩码量，量不出来取 35 mm")
    ap.add_argument("--no-hub-axis-check", action="store_true",
                    help="不做桨轴核对。默认做：在俯视帧里找桨毂中心孔、交会成桨轴，日志和 compare.json 的 meta.hub_axis_check 写出两叶尖中点离它多远，"
                         "沿展向超过 1 mm 报警；只核对，不改原点；找不到孔就跳过")
    ap.add_argument("--test-lower-table-mm", type=float, default=0.0,
                    help="只供检验用：把拟合出的桌面往下挪这么多毫米，用贴着桌面采的数据模拟垫高的情形")
    ap.add_argument("--tilt-correct", choices=["none", "chord", "both"], default="none",
                    help="整桨倾斜（2026-10-03 加）：默认 none 只估计、写进 compare.json 的 meta.prop_tilt 与日志，不改截面。"
                         "chord 按估计的绕弦向倾斜把桨系转正后重取截面；both 另把绕展向的倾斜（两叶角差之半，含原点偏差与两叶本身的差别）也转掉")
    ap.add_argument("--chord-aligned-per-station", type=int, default=TT.CHORD_ALIGNED_PER_STATION,
                    help="贴着弦线看的帧（2026-10-05 加）：第一遍截面求出弦线后，r/R 0.30 到 0.90 每 0.10 一站、每叶在已选帧之外"
                         "另加最多这么多张视线离该站弦平面 3° 以内的帧，再求一遍截面（见 propscan/tabletop.py 的 select_chord_aligned）。"
                         "写 0 不加，结果与以前相同")
    ap.add_argument("--chord-aligned-rounds", type=int, default=3,
                    help="贴弦帧分割后没通过面积、展向线检查的，按排名往后补，最多补到第几轮（默认 3）")
    ap.add_argument("--chord-aligned-mode", choices=["aligned", "random"], default="aligned",
                    help="只供对照（2026-10-08 任务 G 加）：默认 aligned 补贴弦帧；random 在同样的两遍流程里改补不贴弦的随机帧"
                         "（对任何一站任何一叶都不满足贴弦条件，按 --chord-aligned-seed 抽），用来分开贴弦与视角数增加各自的作用")
    ap.add_argument("--chord-aligned-seed", type=int, default=0, help="--chord-aligned-mode random 的随机种子")
    ap.add_argument("--chord-aligned-targets", default=None, metavar="COMPARE_JSON",
                    help="只供对照：每站每叶补到的张数取这次运行 compare.json 的 meta.chord_aligned.per_station_blade（代替 --chord-aligned-per-station）")
    ap.add_argument("--chord-aligned-balance", action="store_true",
                    help="只供检验（2026-10-08 任务 G 加）：补帧各轮结束后，每站两叶都只留两叶之中较少的张数（按选帧排名留前面的），再求截面")
    ap.add_argument("--span-band", dest="span_band", action="store_true", default=False,
                    help="板模式分割约束第 1 层（2026-10-10 任务 I 加，默认不做）：iPad 屏幕范围以外只在展向线两端一条窄带里认桨，"
                         "带外的前景去掉；叶尖定准不用叶尖处掩码被约束截过的视角（见 propscan/seg_constraints.py）。"
                         "三个会话上与只改范围长度相比没有变好（00:22 可信 8/11 变 6/11，两站在 1.5° 线附近翻转），所以默认不做")
    ap.add_argument("--no-span-band", dest="span_band", action="store_false", help="不做第 1 层（默认）")
    ap.add_argument("--depth-gate", dest="depth_gate", action="store_true", default=False,
                    help="板模式分割约束第 2 层（2026-10-10 任务 I 加，默认不做）：屏幕范围以外 LiDAR 点离桨所在的带子超过 --depth-far-mm 的前景"
                         "记为不知道。10-10 00:34 侧面低角度的帧里 LiDAR 量不到桨叶（桨叶处是背后衣服、桌面的深度），会把真的桨叶记为不知道；"
                         "10-04 会话叶尖可用视角由 52/53 降到 27/29、直径差 -0.61%% 变 -0.98%%，所以默认不做")
    ap.add_argument("--no-depth-gate", dest="depth_gate", action="store_false", help="不做第 2 层（默认）")
    ap.add_argument("--depth-far-mm", type=float, default=SC.DEPTH_FAR_MM,
                    help="第 2 层：LiDAR 点离带子多远算远，默认 40 mm")
    ap.add_argument("--roi-radius", choices=["max", "located"], default="max",
                    help="分割范围与粗外形范围的长度（2026-10-10 任务 I 加）：max（默认）按找位置得的半径与标称半径中较大的加 45 mm；"
                         "located 按找位置得的半径（原来的做法）。10-10 00:34 的会话找位置得 90 到 100 mm，范围只到 135 到 145 mm，"
                         "粗外形 B 端停在范围边上（-133.75、-144.32 mm），B 叶尖实际约在 -150 mm")
    ap.add_argument("--test-tilt-deg", type=float, nargs=2, default=None, metavar=("CHORD", "SPAN"),
                    help="只供检验用：取截面前把桨系绕桨心转这么多度（绕弦向、绕展向），模拟桨歪了这么多")
    args = ap.parse_args(argv)
    if args.pose_source == "board":
        if not args.board:
            ap.error("--pose-source board 需要 --board <board.json>")
        if (args.board_max_rms_px is not None and (not np.isfinite(args.board_max_rms_px) or args.board_max_rms_px <= 0)) or args.board_min_markers < 2:
            ap.error("板 RMS 门槛必须为正数，至少需要 2 个标记（默认 4）")
        if args.test_lower_table_mm:
            ap.error("board 模式的桌面固定为 z=0，不能同时使用 --test-lower-table-mm")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log_f = open(out / "log.txt", "w")
    t0 = time.time()

    def log(msg):
        line = f"[{time.time() - t0:7.1f}s] {msg}"
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    def progress(step, msg):
        print(f"PROGRESS {step}/{TOTAL} {msg}", flush=True)
        log(f"步骤 {step}/{TOTAL}: {msg}")

    progress(1, "读会话")
    TT.BOARD_MASKER = None          # 模块级设置：同一进程里多次调用时不能沿用上一次板模式的判据
    sess = Session(args.session_dir)
    model = " ".join(args.prop_model).strip("\"' ") if args.prop_model else str(sess.meta.get("prop_model", ""))
    dia_in = args.diameter_in or guess_diameter_in(model)
    R_nom = dia_in * 25.4 / 2 if dia_in else None
    log(f"  会话 {sess.meta.get('session_id')}，型号 {model or '未填'}，标称直径 {dia_in or '未知'} in，帧数 {len(sess.frames)}")
    if not any(fr.pose_arkit is not None for fr in sess.frames):
        log("没有 ARKit 位姿，桌面模式无法运行（前置路 AVFoundation 方式不带位姿）")
        return 2

    progress(2, "挑选帧、拟合桌面")
    raw_info = TT.load_raw_info(sess)
    depth_med = []
    for fr in sess.frames[::max(1, len(sess.frames) // 20)]:
        d = fr.read_depth()
        if (d > 0).any():
            depth_med.append(float(np.median(d[d > 0])) * 1000.0)
    dist = float(np.median(depth_med)) if depth_med else 250.0
    blur = TT.estimate_blur_px(sess, raw_info, dist)
    ok = TT.tracked_frames(sess, raw_info)
    if len(ok) < 12:
        log("追踪正常的帧不足 12 张，结束")
        return 3
    board_report = None
    if args.pose_source == "board":
        from propscan import tabletop_board as TB
        board = json.loads(Path(args.board).read_text())
        # 板位姿判定（2026-11-20）：meta.json 标了 board_gate_v1 的会话按与手机相同的规则；旧会话照原来的做法，结果不变
        from propscan import board_gate as BG
        gate = {"auto": BG.session_gate(sess.meta), "legacy": None, "v1": "v1"}[args.board_gate]
        if gate == "v1":
            diff = BG.constants_mismatch(sess.meta)
            if diff:
                log(f"  注意：meta.json 记的 board_gate 常数与流水线不同（{diff}），按流水线的 {BG.NAME} 常数判定；手机端与流水线版本可能不一致")
        try:
            board_report = TB.solve_board_poses(sess, ok, board, out, max_rms_px=args.board_max_rms_px,
                                                min_markers=args.board_min_markers,
                                                compensate_inset=not args.no_board_inset,
                                                undistort=args.board_undistort, bridge=args.board_bridge,
                                                **({"gate": gate} if gate else {}), log=log)
        except ValueError as e:
            log(str(e))
            return 3
        if args.board_bridge == "none":
            # 不合格的板帧不补（2026-10-25，Andy 定）：从候选帧里去掉，后面的桌面核对、找位置、选帧、贴弦补帧、覆盖统计都不再见到它们
            accepted = set(board_report["accepted_session_offsets"])
            n_before = len(ok)
            ok = [k for k in ok if k in accepted]
            log(f"  不合格的板帧不补（--board-bridge none）：追踪正常的 {n_before} 帧里 {n_before - len(ok)} 帧"
                f"（{100.0 * (n_before - len(ok)) / max(n_before, 1):.1f}%）没有合格板位姿，不进入选帧与重建，剩 {len(ok)} 帧")
            if len(ok) < 12:
                log("有合格板位姿的帧不足 12 张，结束")
                return 3
        n, p0 = np.array([0.0, 0.0, 1.0]), np.zeros(3)
        plane_info = {"source": "board", "normal_world": n.tolist(), "point_world_mm": p0.tolist()}
        # LiDAR 只核对，不让它改变板平面。此时相机已经在板世界系里。
        try:
            nl, pl, li = TT.fit_table_plane(sess, ok, log=lambda *a, **kw: None)
            li.pop("angle_to_gravity_deg", None)  # 板坐标系的 y 不是 ARKit 重力轴
            angle = float(np.degrees(np.arccos(np.clip(nl @ n, -1, 1))))
            height = float(nl @ pl / nl[2]) if abs(nl[2]) > 1e-6 else None
            plane_info["lidar_check"] = {"normal_angle_deg": angle, "height_at_board_origin_mm": height, "fit": li}
            log(f"  板平面 z=0；LiDAR 法向夹角 {angle:.3f}°，板中心处高度差 "
                + (f"{height:.3f} mm" if height is not None else "无法定义（平面接近竖直）"))
        except (RuntimeError, ValueError, OSError, np.linalg.LinAlgError) as e:
            plane_info["lidar_check"] = {"unavailable": str(e)}
            log(f"  板平面 z=0；LiDAR 核对不可用：{e}")
        RP.write_json(out / "board_plane_check.json", plane_info)
        if not args.no_board_occlusion:
            from propscan import board_mask as BM
            scene = BM.BoardScene(board, background_gray=args.board_background_gray)
            TT.BOARD_MASKER = BM.BoardMasker(scene, inset_mm=board_report.get("marker_edge_inset_mm", 0.0))
            log(f"  找桨与分割先用板判据（与应有的屏幕画面不同，见 propscan/board_mask.py）；板外屏幕区域设定灰度 {scene.background_gray:.0f}"
                "（只在画面里量不出来时用）")
    else:
        n, p0, plane_info = TT.fit_table_plane(sess, ok, log=log)
    if args.test_lower_table_mm:
        p0 = p0 - args.test_lower_table_mm * n
        log(f"  检验用：桌面往下挪了 {args.test_lower_table_mm:.0f} mm")
    centre = TT.attention_point(sess, ok, n, p0)

    progress(3, "在桌面上找到桨")
    dbg = None
    if args.debug:
        dbg = out / "tabletop_debug"
        dbg.mkdir(exist_ok=True)
    sharp_all = sorted(ok, key=lambda k: blur[k])[:max(60, len(ok) // 3)]
    sharp_first = sharp_all
    if TT.BOARD_MASKER is not None:
        # 板模式：找位置只用从上往下看（仰角不低于 30°）的帧。平视和低圈的帧里桨不在屏幕范围里，板判据看不到它；
        # 整圈采集时慢慢移动的低圈帧最清楚，按清楚程度挑会把这些帧都挑进来（2026-09-23 晚：41 帧里约一半是这种帧）。
        # 这里的仰角按板面上的点算；手机端定下的桨高读到之后（下面）再按桨的高度算一次（2026-10-10 任务 J 之后，Andy 定）。
        ang0 = TT.view_angles(sess, sharp_first, TT.table_frame(n, centre))
        high = [k for k, a in zip(sharp_first, ang0) if a[1] >= 30.0]
        if len(high) >= 20:
            log(f"  找位置用仰角不低于 30° 的清楚帧：{len(sharp_first)} 帧里有 {len(high)} 帧")
            sharp_first = high
    h_phone, hp, hp_settled = None, None, False
    phone_cov_data = load_phone_coverage(sess.dir, log=log) if TT.BOARD_MASKER is not None else {}
    if args.no_phone_height:
        log("  检验用：不读手机端定位的桨高")
        phone_cov_data = {}
    if phone_cov_data:
        # 手机端在板模式下定过桨比板面高多少（coverage.json 的 board.prop_above_board_used_m）。找位置时按两端一致性搜高度系统偏低
        # （找位置只看 iPad 图案区和外形以内，桨垫高时各帧选中的块在这些边上断开，断开的一端在板面上；2026-10-10 三个会话搜得
        # 71 / 24 / 0 mm，按掩码定高 110 / 105 / 72 mm，任务 K）。所以手机端定下的值（非暂定、低角度量上下沿）可用时直接按它找位置
        # （--locate-height auto，默认）。2026-10-10 早些时候在 10-04 上按手机反而变差（可信 8/11 变 2/11），原因是当时找位置的半径
        # 126 变 114 mm、分割范围跟着变；任务 J 之后半径由 extent_from_picks 在定高之后重求，任务 K 重做这项检验：见 REPORT_K。
        try:
            pb = phone_cov_data.get("board") or {}
            if pb.get("prop_above_board_used_m") is not None:
                hp = 1000.0 * float(pb["prop_above_board_used_m"])
                hp_settled = (not pb.get("provisional", True)) and pb.get("height_method") == "front_profile_mid"
                use_hp = args.locate_height == "phone" or (args.locate_height == "auto" and hp_settled and hp >= 20.0 and not args.on_table)
                log(f"  手机端定位的桨高 {hp:.1f} mm（{'低角度量上下沿定下的' if hp_settled else '暂定的'}）：找位置时"
                    + ("按它，不再按各帧搜" if use_hp else
                       "按各帧搜" + ("；搜得的高度与它相差 25 mm 以上或掩码没定出时再按它重找" if hp_settled and not args.on_table else ""))
                    + "，之后按掩码求高度")
        except Exception as e:                       # 读不了就照常搜
            log(f"  手机端覆盖统计里的板模式高度读不了：{e}")
    if TT.BOARD_MASKER is not None and hp is not None and hp_settled and not args.on_table and hp >= 20.0:
        # 仰角按桨的高度算（2026-10-10，Andy 定）：桨垫高 107 mm 时，对板面上的点 37° 的帧对桨只有 26°，这种帧里桨叶整个高出 iPad、
        # 衬着房间，找位置只认 iPad 外形以内，掩码里只剩瓶子，被长短比筛掉（00:34 的 41 帧里 19 帧，REPORT_J）。
        ang_h = TT.view_angles(sess, sharp_all, TT.table_frame(n, centre + hp * n))
        high_h = [k for k, a in zip(sharp_all, ang_h) if a[1] >= 30.0]
        if len(high_h) >= 20:
            log(f"  找位置的帧改按桨的高度 {hp:.0f} mm 算仰角：{len(sharp_all)} 帧里仰角不低于 30° 的有 {len(high_h)} 帧（按板面算是 {len(sharp_first)} 帧）")
            sharp_first = high_h
    # 找位置与定高：手机端定下了桨高（auto 且非暂定，或 --locate-height phone）时只按它找一次（2026-10-10 任务 K）。
    # 否则按各帧搜；--locate-height search 且手机端有定下的高度时，搜得的结果与它相差 25 mm 以上或掩码没定出，再按手机端的高度重找
    # （任务 K 之前的默认做法：00:22 那次按搜得 0 mm、全部站位不可信，按手机 98 mm 重找得掩码 102 mm）。
    use_phone = hp is not None and (args.locate_height == "phone" or
                                    (args.locate_height == "auto" and hp_settled and hp >= 20.0 and not args.on_table))
    attempts = ["phone"] if use_phone else ["search"]
    if attempts == ["search"] and hp is not None and hp_settled and not args.on_table:
        attempts.append("phone")
    for attempt in attempts:
        h_phone = hp if attempt == "phone" else None
        try:
            loc_idx = sorted(sharp_first)[::max(1, len(sharp_first) // 40)]
            loc = None
            if TT.BOARD_MASKER is not None:
                loc = TT.locate_prop(sess, loc_idx, n, p0, centre, R_nominal_mm=R_nom, search_height=not args.on_table,
                                     methods=("board",), fixed_height_mm=h_phone if not args.on_table else None, log=log)
                if loc is None:
                    log("  板判据没有找到桨，改用颜色判据再找")
            if loc is None:
                loc = TT.locate_prop(sess, loc_idx, n, p0, centre, R_nominal_mm=R_nom, search_height=not args.on_table, log=log)
        except ValueError as e:
            if board_report is None:
                raise
            log(f"  板位姿已保存，但颜色定位失败：{e}。黑白板没有可供旧颜色方法区分的背景；本次没有几何结果")
            return 4
        if loc is None:
            log("没有找到像桨的物体。桌面要有颜色（饱和度高），桨要是灰、黑、白一类的中性色，整支桨要在画面里。结束")
            return 4
        R_est = loc["R_est_mm"]
        if R_nom and abs(R_est - R_nom) / R_nom > 0.25:
            log(f"  找到的物体半径约 {R_est:.0f} mm，与标称 {R_nom:.0f} mm 相差超过四分之一，可能选错了物体；继续，但结果要核对")
        # 桨垫高时（翻面采集，下面垫着罐子）：后面各步都在"桨的坐标平面"里做，它与桌面平行、在桨的中间高度以下 PLANE_BELOW 毫米，
        # 作用与贴着桌面时的桌面相同（外形只在这个平面以上求）。
        # 高度以 LiDAR 量的毂顶为准（hub_height_from_depth），各帧轮廓一致性求出的高度只作核对：2026-09-22 用碘伏瓶架桨那次后者差了 29 mm。
        # 毂顶到桨的中间高度约 8 mm；桨的最低处比中间高度低几毫米，量高度本身有几毫米误差，所以平面再往下留 15 mm。
        PLANE_BELOW = 15.0
        h_cons = float(loc.get("height_above_table_mm", 0.0))
        h_sup = h_cons
        h_top, n_depth = TT.hub_height_from_depth(sess, ok[::max(1, len(ok) // 200)], n, p0, loc["centre_world"], log=log)
        h_mask, mask_info = None, {}
        # 手机端没有定下桨高时（旧会话、Mac 端没有手机的 coverage.json、只有暂定值），找位置搜得的高度系统偏低（任务 K），
        # 按掩码定高改为在 0 到 300 mm 分窗粗搜、不依赖起点，而且不管搜得多少都做（2026-10-11，Andy 定；搜得 0 mm 且 LiDAR 量不到
        # 25 mm 时原来整步跳过，10-04 就是这样）。有手机桨高时照旧：起点 ±60 mm。
        full_range = TT.BOARD_MASKER is not None and h_phone is None and not args.on_table
        if full_range or h_cons > 0 or (h_top is not None and h_top >= 25.0):
            # 桨可能垫高了：高度以 Vision 掩码为准（height_by_masks），一致性和 LiDAR 的值只作核对
            T_probe = TT.table_frame(n, loc["centre_world"], x_hint=loc["span_dir_world"])
            idx_h, _ = TT.select_frames(sess, ok, blur, T_probe, max_frames=60, max_blur_px=args.max_blur_px, log=lambda *a, **k: None)
            idx_h = [k for k in idx_h if TT.view_angles(sess, [k], T_probe)[0][1] >= 15.0]     # 平视的帧掩码不可靠，不用
            # 板模式用板判据的掩码求高度（Vision 在黑白格上分不准，2026-09-23 14:05 的数据得 23 mm，实际约 60 mm）
            mask_fn = TT._board_masks if TT.BOARD_MASKER is not None else None
            if full_range:
                log("  手机端没有定下桨高：按掩码定高在 0 到 300 mm 分窗粗搜（窗心每 60 mm 一个、各窗单独做掩码），不依赖找位置搜得的起点")
            h_mask, c_mask, d_mask, mask_info = TT.height_by_masks(sess, idx_h, loc, n, p0, R_nom, max(h_cons, (h_top or 0.0)),
                                                                   mask_fn=mask_fn, h_range=(0.0, 300.0) if full_range else None, log=log)
            if mask_fn is not None:
                mask_info["mask_source"] = "board"
            if h_mask is not None:
                h_sup = h_mask if h_mask >= 20.0 else 0.0
                loc = dict(loc, centre_world=c_mask, span_dir_world=d_mask, height_above_table_mm=h_sup)
        if attempt == "search" and len(attempts) > 1 and (h_mask is None or abs(h_sup - hp) > 25.0):
            log(f"  按各帧搜得的高度 {h_sup:.0f} mm 与手机端定位的 {hp:.1f} mm 相差超过 25 mm" + ("（掩码也没定出）" if h_mask is None else "")
                + "：改按手机端的高度重找位置")
            continue
        break
    if args.prop_height_mm is not None:
        h_sup = float(args.prop_height_mm)
        c_fix = loc["centre_world"] - (loc["centre_world"] @ n - p0 @ n - h_sup) * n      # 桨心挪到指定高度，xy 不变
        loc = dict(loc, centre_world=c_fix, height_above_table_mm=h_sup)
        log(f"  检验用：桨的中间高度不按求得的值，按指定的 {h_sup:.0f} mm")
    log(f"  桨的高度：按{'板判据' if TT.BOARD_MASKER is not None else ''}掩码 " + (f"{h_mask:.0f} mm（展向线落在掩码内的比例 {mask_info.get('best_cover', 0):.2f}）" if h_mask is not None else f"没有求出（{mask_info.get('skipped')}）")
        + (f"；找位置按手机端定位的 {h_cons:.0f} mm" if h_phone is not None else f"；按各帧轮廓一致性 {h_cons:.0f} mm") + "；LiDAR 量毂顶 " + (f"{h_top:.0f} mm（{n_depth} 帧）" if h_top is not None else "量不出") + f"。采用 {h_sup:.0f} mm")
    # 高度定下之后重求半径和沿展向的桨心（2026-10-10 任务 J）：找位置只看 iPad 外形以内，桨垫高时叶尖沿视线落在外形以外，
    # 各帧选中的块大多在外形边上断开，按"两端到中心距离的中位数"求的半径偏短三成（00:34：100 mm，标称 139.7 mm），
    # 按掩码定高给的桨心也偏向一侧（00:34 11.6 mm、10-04 28.1 mm）。改为每侧取第二远的端点（TT.extent_from_picks，不用标称半径）。
    # 只在板模式做：颜色判据的掩码不在外形边上断开，没有这个问题，也没有在那种数据上核对过。
    locate_extent = None
    if TT.BOARD_MASKER is not None and loc.get("picks"):
        locate_extent = TT.extent_from_picks(loc["picks"], n, p0, h_sup, loc["centre_world"], loc["span_dir_world"])
        if locate_extent is not None:
            log(f"  按高度 {h_sup:.0f} mm 由找位置各帧两端重求：两叶各伸出 {locate_extent['extent_a_mm']:.1f}、{locate_extent['extent_b_mm']:.1f} mm"
                f"（各侧第二远的端点；{locate_extent['n_frames_on_line']}/{locate_extent['n_frames']} 帧的块在展向线上，端点 "
                f"{locate_extent['n_ends'][0]}/{locate_extent['n_ends'][1]} 个），半径约 {locate_extent['R_est_mm']:.0f} mm"
                f"（原来 {R_est:.0f} mm），桨心沿展向挪 {locate_extent['shift_mm']:+.1f} mm")
            loc = dict(loc, centre_world=locate_extent["centre_world"])
            R_est = locate_extent["R_est_mm"]
        else:
            log("  找位置各帧的两端在展向线某一侧没有端点，半径和桨心沿用原来的")
    support, h_hull = None, 30.0
    origin = loc["centre_world"]
    if h_sup > 0:
        origin = loc["centre_world"] - PLANE_BELOW * n
        support = {"radius_mm": args.support_radius_mm, "z_top_mm": PLANE_BELOW, "z_bottom_mm": -(h_sup - PLANE_BELOW),
                   "forced": args.support_radius_mm is not None}      # 指定了半径就每帧都遮；不指定时只遮掩码里带着支撑物的帧
        h_hull = 30.0 + PLANE_BELOW
        log(f"  桨不在桌面上：桨的中间高度取桌面以上 {h_sup:.0f} mm，按桨下面垫着支撑物处理；桨心 {np.round(loc['centre_world']).tolist()}，半径约 {R_est:.0f} mm")
        log("  支撑物在画面里占的区域记为看不到；r/R 小于支撑物半径的站位量不了")
    T_tw2 = TT.table_frame(n, origin, x_hint=loc["span_dir_world"])      # x 轴沿展向
    if args.min_elevation is not None and args.min_elevation > -90:
        n_before = len(ok)
        ok = [k for k, a in zip(ok, TT.view_angles(sess, ok, T_tw2)) if a[1] >= args.min_elevation]
        if len(ok) < n_before:
            log(f"  只用仰角不低于 {args.min_elevation:.0f}° 的帧：{n_before} 帧剩 {len(ok)} 帧（平视的帧先不用，见 --min-elevation 的说明）")
    idx, select_info = TT.select_frames(sess, ok, blur, T_tw2, max_frames=args.max_frames, max_blur_px=args.max_blur_px,
                                        az_bin=args.view_bin_deg[0], el_bin=args.view_bin_deg[1], log=log)
    if board_report is not None:
        TB.mark_selected(board_report, idx, out)
    if len(idx) < 12:
        log("可用的视角不足 12 个，结束")
        return 3
    # 视角覆盖：与手机端实时提示同一套分格。一份按手机端的 5 像素模糊线，一份按这次实际选帧用的模糊线。
    R_cov = R_nom or R_est
    coverage = {"guide_rule": TT.coverage_report(sess, ok, blur, T_tw2, R_cov, max_blur_px=5.0, raised=h_sup > 0),
                "as_selected": TT.coverage_report(sess, ok, blur, T_tw2, R_cov, max_blur_px=select_info["blur_limit_px"], raised=h_sup > 0)}
    log(f"  视角覆盖（模糊不超过 {select_info['blur_limit_px']:.0f} 像素、整支桨在画面里的帧；方位以展向为 0°）：")
    for line in TT.coverage_lines(coverage["as_selected"]):
        log("    " + line)
    if phone_cov_data:
        try:
            pc = phone_cov_data
            c_phone = np.array(pc["location"]["centre_world_m"]) * 1000.0
            a_phone = np.array(pc["location"]["axis_world"])
            if board_report is not None:
                B = np.array(board_report["T_board_from_arkit_m"])
                c_phone = B[:3, :3] @ c_phone + 1000.0 * B[:3, 3]
                a_phone = B[:3, :3] @ a_phone
            d_c = float(np.linalg.norm(c_phone - loc["centre_world"]))
            d_a = float(np.degrees(np.arccos(min(1.0, abs(float(a_phone @ loc["span_dir_world"]))))))
            coverage["phone_vs_pipeline"] = {"centre_diff_mm": d_c, "axis_diff_deg": d_a}
            if "prop_raise_m" in pc:
                coverage["phone_vs_pipeline"]["phone_raise_mm"] = 1000.0 * float(pc["prop_raise_m"])
                log(f"  手机端用 LiDAR 量得桨比桌面高 {1000.0 * float(pc['prop_raise_m']):.0f} mm，这里取 {h_sup:.0f} mm")
            log(f"  手机端实时定位与这里的定位相比：中心相差 {d_c:.0f} mm，展向相差 {d_a:.1f}°")
        except Exception as e:                                  # 手机端的记录只作核对，读不了不影响处理
            log(f"  手机端的 coverage.json 读不了：{e}")

    progress(4, "以桨为中心按颜色分割")
    # 范围：沿展向的长圆形。宽度留出"桨离桌面十几毫米、斜着看时投影会偏出去"的余量。
    # 长度（2026-10-10 任务 I 改）：原来按找位置得的半径 R_est。10-10 00:34 的会话找位置只得 90 到 100 mm（标称 139.7 mm；
    # 其中一次是找位置先按手机高度的版本，得 90 mm），范围与粗外形只到离找位置的桨心 135 到 145 mm，B 叶尖（离那里约 150 mm）
    # 在范围外：粗外形 B 端停在 -133.75 mm（90 mm 那次，叶尖定准 B 端只有 1 个视角，0/11 可信）或 -144.32 mm（100 mm，
    # 靠叶尖定准往外找 8 mm 才找回）。知道标称半径时取两者中较大的；--roi-radius located 恢复原来的做法。
    R_roi = max(R_est, R_nom) if (R_nom and args.roi_radius == "max") else R_est
    if R_roi != R_est:
        log(f"  分割范围与粗外形范围按标称半径 {R_roi:.1f} mm 加 45 mm（找位置得的半径 {R_est:.0f} mm 比它小）")
    half_len = R_roi + 45.0
    if args.test_roi_half_len_mm is not None:
        half_len = float(args.test_roi_half_len_mm)
        log(f"  检验用：分割范围与粗外形范围的半长按指定的 {half_len:.0f} mm")
    half_wid = 0.18 * R_est + 55.0
    roi_poly = TT.capsule_polygon(half_len, half_wid)
    mask_source = args.mask_source
    if mask_source == "auto":
        mask_source = "vision" if VM.build_tool(log) is not None else "colour"
    split_method, split_scores = "vision", None
    if mask_source == "colour":
        methods = ("board", "chroma", "saturation") if TT.BOARD_MASKER is not None else ("chroma", "saturation")
        split_method, split_scores = TT.choose_split_method(sess, idx, T_tw2, roi_poly, methods=methods, log=log)
    elif TT.BOARD_MASKER is not None:
        split_method = "vision+board"
        log("  屏幕以内按板判据、iPad 外形以外用 macOS 的前景物体分割（Vision）分出桨，不做 GrabCut")
    else:
        log("  用 macOS 的前景物体分割（Vision）分出桨，不做 GrabCut")
    z_mid = PLANE_BELOW if support is not None else 6.0
    vision_crop = (TT.capsule_polygon(R_cov + 20.0, 0.16 * R_cov + 20.0), z_mid - 20.0, z_mid + 20.0, 20)
    cons = None
    if TT.BOARD_MASKER is not None and split_method == "vision+board" and (args.span_band or args.depth_gate):
        cons = SC.initial_band(T_tw2, R_cov, z_mid, band=args.span_band, depth=args.depth_gate,
                               support=support, far_mm=args.depth_far_mm)
        log(f"  屏幕范围以外的分割约束：" + "，".join(
            ([f"第 1 层带子（沿展向到 {cons.L:.0f} mm，横向半宽 {cons.w_v[0]:.1f} mm，高度 {cons.z_lo:.0f} 到 {cons.z_hi:.0f} mm）"] if cons.band else [])
            + ([f"第 2 层深度（LiDAR 点离带子超过 {cons.far_mm:.0f} mm 的前景记为不知道）"] if cons.depth else [])))
    views, infos = TT.colour_views(sess, idx, T_tw2, roi_poly, grabcut=not args.no_grabcut, debug_dir=dbg,
                                   mask_source=mask_source, support=support, vision_crop=vision_crop, roi_height_mm=h_hull,
                                   log=log, **({"constraints": cons} if cons is not None else {}))
    if cons is not None:
        log("  " + SC.summarise(infos))
    if mask_source == "vision" and not any(i.get("method") == "vision" for i in infos) and split_method != "vision+board":
        split_method = "colour_fallback"              # 工具运行失败，colour_views 里已退回按颜色分割
    RP.write_json(out / "tabletop_masks.json", infos)
    if support is not None:
        n_masked = sum(1 for v in views if v["info"].get("support_masked"))
        log(f"  {len(views)} 帧里有 {n_masked} 帧遮掉了支撑物所在的区域，其余的帧掩码里没有带着支撑物")
    n_touch = sum(1 for v in views if v["info"].get("touches_roi"))
    if n_touch:
        log(f"  有 {n_touch} 帧里物体伸到了范围边上：别的中性色物体连进来了，或桨的一部分在范围外")
    if len(views) < 12:
        log("按颜色分割后可用帧不足 12 张，结束")
        return 6

    progress(5, "叶尖与桨坐标系")
    views = TT.filter_views_by_area(views, T_tw2, log=log)
    views = TT.filter_views_by_span(views, T_tw2, R_cov, z_mid, log=log)
    if len(views) < 12:
        log("与桨的位置对得上的视角不足 12 个，结束")
        return 6
    posefix_info = None
    do_posefix = args.posefix
    if do_posefix is None and args.pose_source == "board":
        do_posefix = False
        log("  标记板模式默认不做位姿慢漂移修正；--posefix 可强制开启")
    if do_posefix is None:
        # 自动规则由 2026-09-21 的三份真机数据定出，样本很少：
        # 覆盖一整圈的两份（19:04、23:17）修正后弦长与桨叶角都明显变好；只扫了半圈的一份（22:06）修正后弦长反而变差，
        # 因为只从一侧看时外形对高度和平移的约束不够。按颜色分割时掩码常缺叶尖，修正会把叶尖削掉，所以只在 Vision 分割时自动开启。
        used_vision = any(v["info"].get("method") == "vision" for v in views)
        az = select_info.get("azimuth_coverage_deg", 0)
        do_posefix = used_vision and az >= 270
        log(f"  位姿慢漂移修正：{'做' if do_posefix else '不做'}（Vision 分割：{'是' if used_vision else '否'}，方位覆盖约 {az}°，要求不少于 270°）")
    if do_posefix:
        # 位姿慢漂移修正：依据是桨自己的外形，见 propscan/posefix.py。
        corr, posefix_info = PF.refine_drift(sess, ok, blur, T_tw2, roi_poly, half_len, half_wid, R_cov, mask_source=mask_source, support=support, h_max=h_hull, z_mid=z_mid, vision_crop=vision_crop, log=log)
        if corr is None:
            log(f"  位姿慢漂移修正没有做：{posefix_info}")
        else:
            for v in views:
                v["T"] = v["T"] @ corr(sess.frames[v["k"]].t_sec)
    pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, log=log)
    hull_tol_px = 1.0
    # 粗外形只用来定叶尖和桨坐标系。采集时间长时 ARKit 位姿之间有几毫米的不一致，1 到 3 mm 厚的叶片在严格的交集里会整个消失；
    # 这时逐级放宽像素容差和离群比例再试，并把实际用的值记下来。各站位的前后缘点不受影响：那一步是逐帧定边界线再求公共点。
    for tol, frac in ((4.0, 0.12), (8.0, 0.15), (16.0, 0.20)):
        if len(pts2) >= 200:
            break
        log(f"  粗外形只有 {len(pts2)} 个点：各视角之间对不上，多半是位姿有几毫米的不一致。放宽到容差 {tol:.0f} 像素、离群比例 {frac:.2f} 再试")
        pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, outlier_frac=frac, tol_px=tol, log=log)
        hull_tol_px = tol
    if len(pts2) < 200:
        log("粗外形几乎没有点，结束")
        return 5
    T_pw, R_mm, align_info, (tipA, tipB, h_tip) = TT.align_from_hull(pts2, T_tw2)
    log(f"  粗外形：R ≈ {R_mm:.1f} mm，叶尖高度约 {h_tip:.1f} mm，外形高度 95 分位 {align_info['hull_height_p95_mm']:.1f} mm")
    (aA, aB), (naA, naB) = align_info["tip_apex_xy_table"], align_info["tip_apex_n_points"]
    latA, latB = align_info["tip_apex_lateral_mm"]
    log(f"  粗外形两端的叶尖最外点（桌面系 xy；沿展向离毂最远 {TT.TIP_APEX_BAND_MM:g} mm 以内的点的平均）："
        f"A ({aA[0]:.2f}, {aA[1]:.2f})，{naA} 点，离主方向线 {latA:+.2f} mm；B ({aB[0]:.2f}, {aB[1]:.2f})，{naB} 点，{latB:+.2f} mm；"
        f"两点连线与主方向相差 {align_info['tip_apex_line_vs_span_deg']:+.2f}°。叶尖沿这两点的连线找")
    # 退路（2026-10-11，Andy 定）：范围划短了叶尖会被截在范围外（10-10 00:34 找位置半径 100 mm、范围半长 145 mm，B 叶尖在 150 mm 外，
    # 0/11 可信）。型号已知时有标称半径下限、找位置的半径也已改为定高后重求，但型号不知道又垫得高或桨更长时半径仍可能短。
    # 所以不猜半径、看结果：粗外形一端离范围边不到 5 mm 就把范围加长 40 mm，重做分割与粗外形，最多两次。只在板模式做。
    roi_extend = 0
    while TT.BOARD_MASKER is not None and roi_extend < 2 and max(aA[0], -aB[0]) >= half_len - 5.0:
        roi_extend += 1
        log(f"  粗外形一端贴着分割范围的边（A 端 {aA[0]:+.1f} mm、B 端 {aB[0]:+.1f} mm，范围半长 {half_len:.0f} mm）："
            f"范围加长 40 mm 到 {half_len + 40.0:.0f} mm，重做分割与粗外形（第 {roi_extend} 次，最多两次）")
        half_len += 40.0
        roi_poly = TT.capsule_polygon(half_len, half_wid)
        views, infos = TT.colour_views(sess, idx, T_tw2, roi_poly, grabcut=not args.no_grabcut, debug_dir=dbg,
                                       mask_source=mask_source, support=support, vision_crop=vision_crop, roi_height_mm=h_hull,
                                       log=log, **({"constraints": cons} if cons is not None else {}))
        RP.write_json(out / "tabletop_masks.json", infos)
        views = TT.filter_views_by_area(views, T_tw2, log=log)
        views = TT.filter_views_by_span(views, T_tw2, R_cov, z_mid, log=log)
        if len(views) < 12:
            log("与桨的位置对得上的视角不足 12 个，结束")
            return 6
        pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, log=log)
        hull_tol_px = 1.0
        for tol, frac in ((4.0, 0.12), (8.0, 0.15), (16.0, 0.20)):
            if len(pts2) >= 200:
                break
            pts2 = TT.coarse_hull(views, T_tw2, half_len, half_wid, h_max=h_hull, voxel=1.0, outlier_frac=frac, tol_px=tol, log=log)
            hull_tol_px = tol
        if len(pts2) < 200:
            log("粗外形几乎没有点，结束")
            return 5
        T_pw, R_mm, align_info, (tipA, tipB, h_tip) = TT.align_from_hull(pts2, T_tw2)
        (aA, aB), (naA, naB) = align_info["tip_apex_xy_table"], align_info["tip_apex_n_points"]
        latA, latB = align_info["tip_apex_lateral_mm"]
        log(f"  重做后粗外形：R ≈ {R_mm:.1f} mm，两端最外点 A ({aA[0]:.2f}, {aA[1]:.2f})，{naA} 点；B ({aB[0]:.2f}, {aB[1]:.2f})，{naB} 点")
    if support is not None:
        TT.apply_support_mask(views)          # 从这里起只看桨自己的边界
    tip_excl = None
    if cons is not None:
        tip_excl = SC.tip_cut_views(views, T_tw2, tipA, tipB, h_tip)
        log(f"  叶尖定准：叶尖附近掩码被分割约束截过的视角不用（A 端 {len(tip_excl['A'])} 个、B 端 {len(tip_excl['B'])} 个，共 {len(views)} 个视角）")
    tips = TT.refine_tips(views, T_tw2, tipA, tipB, h_tip, exclude=tip_excl)
    tip_info = None
    if tips is not None:
        tA, tB, tip_rec = tips
        T_pw, R_ref = TT.shift_prop_frame(T_pw, T_tw2, tA, tB)
        fb = tip_rec["fallback"]
        tip_info = {"R_coarse_mm": R_mm, "R_refined_mm": R_ref, "spread_mm": tip_rec.get("spread_mm"),
                    "n_views": [tip_rec.get("n_P"), tip_rec.get("n_Q")],
                    "n_views_A": tip_rec["n_A"], "n_views_B": tip_rec["n_B"],
                    "height_mm": tip_rec["height_mm"], "height_hull_mm": tip_rec["height_hull_mm"],
                    "height_rule": tip_rec["height_rule"], "height_grid_mm": tip_rec["height_grid_mm"],
                    "height_candidates": tip_rec["height_candidates"],
                    "min_views": tip_rec["min_views"], "max_view_ratio": tip_rec["max_view_ratio"], "fallback": fb,
                    "search_line": "tip_apex", "apex_xy_table": [list(aA), list(aB)],
                    "line_xy_table": [tip_rec["tipA_line_xy"], tip_rec["tipB_line_xy"]],
                    "beyond_apex_mm": [tip_rec["tipA_beyond_apex_mm"], tip_rec["tipB_beyond_apex_mm"]],
                    "tips_xy_table": [tA.tolist(), tB.tolist()],
                    "n_excluded_cut": tip_rec.get("n_excluded_cut")}
        cand = "，".join(f"{c['height_mm']:g} mm {c['n_A']}/{c['n_B']}" for c in tip_rec["height_candidates"])
        how = ("每 {:g} mm 一格按较少一端的可用视角找峰、抛物线求顶点，峰在 {:g} mm".format(tip_rec["height_step_mm"], tip_rec["height_grid_mm"])
               if tip_rec["height_rule"] == "peak" else "每 {:g} mm 一格按可用视角最多选".format(tip_rec["height_step_mm"]))
        log(f"  叶尖定准：高度 {tip_rec['height_mm']:.3f} mm（粗外形叶尖高度 {h_tip:g} mm，±{TT.TIP_HEIGHT_SEARCH_MM:g} mm 内{how}；"
            f"各高度 A/B 可用视角 {cand}）；可用视角 A {tip_rec['n_A']}、B {tip_rec['n_B']}")
        for end in ("A", "B"):
            by = tip_rec[f"tip{end}_beyond_apex_mm"]
            if fb[end]:
                log(f"  ! 叶尖定准：{end} 端{fb[end]}（要求每端至少 {tip_rec['min_views']} 个、两端相差不超过一倍），"
                    f"退回粗外形最外点作 {end} 叶尖")
            elif by is not None:
                log(f"  叶尖定准：{end} 叶尖比粗外形最外点沿连线往外 {by:+.2f} mm")
        if fb["A"] and fb["B"]:
            log("  ! 叶尖定准：两端都退回粗外形最外点，量得的直径偏短约 1 到 3 mm（粗外形是各视角的交集，叶尖处偏小）")
        log(f"  叶尖定准：R 由 {R_mm:.2f} 改为 {R_ref:.2f} mm（各帧边界线的离散 {tip_rec.get('spread_mm', float('nan')):.2f} mm）")
        R_mm = R_ref
    else:
        log("  叶尖没有定准（可用的帧不够），R 取粗外形的值")
    if R_nom:
        log(f"  量得直径 {2 * R_mm / 25.4:.3f} in，标称 {dia_in} in，相差 {100 * (R_mm - R_nom) / R_nom:+.2f}%")
    R_measured = R_mm
    hub_check = None
    if not args.no_hub_axis_check:
        # 与叶尖无关的桨轴核对：俯视帧里找毂中心孔交会成桨轴，看两叶尖中点离它多远。只核对，不改原点。
        bridged = set()
        if board_report is not None:
            by_index = {fr.index: k for k, fr in enumerate(sess.frames)}
            bridged = {by_index[f["frame_index"]] for f in board_report.get("frames", [])
                       if f.get("source") != "board" and f.get("frame_index") in by_index}
        hub_check = TT.hub_axis_check(sess, views, T_tw2, T_pw, R_measured, pts_table=pts2, z_guess_mm=z_mid + 8.0,
                                      exclude_k=bridged, debug_dir=dbg)
        if hub_check.get("ok"):
            hc = hub_check
            side = "A" if hc["tips_mid_minus_axis_span_mm"] > 0 else "B"
            halves = "、".join(f"{-h:+.2f}" for h in hc["halves_axis_span_mm"])
            log(f"  桨轴核对（毂中心孔，{hc['n_used']} 帧交会，重投影残差中位 {hc['reproj_px_median']:.1f} px，孔径约 {hc['hole_diameter_mm_median']:.1f} mm）："
                f"两叶尖中点离桨轴沿展向 {hc['tips_mid_minus_axis_span_mm']:+.2f} mm（偏向 {side} 叶；按仰角分两半交会为 {halves} mm），"
                f"横向 {hc['tips_mid_minus_axis_lateral_mm']:+.2f} mm；A 叶尖离轴 {hc['tipA_from_axis_mm']:.2f} mm，B 叶尖 {hc['tipB_from_axis_mm']:.2f} mm")
            if hc["warn"]:
                log(f"  ! 桨轴核对：两叶尖中点离桨轴沿展向超过 {hc['warn_limit_mm']:g} mm。原点偏差 δ 会让两叶在 r∓δ 处取截面，"
                    "内段两叶角差约为扭转率 × δ；原点没有按它修改")
        else:
            log(f"  桨轴核对没有做成，跳过：{hub_check.get('reason')}")
    if R_nom and not args.measured_radius:
        R_mm = R_nom
        log(f"  站位与 c/R 按标称半径 {R_nom:.2f} mm 计算；量得的半径 {R_measured:.2f} mm 只作核对")
    RP.write_json(out / "alignment.json", {"T_prop_from_world": T_pw.tolist(), "R_mm": R_mm, "R_measured_mm": R_measured,
                                           "mode": "tabletop"})

    hub_t = None
    if support is not None:
        # 支撑物圆柱原来按找桨步骤的桨心放；挪到两叶尖中点（桨系原点）下面，重算看不到的区域（见 TT.recentre_support）
        hub_t = (T_tw2 @ np.linalg.inv(T_pw))[:2, 3]
        off = float(np.linalg.norm(hub_t))
        n_rc = TT.recentre_support(views, T_tw2, hub_t, support)
        support["axis_offset_before_mm"] = off
        support["axis_to_hub_mm"] = 0.0 if n_rc else off
        support["n_views_recentred"] = n_rc
        log(f"  支撑物圆柱：找桨步骤给的轴离两叶尖中点 {off:.1f} mm，挪到两叶尖中点下面（现在相距 {support['axis_to_hub_mm']:.1f} mm），"
            f"重算了 {n_rc}/{len(views)} 个视角看不到的区域；半径按 {support['radius_mm']:.1f} mm（"
            + (f"量得 {support['radius_measured_mm']:.1f} mm 加 4 mm 余量）" if support.get("radius_measured_mm") else "没有量得，按指定值或默认值）"))

    progress(6, "各站位前后缘点（轮廓法）")
    h95 = align_info["hull_height_p95_mm"]
    kth = max(1, int(round(args.sil_outlier_frac * len(views))))
    pivot = np.array([z_mid, 0.0, 0.0])          # 桨系里桨心（桨的中间高度）的位置：倾斜绕它转
    tilt_info = {"pivot_prop_mm": pivot.tolist(), "correct": args.tilt_correct}
    if args.test_tilt_deg is not None:
        T_pw = TL.rotate_prop_frame(T_pw, TL.rotation(*args.test_tilt_deg), pivot)
        tilt_info["test_injected_deg"] = list(args.test_tilt_deg)
        log(f"  检验用：取截面前把桨系绕桨心转（绕弦向 {args.test_tilt_deg[0]:+g}°、绕展向 {args.test_tilt_deg[1]:+g}°），模拟桨歪了")

    # 可信帧只信板位姿的帧：ARKit 桥接的帧位姿可能差一两毫米，贴着弦面看时这点误差直接进凹面侧
    bridged_k = set()
    if board_report is not None:
        _by_index = {fr.index: k for k, fr in enumerate(sess.frames)}
        bridged_k = {_by_index[f["frame_index"]] for f in board_report.get("frames", [])
                     if f.get("source") != "board" and f.get("frame_index") in _by_index}

    def sections(T, prior=None):
        return SIL.extract_sections(views, T, R_mm, depth_mesh_prop=None, step=args.sil_step_mm, outliers=kth,
                                    tol_px=args.sil_tol_px, x_rng_default=(-1.0, h95 + 6.0), pick="largest",
                                    refine_passes=12, converge_mm=0.05, reach_mm=6.0, huber_mad=1.5, damping=0.5, carve_retry=True,
                                    min_seen_frac=0.3, init="upper", chord_prior=prior, trust_deg=args.sil_trust_deg,
                                    trust_exclude_k=bridged_k, log=log)

    def prior_from(rows_, stations=G.STATIONS):
        # 可信帧按上一遍的弦线定（没量到的站插值）；关掉时为 None
        return SIL.chord_prior_from_rows(rows_, R_mm, stations) if args.sil_trust_deg > 0 else None
    rows = sections(T_pw)
    prior = prior_from(rows)
    trust_pass_done = False
    chord_aligned_info = None
    cons2 = None
    if args.chord_aligned_per_station > 0:
        # 两遍：第一遍的弦线定出各站"贴着弦线看"的方向，在已选帧之外每站每叶补帧，分割后与原来的视角一起再求一遍截面。
        # 原来的视角、粗外形、叶尖、桨系都不变；补的帧只进各站位前后缘点这一步。
        pass1 = [dict({"c_R": None, "beta_deg": None, "n_points_A": 0, "n_points_B": 0}, **r) for r in rows]
        RP.write_sections_csv(out / "sections_pass1.csv", RP.apply_primary(pass1, "silhouette"))      # 加帧前，供对照
        geom = TT.chord_geometry(rows, R_mm, pitch_in=TT.model_pitch_in(model))
        quota = None
        if args.chord_aligned_targets:
            psb = json.loads(Path(args.chord_aligned_targets).read_text())["meta"]["chord_aligned"]["per_station_blade"]
            quota = {key: int(psb.get(f"{key[0]:.2f}{key[1]}", 0)) for key in geom}
            log(f"  每站每叶补帧张数按 {args.chord_aligned_targets}：" + "，".join(f"{k[0]:.2f}{k[1]} {n}" for k, n in sorted(quota.items()))
                + f"，共 {sum(quota.values())} 张")
        want = (lambda key: args.chord_aligned_per_station) if quota is None else (lambda key: quota.get(key, 0))
        # 分割后过不了检查的帧（多半是桨叶后面的背景物体被分进掩码），这一站这一叶按排名往后补，最多 --chord-aligned-rounds 轮
        have, tried, added, added_infos, rounds = {}, set(), [], [], []
        cons2 = None
        if cons is not None:
            # 贴弦帧的带子按第一遍截面：中心、展向取两叶尖中点与连线，横向按各站量得的弦线（seg_constraints.SpanBand.refined）
            cons2 = cons.refined(T_tw2, T_pw, rows, R_mm, R_nominal_mm=R_nom)
            log(f"  贴弦帧的分割约束带子：沿展向到 {cons2.L:.0f} mm，横向半宽 {cons2.w_v.min():.1f} 到 {cons2.w_v.max():.1f} mm（按第一遍各站弦线）")
        for rnd in range(max(1, args.chord_aligned_rounds)):
            if rnd:
                short = sum(1 for key in geom if len(have.get(key, [])) < want(key))
                if not short:
                    break
                log(f"  贴弦帧第 {rnd + 1} 轮：{short} 个站叶不足" + (f" {args.chord_aligned_per_station} 张" if quota is None else "目标张数")
                    + "，按排名往后补")
            new_idx, sel_info = TT.select_chord_aligned(sess, ok, blur, T_pw, geom, exclude=set(idx) | tried,
                                                        per_station=args.chord_aligned_per_station,
                                                        max_blur_px=select_info["blur_limit_px"], have=have,
                                                        mode=args.chord_aligned_mode, quota=quota, seed=args.chord_aligned_seed, log=log)
            if not new_idx:
                rounds.append({"select": sel_info})
                break
            tried |= set(new_idx)
            new_views, new_infos = TT.colour_views(sess, new_idx, T_tw2, roi_poly, grabcut=not args.no_grabcut, debug_dir=dbg,
                                                   mask_source=mask_source, support=support, vision_crop=vision_crop,
                                                   roi_height_mm=h_hull, log=log, **({"constraints": cons2} if cons2 is not None else {}))
            if cons2 is not None:
                log("  " + SC.summarise(new_infos))
            for i in new_infos:
                i["chord_aligned"] = True
                i["chord_aligned_round"] = rnd + 1
            for v in new_views:
                v["info"]["chord_aligned"] = True
            added_infos += new_infos
            RP.write_json(out / "tabletop_masks.json", infos + added_infos)
            new_views, f_info = TT.filter_added_views(new_views, views, T_tw2, R_cov, z_mid, log=log)
            if support is not None:
                TT.apply_support_mask(new_views)
                if hub_t is not None and support.get("n_views_recentred"):
                    TT.recentre_support(new_views, T_tw2, hub_t, support)
            for v in new_views:
                for s_r, b in sel_info["picks"].get(v["k"], []):
                    have.setdefault((s_r, b), []).append(v["k"])
            added += new_views
            rounds.append({"select": sel_info, "filter": f_info})
        balance_info = None
        if args.chord_aligned_balance and added:
            # 每站两叶只留两叶之中较少的张数，按选帧时的排名（先按轮次、轮内按夹角）留前面的；一帧只要在某个站叶里留下就保留
            rank = {}
            for rnd_i, rd in enumerate(rounds):
                for st in rd["select"]["stations"]:
                    for j, f in enumerate(st["frames"]):
                        rank.setdefault((st["r_R"], st["blade"], f["k"]), (rnd_i, j))
            before = {key: len(have.get(key, [])) for key in geom}
            keep_k = set()
            for s_r in sorted({key[0] for key in geom}):
                n_min = min(len(have.get((s_r, b), [])) for b in ("A", "B"))
                for b in ("A", "B"):
                    lst = sorted(have.get((s_r, b), []), key=lambda k: rank.get((s_r, b, k), (99, 99)))
                    keep_k.update(lst[:n_min])
            dropped = [v["k"] for v in added if v["k"] not in keep_k]
            added = [v for v in added if v["k"] in keep_k]
            have = {key: [k for k in lst if k in keep_k] for key, lst in have.items()}
            balance_info = {"per_station_blade_before": {f"{k[0]:.2f}{k[1]}": n for k, n in sorted(before.items())},
                            "frames_dropped": [sess.frames[k].index for k in dropped]}
            log(f"  两叶张数取较少的（--chord-aligned-balance）：去掉 {len(dropped)} 帧，留下 {len(added)} 帧")
        chord_aligned_info = {"rounds": rounds, "n_tried": len(tried), "n_views_used": len(added),
                              "per_station_blade": {f"{s_r:.2f}{b}": len(have.get((s_r, b), [])) for s_r, b in sorted(geom)},
                              "frames_used": [sess.frames[v["k"]].index for v in added]}
        if args.chord_aligned_mode != "aligned" or quota is not None or balance_info is not None:
            chord_aligned_info.update({"mode": args.chord_aligned_mode, "seed": args.chord_aligned_seed,
                                       "targets_from": args.chord_aligned_targets, "balance": balance_info})
        log("  贴弦帧最终每站每叶留下：" + "，".join(f"{k} {n}" for k, n in chord_aligned_info["per_station_blade"].items())
            + f"；共试 {len(tried)} 帧、留下 {len(added)} 帧")
        if board_report is not None:
            TB.mark_selected(board_report, idx, out, chord_aligned=[v["k"] for v in added])
        if added:
            views = views + added
            kth = max(1, int(round(args.sil_outlier_frac * len(views))))
            log(f"  加上 {len(added)} 张贴弦帧后共 {len(views)} 个视角（外包区域离群数 {kth}），重取各站位截面")
            rows = sections(T_pw, prior)
            trust_pass_done = True
    if prior is not None and not trust_pass_done:
        log(f"  按第一遍的弦线定各站的可信帧（视线与弦平面夹角不超过 {args.sil_trust_deg:g}°），重取各站位截面")
        rows = sections(T_pw, prior)
    tilt_info["estimate"] = TL.estimate(rows)
    log(f"  整桨相对板面的倾斜（由两叶弦中点的高度差、两叶桨叶角差估计）：{TL.describe(tilt_info['estimate'])}")
    est = tilt_info["estimate"]
    if args.tilt_correct != "none" and est.get("about_chord_deg") is not None:
        g = est["about_chord_deg"]
        a = (est.get("about_span_deg") or 0.0) if args.tilt_correct == "both" else 0.0
        T_pw = TL.rotate_prop_frame(T_pw, TL.rotation(g, a).T, pivot)
        tilt_info["applied_deg"] = [g, a]
        log(f"  按估计的倾斜把桨系转正（绕弦向 {g:+.2f}°、绕展向 {a:+.2f}°），重取各站位截面")
        rows = sections(T_pw, prior_from(rows))
        tilt_info["after"] = TL.estimate(rows)
        log(f"  转正后再估计：{TL.describe(tilt_info['after'])}")
        RP.write_json(out / "alignment_tilt_corrected.json", {"T_prop_from_world": T_pw.tolist(), "applied_tilt_deg": [g, a]})
    for r in rows:
        r.setdefault("c_R", None)
        r.setdefault("beta_deg", None)
        r.setdefault("n_points_A", 0)
        r.setdefault("n_points_B", 0)
    RP.apply_primary(rows, "silhouette")
    RP.write_sections_csv(out / "sections.csv", rows)
    if args.contours_out:
        # 3D 对比页（交付物/49_figures/prop3d.html）要的细密站位外包轮廓：同一批视角、同一桨系，只是站位更密并保留轮廓点；
        # 正式结果（sections.csv、compare.json）不受影响。原来由另一会话的缓存另算（notes/workflow_lab/2026-09-24_prop3d），缓存清掉后做不了。
        fine = sorted({round(x, 4) for x in np.arange(0.18, 0.98 + 1e-9, 0.02)} | {round(x, 4) for x in np.arange(0.35, 0.85 + 1e-9, 0.1)})   # 0.x5 站与闪光灯法的站位对上
        log(f"  另取 {len(fine)} 个细密站位的截面外包轮廓（--contours-out）")
        fine_rows = SIL.extract_sections(views, T_pw, R_mm, depth_mesh_prop=None, stations=fine, step=args.sil_step_mm, outliers=kth,
                                         tol_px=args.sil_tol_px, x_rng_default=(-1.0, h95 + 6.0), pick="largest",
                                         refine_passes=12, converge_mm=0.05, reach_mm=6.0, huber_mad=1.5, damping=0.5, carve_retry=True,
                                         min_seen_frac=0.3, init="upper", keep_contours=True, chord_prior=prior_from(rows, fine),
                                         trust_deg=args.sil_trust_deg, trust_exclude_k=bridged_k, log=lambda *a, **k: None)
        keep_rows = []
        for r in fine_rows:
            kr = {k: v for k, v in r.items() if isinstance(v, (int, float, str, bool, type(None)))}
            for bl in "AB":
                for key in (f"contour_{bl}", f"chord_{bl}"):
                    if key in r:
                        kr[key] = np.asarray(r[key]).round(3).tolist()
            keep_rows.append(kr)
        RP.write_json(out / "sections_contours.json", {"R_mm": R_mm, "R_measured_mm": R_measured, "T_prop_from_world": np.asarray(T_pw).tolist(),
                                                       "stations_from_to_step": [0.18, 0.98, 0.02], "stations_extra": [0.35, 0.45, 0.55, 0.65, 0.75, 0.85], "n_views": len(views), "rows": keep_rows})
    tilt = [0.5 * (r["beta_deg_A_sil"] - r["beta_deg_B_sil"]) for r in rows
            if r.get("beta_deg_A_sil") is not None and r.get("beta_deg_B_sil") is not None and 0.3 <= r["r_R"] <= 0.9]
    tilt_deg = float(np.median(tilt)) if tilt else None
    for r in rows:
        bg, cg = r["beta_ab_gap_deg"], r["c_R_ab_gap"]
        bg_text = f"{bg:.2f}°" if bg is not None else "无值"
        cg_text = f"{100 * cg:.2f}%" if cg is not None else "无值"
        quality = "可信" if r["ab_reliable"] else "! 不可信"
        if r.get("c_R_sil") is not None:
            log(f"  r/R {r['r_R']:.2f}  c/R {r['c_R_sil']:.4f}  beta {r['beta_deg_sil']:.2f}"
                f"  （A {r.get('beta_deg_A_sil') or float('nan'):.2f} / B {r.get('beta_deg_B_sil') or float('nan'):.2f}，"
                f"用到的帧 {r.get('chord_views_A_sil')}/{r.get('chord_views_B_sil')}）"
                f"  两叶角差 {bg_text}，弦长相对差 {cg_text}，{quality}")
        else:
            log(f"  r/R {r['r_R']:.2f}  无量测值；两叶角差 {bg_text}，弦长相对差 {cg_text}，{quality}")
    if tilt_deg is not None:
        log(f"  两叶桨叶角之差的一半（中位）{tilt_deg:+.2f}°：仅作差异诊断；可能包含整桨倾斜、分割或位姿误差，不能据此认定平均后已抵消")

    progress(7, "读参照几何")
    pe0_path, uiuc_path = args.ref_pe0, args.ref_uiuc
    if pe0_path is None or uiuc_path is None:
        gp, gu = RF.guess_reference_files(model, args.pe0_root, args.uiuc_root)
        pe0_path = pe0_path or (str(gp) if gp else None)
        uiuc_path = uiuc_path or (str(gu) if gu else None)
    pe0 = RF.load_pe0(pe0_path) if pe0_path else None
    uiuc = RF.load_uiuc(uiuc_path) if uiuc_path else None
    log(f"  PE0: {pe0_path}  UIUC: {uiuc_path}")

    progress(8, "写出 JSON / CSV / PNG")
    compare = RP.build_compare(rows, pe0, uiuc)
    compare["meta"] = {"session_id": sess.meta.get("session_id"), "prop_model": model, "route": sess.route,
                       "device": sess.meta.get("device"), "mode": "tabletop", "primary": "silhouette",
                       "surface_prep": sess.meta.get("surface_prep", ""),
                       "n_frames": len(sess.frames), "n_frames_with_pose": len(idx), "n_frames_fused": len(views),
                       "R_mm": R_mm, "R_measured_mm": R_measured, "radius_source": "measured" if R_mm == R_measured else "nominal",
                       "diameter_in": 2 * R_measured / 25.4, "diameter_nominal_in": dia_in,
                       "table_plane": plane_info, "tips": tip_info, "hub_axis_check": hub_check, "align": align_info, "tilt_about_span_deg": tilt_deg, "prop_tilt": tilt_info,
                       "frame_selection": select_info, "roi_radius_mm": R_roi, "roi_half_len_mm": half_len, "roi_extended": roi_extend, "R_est_mm": R_est,
                       "locate_extent": None if locate_extent is None else {k: v for k, v in locate_extent.items() if k != "centre_world"},
                       "seg_constraints": None if cons is None else {"pass1": cons.info(), "pass2": None if cons2 is None else cons2.info()}, "chord_aligned": chord_aligned_info,
                       "sil_trust": {"deg": args.sil_trust_deg, "spare_from": SIL.TRUSTED_SPARE_FROM, "outlier_frac": args.sil_outlier_frac, "n_bridged_excluded": len(bridged_k),
                                     "per_station_blade": {f"{rr['r_R']:.2f}{b}": rr[f"trusted_views_{b}_sil"] for rr in rows for b in ("A", "B") if f"trusted_views_{b}_sil" in rr}},
                       "coverage": coverage, "coarse_hull_tol_px": hull_tol_px, "split_method": split_method, "height_above_table_mm": h_sup, "height_by_consistency_mm": h_cons, "locate_height_source": "phone" if h_phone is not None else "search", "hub_top_by_depth_mm": h_top, "height_by_masks": mask_info, "support": support, "split_scores": split_scores, "posefix": posefix_info,
                       "grabcut": not args.no_grabcut, "ref_pe0": pe0_path, "ref_uiuc": uiuc_path,
                       "pipeline_version": __version__, "elapsed_sec": time.time() - t0}
    if board_report is not None:
        compare["meta"]["pose_source"] = "board"
        compare["meta"]["board_poses"] = {k: board_report.get(k) for k in ("n_board", "n_arkit_bridged", "bridge", "n_rejected", "n_candidates",
                                                                           "rejection_reasons", "max_rms_px", "min_markers",
                                                                           "marker_edge_inset_mm", "rms_summary", "undistort", "distortion_check")}
        if board_report.get("gate"):              # board_gate_v1 的会话才有（旧会话的 compare.json 不变）
            compare["meta"]["board_poses"]["gate"] = board_report["gate"]
            compare["meta"]["board_poses"]["gate_constants"] = board_report.get("gate_constants")
        if TT.BOARD_MASKER is not None:
            compare["meta"]["board_occlusion"] = TT.BOARD_MASKER.scene.info()
    RP.write_json(out / "compare.json", compare)
    RP.write_plots(out, compare, title=f"{model} / tabletop")
    for name in ("uiuc", "pe0"):
        for suffix, label in (("", "全部站位，主结果"), ("_reliable", "仅可信站位，参考")):
            v = compare["summary"][f"vs_{name}{suffix}"]
            c, b = v["cR_median_abs_relerr"], v["beta_median_abs_diff_deg"]
            ct = f"{100 * c:.2f}%" if c is not None else "无值"
            bt = f"{b:.2f}°" if b is not None else "无值"
            log(f"  vs {name.upper()}（{label}，r/R 0.35–0.85）: c/R 中位相对误差 {ct}（线 5%），"
                f"beta 中位差 {bt}（线 1.5°），{v['n_stations']} 站")
    q = compare["summary"]["ab_quality"]
    log(f"  可信 {q['n_reliable_stations']}/{q['n_stations']} 站；不可信 r/R：{q['unreliable_r_R']}")
    log(f"完成，用时 {time.time() - t0:.1f} s，输出在 {out}")
    log_f.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
