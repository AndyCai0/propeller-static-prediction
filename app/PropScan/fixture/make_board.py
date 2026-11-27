#!/usr/bin/env python3
"""生成 A4 ArUco 网格板 PDF 与板几何 JSON。

默认：DICT_4X4_50，标记 20 mm，间距 5 mm，6 列 × 4 行（板面 145 × 95 mm），与 FEATURES.md §3/§5 一致。
输出：board_A4.pdf（按 100% 打印，不要"缩放到页面"）、board.png（预览）、board.json（几何，供流水线与 meta.json 用）。
另输出 iPad 用的 board_display.html、board_ipad.json、board_ipad.svg 与 board_ipad.png。

用法：../pipeline/.venv/bin/python make_board.py [--out DIR] [--marker-mm 20] [--gap-mm 5] [--cols 6] [--rows 4]
坐标系说明见 ../pipeline/propscan/board.py。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pipeline"))
from propscan.board import board_json, grid_board_corners  # noqa: E402

A4_MM = (210.0, 297.0)


# 板外屏幕区域的颜色。2026-09-23 第一次带 iPad 板的真机试采里，灰色的桨放在中灰（128）底上分不出来，改为黑：
# 黑底与灰色桨的对比最强，也不发光。App（BoardDisplayView）与网页版都读这个值。
IPAD_BACKGROUND_RGB = (0, 0, 0)
IPAD_BACKGROUND_NOTE = ("板外的屏幕区域显示这个颜色（App 读它；缺省中灰 128）。"
                        "2026-09-23 改为黑：灰色桨在中灰底上分不出来，黑底上对比最强，也不发光")


def ipad_board(cols=7, rows=5, marker_mm=24.0, gap_mm=6.0, margin_mm=6.0, background_rgb=IPAD_BACKGROUND_RGB):
    """默认 7×5 个 24 mm 标记，含 6 mm 白边后 216×156 mm（11 英寸及以上都放得下）。
    13 英寸 iPad Pro（可显示区约 265×199 mm，CSS 1376×1032）用 --ipad-cols 8 --ipad-rows 6 --ipad-marker-mm 22：含白边 230×174 mm 即 1195×904 CSS px，48 个标记，顶部留得下预览器或浏览器的工具栏。
    background_rgb 是板外屏幕区域的颜色（0 到 255 三个整数），写进 display.background_rgb。"""
    rgb = [int(v) for v in background_rgb]
    if len(rgb) != 3 or any(v < 0 or v > 255 for v in rgb):
        raise ValueError("background_rgb 要是 0 到 255 的三个整数")
    cfg = board_json(cols, rows, marker_mm, gap_mm)
    cfg["display"] = {"margin_mm": margin_mm, "width_mm": cfg["width_mm"] + 2 * margin_mm,
                      "height_mm": cfg["height_mm"] + 2 * margin_mm,
                      "default_mm_per_css_px": 0.19242,
                      "check": "100 mm calibration line; disable browser zoom and measure with a ruler",
                      "background_rgb": rgb,
                      "background_note": IPAD_BACKGROUND_NOTE}
    return cfg


def display_svg(cfg):
    """每个标记直接由字典的 6×6 黑白格生成矢量图，不经过有损图片缩放。"""
    margin = cfg["display"]["margin_mm"]
    w, h = cfg["width_mm"] + 2 * margin, cfg["height_mm"] + 2 * margin
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dict"]))
    cell = cfg["marker_mm"] / (dictionary.markerSize + 2)
    mm = cfg["display"]["default_mm_per_css_px"]
    # 宽高按默认比例直接写成属性：不运行脚本的查看器（如 iPadOS 的文件预览）也按物理尺寸显示；脚本改比例时用 style 覆盖。
    svg = [f'<svg id="board" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w:g} {h:g}" '
           f'width="{w / mm:.1f}" height="{h / mm:.1f}" '
           'aria-label="PropScan iPad ArUco board">',
           f'<rect width="{w:g}" height="{h:g}" fill="white"/>']
    for marker in cfg["markers"]:
        bits = cv2.aruco.generateImageMarker(dictionary, marker["id"], dictionary.markerSize + 2)
        x = margin + cfg["width_mm"] / 2 + marker["corners_mm"][0][0]
        y = margin + cfg["height_mm"] / 2 - marker["corners_mm"][0][1]
        # 格子合在同一个 path 中，浏览器不会在相邻黑格之间留下抗锯齿白缝。
        paths = [f'M{x + c * cell:g},{y + r * cell:g}h{cell:g}v{cell:g}h{-cell:g}z'
                 for r, c in zip(*np.where(bits == 0))]
        svg.append(f'<path data-marker-id="{marker["id"]}" d="{" ".join(paths)}" fill="black"/>')
    svg.append('</svg>')
    return '\n'.join(svg)


def write_ipad_display(out, **ipad_kw):
    cfg = ipad_board(**ipad_kw)
    # 每个标记的黑白格位图（含最外一圈黑边）：1 白 0 黑，行从上到下、列从左到右。App 端按它画板，不必自带字典。
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dict"]))
    n = dictionary.markerSize + 2
    for marker in cfg["markers"]:
        img = cv2.aruco.generateImageMarker(dictionary, marker["id"], n)
        marker["bits"] = (img > 127).astype(int).tolist()
    cfg["bits_note"] = "bits: 1 white, 0 black; includes the outer black border; row 0 is the top of the marker"
    svg = display_svg(cfg)
    (out / "board_ipad.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "board_ipad.svg").write_text(svg, encoding="utf-8")
    ppm = 10
    image = cv2.copyMakeBorder(render_board(cfg, ppm), 60, 60, 60, 60, cv2.BORDER_CONSTANT, value=255)
    cv2.imwrite(str(out / "board_ipad.png"), image)
    html = '''<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>PropScan 标记板</title><style>
*{box-sizing:border-box}html,body{margin:0;width:100%;height:100%;overflow:hidden;background:__BG__;color:#111;font:16px system-ui}
#stage{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
#board{flex:none;display:block;shape-rendering:crispEdges}
#panel{position:fixed;top:8px;left:8px;z-index:2;max-width:calc(100vw - 16px);background:#eee;border-radius:8px;font-size:14px}
#panel summary{cursor:pointer;padding:6px 10px;font-weight:600;list-style:none}#panel summary::-webkit-details-marker{display:none}
#panel[open] summary{border-bottom:1px solid #ccc}
#controls{padding:8px 10px;max-height:60vh;overflow:auto}
input,select,button{font:inherit;margin:4px;padding:5px}input{width:120px}p{margin:5px 0;font-size:14px}
#calibration{padding:6px 10px 10px;text-align:center;background:#ddd;border-radius:0 0 8px 8px}
#ruler{height:12px;border:solid #111;border-width:0 2px 2px;margin:0 auto 4px}
.immersive #panel{display:none}#warning{color:#a00000;font-weight:600}
</style></head><body><main id="stage">__SVG__</main>
<details id="panel"><summary>设置与校准（点开；采集前收起）</summary>
<section id="controls"><strong>PropScan：iPad 标记板 __W__ × __H__ mm（含白边）</strong><br>
<label>预设 <select id="preset"><option value="0.19242">常见 iPad / Air / Pro：264 ppi、2×</option><option value="0.15583">iPad mini：326 ppi、2×</option><option value="custom">自定</option></select></label>
<label>毫米 / CSS 像素 <input id="scale" type="number" min="0.01" max="1" step="0.00001" value="0.19242"></label>
<button id="fullscreen">全屏并隐藏界面</button>
<p>横屏，浏览器缩放 100%。用尺量下方线段必须为 100 mm；不准时把输入值乘以“实测长度 / 100”。预设只是起点，以尺量为准。不会自动缩小板。</p>
<p>__N__ 个标记，单边 __M__ mm、间距 __G__ mm。桨或瓶子放中间，保留四周标记；采集中保持板不动。隐藏后双击恢复界面。浏览器不支持全屏时仍会隐藏界面。</p>
<p id="warning" role="status"></p></section>
<aside id="calibration"><div id="ruler" style="width:__RULER__px"></div>100 mm 校准线（用尺量这条线）</aside></details>
<script>
'use strict';
const scale=document.getElementById('scale'), preset=document.getElementById('preset');
const board=document.getElementById('board'), ruler=document.getElementById('ruler'), warning=document.getElementById('warning');
function update(){
 const mm=Number(scale.value);
 if(!Number.isFinite(mm)||mm<0.01||mm>1){warning.textContent='请输入 0.01 到 1 之间的毫米 / CSS 像素值。';return false;}
 board.style.width=(__W__/mm)+'px'; board.style.height=(__H__/mm)+'px'; ruler.style.width=(100/mm)+'px';
 const zoom=window.visualViewport ? window.visualViewport.scale : 1;
 const clipped=__W__/mm>window.innerWidth || __H__/mm>window.innerHeight;
 warning.textContent=clipped?'板超出当前窗口：请横屏、进入全屏。若仍超出，此设备不能完整显示这块板；不要缩小板凑屏幕。':Math.abs(zoom-1)>0.01?'浏览器正在缩放，请恢复 100% 后重新量尺。':'';
 return true;
}
scale.addEventListener('input',()=>{preset.value='custom';update();});
preset.addEventListener('change',()=>{if(preset.value!=='custom'){scale.value=preset.value;update();}});
document.getElementById('fullscreen').addEventListener('click',async()=>{
 if(!update())return;
 document.body.classList.add('immersive');
 try{if(document.documentElement.requestFullscreen)await document.documentElement.requestFullscreen();}catch(e){}
 update();
});
document.addEventListener('dblclick',()=>document.body.classList.remove('immersive'));
document.addEventListener('keydown',e=>{if(e.key==='Escape')document.body.classList.remove('immersive');});
document.addEventListener('fullscreenchange',()=>{if(!document.fullscreenElement)document.body.classList.remove('immersive');update();});
window.addEventListener('resize',update);if(window.visualViewport)window.visualViewport.addEventListener('resize',update);update();
</script></body></html>
'''.replace('__SVG__', svg)
    html = (html.replace('__W__', f"{cfg['display']['width_mm']:g}").replace('__H__', f"{cfg['display']['height_mm']:g}")
            .replace('__RULER__', f"{100 / cfg['display']['default_mm_per_css_px']:.1f}")
            .replace('__N__', str(len(cfg['markers']))).replace('__M__', f"{cfg['marker_mm']:g}").replace('__G__', f"{cfg['gap_mm']:g}")
            .replace('__BG__', 'rgb({},{},{})'.format(*cfg['display']['background_rgb'])))
    (out / "board_display.html").write_text(html, encoding="utf-8")
    print(f"写出 {out / 'board_display.html'} 与 board_ipad.json；含白边 {cfg['display']['width_mm']:g} x {cfg['display']['height_mm']:g} mm，{len(cfg['markers'])} 个标记")


def render_board(cfg, px_per_mm=10):
    """板面图像（含标记与外框），白底；返回 uint8 灰度图与板宽高 mm。"""
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg["dict"]))
    ids, corners = grid_board_corners(cfg["cols"], cfg["rows"], cfg["marker_mm"], cfg["gap_mm"])
    w_mm, h_mm = cfg["width_mm"], cfg["height_mm"]
    W, H = int(round(w_mm * px_per_mm)), int(round(h_mm * px_per_mm))
    img = np.full((H, W), 255, np.uint8)
    side = int(round(cfg["marker_mm"] * px_per_mm))
    for k, i in enumerate(ids):
        tl = corners[k][0]
        px = int(round((tl[0] + w_mm / 2) * px_per_mm))
        py = int(round((h_mm / 2 - tl[1]) * px_per_mm))
        img[py:py + side, px:px + side] = cv2.aruco.generateImageMarker(d, int(i), side, borderBits=1)
    return img


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--marker-mm", type=float, default=20.0)
    ap.add_argument("--gap-mm", type=float, default=5.0)
    ap.add_argument("--cols", type=int, default=6)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--dict", default="DICT_4X4_50")
    ap.add_argument("--ipad-cols", type=int, default=7, help="iPad 显示板的列数（13 英寸 iPad Pro 用 8）")
    ap.add_argument("--ipad-rows", type=int, default=5, help="iPad 显示板的行数（13 英寸用 6）")
    ap.add_argument("--ipad-marker-mm", type=float, default=24.0, help="iPad 显示板标记边长（13 英寸用 22）")
    ap.add_argument("--ipad-gap-mm", type=float, default=6.0)
    ap.add_argument("--ipad-background-rgb", type=int, nargs=3, default=list(IPAD_BACKGROUND_RGB), metavar=("R", "G", "B"),
                    help="iPad 显示板外屏幕区域的颜色，0 到 255；默认黑（0 0 0）")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.cols <= 0 or args.rows <= 0 or args.marker_mm <= 0 or args.gap_mm <= 0:
        ap.error("板的行列数、标记边长和间距必须为正")
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dict))
    if args.cols * args.rows > len(dictionary.bytesList):
        ap.error("标记数量超过字典容量")

    cfg = board_json(args.cols, args.rows, args.marker_mm, args.gap_mm, args.dict)
    cfg["print"] = {"paper": "A4", "scale": "100% (no fit-to-page)",
                    "check": "measure one marker edge = %.1f mm, board width = %.1f mm" % (args.marker_mm, cfg["width_mm"])}
    (out / "board.json").write_text(json.dumps(cfg, indent=2, ensure_ascii=False))

    img = render_board(cfg)
    cv2.imwrite(str(out / "board.png"), img)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(A4_MM[0] / 25.4, A4_MM[1] / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, A4_MM[0])
    ax.set_ylim(0, A4_MM[1])
    ax.set_aspect("equal")
    ax.axis("off")
    cx, cy = A4_MM[0] / 2, A4_MM[1] / 2 + 30
    w, h = cfg["width_mm"], cfg["height_mm"]
    ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
              extent=[cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2])
    # 裁切线与中心十字（板中心 = 立柱轴，贴板时对准底板中心）
    ax.add_patch(plt.Rectangle((cx - w / 2 - 3, cy - h / 2 - 3), w + 6, h + 6, fill=False, lw=0.4, ls="--"))
    for dx, dy in ((1, 0), (0, 1)):
        ax.plot([cx - 4 * dx, cx + 4 * dx], [cy - 4 * dy, cy + 4 * dy], color="0.5", lw=0.3)
    # 100 mm 校核尺
    y0 = cy - h / 2 - 20
    ax.plot([cx - 50, cx + 50], [y0, y0], color="k", lw=0.8)
    for x in (cx - 50, cx + 50):
        ax.plot([x, x], [y0 - 2, y0 + 2], color="k", lw=0.8)
    ax.text(cx, y0 - 5, "100 mm — check print scale", ha="center", va="top", fontsize=8)
    ax.text(cx, y0 - 14, f"PropScan ArUco board  {cfg['dict']}  marker {args.marker_mm:g} mm  gap {args.gap_mm:g} mm  "
            f"{args.cols}x{args.rows}  ({w:g} x {h:g} mm)", ha="center", va="top", fontsize=8)
    ax.text(cx, y0 - 22, "Print at 100%. Glue on the base plate with the cross at the column axis; "
            "+x to the right, +y to the top of this page.", ha="center", va="top", fontsize=7)
    fig.savefig(out / "board_A4.pdf", format="pdf")
    plt.close(fig)
    write_ipad_display(out, cols=args.ipad_cols, rows=args.ipad_rows, marker_mm=args.ipad_marker_mm, gap_mm=args.ipad_gap_mm,
                       background_rgb=args.ipad_background_rgb)
    print(f"写出 {out / 'board_A4.pdf'}, {out / 'board.png'}, {out / 'board.json'}；板面 {w:g} x {h:g} mm，{len(cfg['markers'])} 个标记")
    return 0


if __name__ == "__main__":
    sys.exit(main())
