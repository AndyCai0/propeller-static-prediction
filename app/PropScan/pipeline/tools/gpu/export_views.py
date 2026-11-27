#!/usr/bin/env python3
"""导出 GPU 取样核对用的视角数据（2026-09-24，只供试验）。

用逐帧增量原型（tools/incremental_reconstruct.py）的 CPU 路径跑一次输出，在重解步骤 5、6 开始前把各视角存下来：
- 缓存条目：范围外接矩形（rect）、按位压缩的掩码（切支撑物圆柱之前）与"不知道"区域、had_sup、info；
- 这一帧的内参 K、位姿 T_cam_from_world（mm）、左上角对齐时的数组尺寸；
- CPU 路径 build_view 给出的带符号距离图（只存 rect 里的部分；rect 外全是 NaN，另行核对）；
- 全局几何：T_tw2、支撑物、R_cov、z_mid、粗外形范围、原型参数。
视角数由 --max-frames 定（默认 20）。其余参数与原型相同，原样传给它；会话目录只读。

用法：
  export_views.py <session_dir> --out <dir> --prop-model APC 11x5 Sport [--max-frames 20]
输出：<dir>/export/views.npz、<dir>/export/geometry.json；原型自己的输出照常写在 <dir>。

--replay（2026-09-25 加，第二阶段第一批 Swift 重解的回放数据；不加时行为与原来相同）：
- 不再往 views.npz 里存整张距离图（120 个视角约 2 GB），改为每个视角 rect 里距离图的 SHA-256（NaN 统一成 0x7fc00000 再算）；
  前 --sdf-keep 个视角（默认 3）另存 float32 原始字节 sdf_<n>.f32，供出错时逐像素查；
- 另写 <dir>/export/replay/：bits.bin（各视角掩码与"不知道"位图依次拼接）、regions.bin（支撑物区域的 Region.pack，int32）、
  replay.json（视角、全局几何、参照表；float64 同时给十六进制位模式，Swift 端按位读回）；
- 在 Python 这一次重解里记下各步的输入与输出（trace.json、trace.bin）：两次筛选留下的视角、粗外形的点、桨坐标系、
  叶尖、支撑物区域置 NaN 与圆柱挪位后各视角距离图的 SHA-256、每次截面雕刻（输入与输出场）、每次取外包轮廓、
  每次逐帧边界线求点（输入与输出）、各站位结果。Swift 端用它逐项核对。
只加记录，不改原型的任何计算。
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # tools/：incremental_reconstruct
sys.path.insert(0, str(HERE.parent.parent))    # pipeline/：propscan
import incremental_reconstruct as IR  # noqa: E402

_orig_solve = IR.Incremental.solve_5_to_8


def _dump(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support):
    d = self.out / "export"
    d.mkdir(parents=True, exist_ok=True)
    arrs, meta = {}, []
    for n, v in enumerate(views):
        e = self.view_cache[v["k"]]
        X0, Y0, W, H = e["rect"]
        fr = self.live.frames[v["k"]]
        sdf = v["sdf"]
        # rect 以外（左上两条带）应当全是 NaN：左上角对齐时那部分是"不知道"
        outside_finite = int(np.isfinite(sdf).sum() - np.isfinite(sdf[Y0:Y0 + H, X0:X0 + W]).sum())
        arrs[f"mask_{n}"] = e["mask"]
        arrs[f"unk_{n}"] = e["unk"]
        arrs[f"sdf_{n}"] = np.ascontiguousarray(sdf[Y0:Y0 + H, X0:X0 + W])
        if "support_bits" in v:
            arrs[f"supbits_{n}"] = v["support_bits"]
        meta.append({"n": n, "k": int(v["k"]), "index": int(fr.index), "rect": [int(x) for x in e["rect"]],
                     "size": [int(x) for x in v["size"]], "K": [float(x) for x in v["K"]], "T": np.asarray(v["T"]).tolist(),
                     "had_sup": bool(e["had_sup"]), "has_support_bits": "support_bits" in v,
                     "info": json.loads(json.dumps(v["info"], default=IR.jdefault)),
                     "outside_rect_finite": outside_finite})
    np.savez(d / "views.npz", **arrs)
    a = self.args
    geo = {"T_tw2": np.asarray(T_tw2).tolist(), "R_cov": float(R_cov), "z_mid": float(z_mid), "half_len": float(half_len),
           "half_wid": float(half_wid), "h_hull": float(h_hull), "support": copy.deepcopy(support), "R_nom": self.R_nom,
           "crop": a.crop, "sil_step_mm": a.sil_step_mm, "sil_outlier_frac": a.sil_outlier_frac, "sil_tol_px": a.sil_tol_px,
           "measured_radius": a.measured_radius, "session": str(a.session_dir), "views": meta}
    (d / "geometry.json").write_text(json.dumps(geo, ensure_ascii=False, indent=1, default=IR.jdefault))
    self.log(f"  导出 {len(views)} 个视角到 {d}")


def solve_and_dump(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec):
    _dump(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support)
    return _orig_solve(self, views, T_tw2, R_cov, z_mid, half_len, half_wid, h_hull, support, lg, rec)


IR.Incremental.solve_5_to_8 = solve_and_dump
RP_STATE = {"sdf_keep": 3, "orig_solve": _orig_solve}   # --replay 的设置；export_replay.install 换掉 solve_5_to_8（不写 views.npz）

if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--replay" in argv:
        argv.remove("--replay")
        if "--sdf-keep" in argv:
            i = argv.index("--sdf-keep")
            RP_STATE["sdf_keep"] = int(argv[i + 1])
            del argv[i:i + 2]
        import export_replay as XR  # noqa: E402  同目录
        XR.install(IR, RP_STATE)
    if "--max-frames" not in argv:
        argv += ["--max-frames", "20"]
    # 只要最后一次输出：每隔很长时间输出一次，不做严格收尾
    argv += ["--every-sec", "100000", "--no-strict"]
    sys.exit(IR.main(argv))
