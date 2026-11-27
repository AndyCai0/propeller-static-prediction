"""自检：calib_t.py 在上一轮主配置上的重算（calib_t_prev_split50.json）与上一轮 calib_tab_split50.json 逐项比较。
比较的项：不标定、76 支一起标定（参数、目标函数、函数计算次数、样本内汇总、偏差结构）、5 折（参数、目标函数、次数、留出名单）、
留出集汇总、留出集偏差结构；以及两个 _props.csv 的数值列。浮点数要求完全相同。输出 selfcheck_calib.json。"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
new = json.loads((HERE / "calib_t_prev_split50.json").read_text())
old = json.loads((HERE.parent / "polars_diam_bias" / "calib_tab_split50.json").read_text())
diffs = []


def cmp(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append((path + "/" + k, "缺项")); continue
            cmp(a[k], b[k], path + "/" + k)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append((path, "长度不同")); return
        for i, (x, y) in enumerate(zip(a, b)):
            cmp(x, y, f"{path}[{i}]")
    elif a != b:
        diffs.append((path, f"{a!r} ≠ {b!r}"))


keys = ["uncalibrated", "full_fit", "folds", "cv_held_out", "held_out_structure"]
for k in keys:
    cmp(new[k], old[k], k)
ro = list(csv.DictReader(open(HERE.parent / "polars_diam_bias" / "calib_tab_split50_props.csv")))
rn = list(csv.DictReader(open(HERE / "calib_t_prev_split50_props.csv")))
csv_diff = sum(1 for a, b in zip(ro, rn) for k in a if a[k] != b[k]) + abs(len(ro) - len(rn))
out = dict(compared_keys=keys, n_differences=len(diffs), differences=diffs[:50], props_csv_cells_different=csv_diff,
           params_new=new["full_fit"]["params"], params_old=old["full_fit"]["params"],
           ct_median_new=new["cv_held_out"]["CT"]["median"], ct_median_old=old["cv_held_out"]["CT"]["median"])
(HERE / "selfcheck_calib.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
print(json.dumps(out, indent=1, ensure_ascii=False))
