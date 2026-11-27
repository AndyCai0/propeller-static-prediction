"""样本内诊断：以 v2_4p 的标定参数为基础，只改 CDmax，或逐项关掉修正，看目标函数（标定用的 456 行）。输出 cdmax_profile.txt。"""
import json
from pathlib import Path

from calibrate import FIT_ROWS_PER_PROP, FULL, SOLVE_KW_FIT, Data, Polar2, load_apc

HERE = Path(__file__).resolve().parent
d = Data(load_apc(), FIT_ROWS_PER_PROP)
p = Polar2().with_(**json.loads((HERE / "calib_v2_4p.json").read_text())["full_fit"]["params"])
lines = [f"CDmax {cd:.1f}  J {d.objective(p.with_(CDmax=cd), FULL, **SOLVE_KW_FIT):.5f}" for cd in (1.2, 2.0, 2.5, 3.0, 4.0, 6.0)]
for name, opt in (("FULL", FULL), ("no snel", FULL.with_(stall_delay=False)), ("no viterna", FULL.with_(viterna=False)),
                  ("no re_clmax", FULL.with_(re_clmax=False)), ("snel r<=0.85", FULL.with_(delay_rmax=0.85))):
    lines.append(f"{name} J {d.objective(p, opt, **SOLVE_KW_FIT):.5f}")
(HERE / "cdmax_profile.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
