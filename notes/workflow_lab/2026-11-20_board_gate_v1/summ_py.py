"""py_v1_*.json 汇总：v1 与旧规则（流水线原来的自适应规则）逐帧比较、原因分布、RMS 分布。"""
import json, sys, collections
import numpy as np
for p in sys.argv[1:]:
    d = json.load(open(p)); F = d["frames"]; n = len(F)
    ok = np.array([f["ok"] for f in F]); lok = np.array([f["legacy_ok"] for f in F])
    rs = collections.Counter(f["reason"] for f in F if not f["ok"])
    lrs = collections.Counter(f["legacy_reason"] for f in F if not f["legacy_ok"])
    rms = np.array([f["rms_px"] for f in F if f["rms_px"] is not None])
    both = [(f["rms_px"], f["legacy_rms"]) for f in F if f["rms_px"] is not None and f["legacy_rms"] is not None]
    dr = np.array([a - b for a, b in both])
    print(f"{p.split('/')[-1]}: n {n}  v1 拒 {n-ok.sum()} ({100*(1-ok.mean()):.1f}%)  旧规则拒 {n-lok.sum()} ({100*(1-lok.mean()):.1f}%)  "
          f"逐帧一致 {100*np.mean(ok==lok):.1f}%  v1拒旧收 {np.sum(~ok&lok)}  v1收旧拒 {np.sum(ok&~lok)}")
    print(f"   v1 原因 {dict(rs)}  旧 {dict(lrs)}  旧门槛 {d['legacy_max_rms_px']:.2f} 旧偏差 {d['legacy_inset_mm']:.3f}")
    print(f"   v1 RMS 中位 {np.median(rms):.2f}  v1-旧 RMS 差 中位 {np.median(dr):+.3f} |差|90% {np.percentile(np.abs(dr),90):.3f}")
