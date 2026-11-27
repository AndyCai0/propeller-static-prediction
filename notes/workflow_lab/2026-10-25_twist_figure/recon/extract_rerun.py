"""2026-10-25：汇总重算结果。每份会话打印倾斜估计（meta.prop_tilt）、对 UIUC / PE0 的汇总，以及逐站两叶各自的桨叶角与 UIUC 之差。
用途：判断两叶平均的桨叶角偏差是不是整桨倾斜造成的——绕展向倾斜 α 使 β_A − β_B = −2sα，两叶平均抵消；若两叶同号偏低，不是倾斜。"""
import json, sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
names = sys.argv[1:] or ["11x5_front_210107", "11x5_back_210941", "11x9_1004_180946", "11x9_1010_003416", "11x9_1004_tiltboth"]
BAND = (0.35, 0.85)
summary = {}
for n in names:
    f = D / f"{n}_compare.json"
    if not f.exists():
        print(f"==== {n}: 没有 {f.name}"); continue
    d = json.load(open(f)); m = d["meta"]; t = m.get("prop_tilt", {}); est = t.get("estimate", {})
    print(f"==== {n}")
    print(f"  倾斜估计：绕弦向 {est.get('about_chord_deg')}  绕展向(角差之半中位) {est.get('about_span_deg_median')}  拟合 α {(est.get('about_span_fit') or {}).get('alpha_deg')}  原点偏 δ mm {(est.get('about_span_fit') or {}).get('delta_mm')}  应用 {t.get('applied_deg')}")
    if t.get("after"): print(f"  转正后再估计：绕弦向 {t['after'].get('about_chord_deg')}  绕展向 {t['after'].get('about_span_deg_median')}")
    s = d["summary"]
    for k in ("vs_uiuc", "vs_pe0"):
        v = s.get(k, {})
        print(f"  {k}: β 中位 {v.get('beta_median_abs_diff_deg')}  最大 {v.get('beta_max_abs_diff_deg')}  c/R 中位 {v.get('cR_median_abs_relerr')}  站 {v.get('n_stations')}")
    q = s.get("ab_quality", {}); print(f"  可信 {q.get('n_reliable_stations')}/{q.get('n_stations')}  不可信 {q.get('unreliable_r_R')}  R_measured {m.get('R_measured_mm')}  帧 {m.get('n_frames_fused', m.get('n_frames'))}")
    print("  r/R    β_A    β_B   A−B   平均  UIUC  平均−UIUC  A−UIUC  B−UIUC  可信")
    dA, dB, dM = [], [], []
    for st in d["stations"]:
        r = st["r_R"]; a, b, u = st.get("beta_A_sil"), st.get("beta_B_sil"), st.get("beta_uiuc")
        mean = st.get("beta_recon")
        g = lambda v: "   nan" if v is None else f"{v:6.2f}"
        ok = BAND[0] - 1e-6 <= r <= BAND[1] + 1e-6
        if ok and None not in (a, b, u, mean):
            dA.append(a - u); dB.append(b - u); dM.append(mean - u)
        print(f"  {r:.2f} {g(a)} {g(b)} {g(None if None in (a,b) else a-b)} {g(mean)} {g(u)} {g(None if None in (mean,u) else mean-u)} {g(None if None in (a,u) else a-u)} {g(None if None in (b,u) else b-u)}  {'可信' if st.get('ab_reliable') else '-'}{' *' if ok else ''}")
    if dM:
        print(f"  带内：平均−UIUC 中位 {np.median(dM):+.2f}（绝对值中位 {np.median(np.abs(dM)):.2f}）  A−UIUC 中位 {np.median(dA):+.2f}  B−UIUC 中位 {np.median(dB):+.2f}  同号站数 {sum(1 for x,y in zip(dA,dB) if x*y>0)}/{len(dA)}")
    summary[n] = {"tilt": est, "applied": t.get("applied_deg"), "band_mean_minus_uiuc_median": float(np.median(dM)) if dM else None,
                  "band_A_minus_uiuc_median": float(np.median(dA)) if dA else None, "band_B_minus_uiuc_median": float(np.median(dB)) if dB else None,
                  "vs_uiuc": s.get("vs_uiuc"), "vs_pe0": s.get("vs_pe0"), "reliable": q.get("n_reliable_stations")}
json.dump(summary, open(D / "rerun_summary.json", "w"), ensure_ascii=False, indent=1)
