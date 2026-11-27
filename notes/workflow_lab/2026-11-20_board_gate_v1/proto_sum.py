import json, sys, numpy as np
d = json.load(open(sys.argv[1])); R = d["rows"]
thr = 4.0
def ok(n, rms): return n is not None and n >= 4 and rms is not None and rms <= thr
pipe = np.array([r["pipe_reason"] is None for r in R])
print("n", len(R), "pipeline accepted", pipe.sum())
for k in ["ref", "ref22", "f4_none_w5", "f4_sub3_w5", "f4_sub3_w0", "f2_none_w5", "f2_sub3_w5"]:
    nk = "ref_n" if k == "ref22" else k + "_n"
    if nk not in R[0]: continue
    rms = np.array([r.get(k + "_rms") if r.get(k + "_rms") is not None else np.nan for r in R], float)
    n = np.array([r[nk] for r in R])
    acc = np.array([ok(r[nk], r.get(k + "_rms")) for r in R])
    pr = np.array([r["pipe_rms"] if r["pipe_rms"] is not None else np.nan for r in R], float)
    both = np.isfinite(rms) & np.isfinite(pr)
    dn = n - np.array([r["pipe_n"] for r in R])
    print(f"{k:12s} acc {acc.sum():4d} agree_with_pipe {np.mean(acc == pipe):.3f}  med rms {np.nanmedian(rms):.3f}  "
          f"drms med {np.median(rms[both]-pr[both]):+.3f} p90|d| {np.percentile(np.abs(rms[both]-pr[both]),90):.3f}  "
          f"dn med {np.median(dn):+.0f} mean {dn.mean():+.2f} min {dn.min()}  n<4 {np.sum(n<4)}")
