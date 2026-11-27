"""相邻步骤与几对关键配置之间的差：按桨配对自助法（2,000 次，种子 2026），给误差中位之差的 95% 区间。输出 paired_boot.json。"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load(s, kind, pre="props"):
    r = list(csv.DictReader(open(HERE / f"{pre}_{s}_{kind}.csv")))
    return [x["prop"] for x in r], {k: np.array([float(x[k]) for x in r]) for k in ("CT_MAPE", "CQ_MAPE")}


PAIRS = [("S0", "S1", "uncal"), ("S1", "S2", "uncal"), ("S2", "S3", "uncal"), ("S3", "S4", "uncal"), ("S4", "S5", "uncal"),
         ("S2", "S4", "uncal"), ("S0", "S5", "uncal"),
         ("S0", "S1", "cal"), ("S1", "S2", "cal"), ("S2", "S3", "cal"), ("S3", "S4", "cal"), ("S4", "S5", "cal"), ("S5", "S6", "cal"),
         ("S2", "S4", "cal"), ("S0", "S5", "cal"), ("S0", "S6", "cal"), ("S2", "S5", "cal")]
rng = np.random.default_rng(2026)
out = {}
for blk, pre, pairs in (("apc76", "props", PAIRS), ("uiuc117", "props117", [p for p in PAIRS if p[2] == "uncal"])):
    n = None
    for a, b, kind in pairs:
        na, A = load(a, kind, pre); nb, B = load(b, kind, pre)
        assert na == nb
        n = len(na); idx = rng.integers(0, n, size=(2000, n))
        rec = {}
        for k in ("CT_MAPE", "CQ_MAPE"):
            d = np.median(B[k]) - np.median(A[k])
            bs = np.median(B[k][idx], axis=1) - np.median(A[k][idx], axis=1)
            rec[k[:2]] = dict(diff=float(d), ci95=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                              n_better=int((B[k] < A[k]).sum()), n=n)
        out[f"{blk}:{a}->{b}:{kind}"] = rec
        print(f"{blk} {a}->{b} {kind}: " + "；".join(f"{t} {100*v['diff']:+.1f}（{100*v['ci95'][0]:+.1f} 到 {100*v['ci95'][1]:+.1f}），变好 {v['n_better']}/{n}" for t, v in rec.items()))
(HERE / "paired_boot.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
