"""读取 ENOLA MS1101.obj 的顶点与三角面（只读），缓存为 npz 放在会话临时目录，避免重复解析 75 MB 文本。"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

OBJ = Path(__file__).resolve().parents[4] / "notes/datasets/ENOLA/extracted/BBDD/T-Motor/MS1101/geometry/MS1101.obj"
CACHE = Path(os.environ.get("MS1101_CACHE", "<scratch>/"
                                              "58308223-a9a3-49a1-8922-708f15f724a3/scratchpad/ms1101_obj.npz"))


def load():
    if CACHE.exists():
        d = np.load(CACHE)
        return d["V"], d["F"]
    V, F = [], []
    with open(OBJ, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                V.append(line.split()[1:4])
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) for t in line.split()[1:]]
                if len(idx) == 3:
                    F.append(idx)
                else:  # 多边形拆成扇形三角
                    for k in range(1, len(idx) - 1):
                        F.append([idx[0], idx[k], idx[k + 1]])
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64) - 1
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, V=V, F=F)
    return V, F


if __name__ == "__main__":
    V, F = load()
    print("顶点", V.shape, "三角面", F.shape)
    print("最小", V.min(0), "最大", V.max(0), "均值", V.mean(0))
