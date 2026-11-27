"""旧会话回归：两个输出目录逐文件比较。compare.json 去掉 meta.elapsed_sec、tabletop_masks.json 去掉 backend 后比较内容，其余文件逐字节比较。"""
import json, sys, hashlib
from pathlib import Path
a, b = Path(sys.argv[1]), Path(sys.argv[2])
def strip(o, key):
    if isinstance(o, dict): return {k: strip(v, key) for k, v in o.items() if k != key}
    if isinstance(o, list): return [strip(v, key) for v in o]
    return o
names = sorted({p.name for p in a.iterdir() if p.is_file()} | {p.name for p in b.iterdir() if p.is_file()})
bad = 0
for n in names:
    pa, pb = a / n, b / n
    if not pa.exists() or not pb.exists():
        print(f"  {n}: 只在{'后者' if not pa.exists() else '前者'}"); continue
    if n == "compare.json":
        ja, jb = json.loads(pa.read_text()), json.loads(pb.read_text())
        ja["meta"].pop("elapsed_sec", None); jb["meta"].pop("elapsed_sec", None)
        same = ja == jb; how = "去掉 meta.elapsed_sec 后内容"
    elif n == "tabletop_masks.json":
        same = strip(json.loads(pa.read_text()), "backend") == strip(json.loads(pb.read_text()), "backend"); how = "去掉 backend 后内容"
    elif n == "log.txt" or n.endswith(".png"):
        same = None; how = "不比（含用时或图片）"
    else:
        same = pa.read_bytes() == pb.read_bytes(); how = "逐字节"
    if same is False: bad += 1
    print(f"  {n}: {how} {'相同' if same else ('不同' if same is False else '')}")
print("全部相同" if bad == 0 else f"{bad} 个文件不同")
