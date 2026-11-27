"""照常运行 reconstruct_tabletop.py（参数原样传入），另把 colour_views 每个视角的掩码存成 PNG（<out>/masks_all/<帧号>.png：
255 = 桨，0 = 不是，128 = 不知道/范围外），并记下每个视角的相机位姿与内参（<out>/masks_all/views.json）。
只在本进程里包一层 tabletop.colour_views，不改流水线文件与默认行为。"""
import json, sys
from pathlib import Path
import numpy as np, cv2
sys.path.insert(0, "app/PropScan/pipeline")
import reconstruct_tabletop as RT
TT = RT.TT
out = Path(sys.argv[sys.argv.index("--out") + 1])
md = out / "masks_all"; md.mkdir(parents=True, exist_ok=True)
_orig = TT.colour_views
REC = {}
def wrapped(session, idx, *a, **k):
    views, infos = _orig(session, idx, *a, **k)
    for v in views:
        fi = session.frames[v["k"]].index
        s = np.asarray(v["sdf"])
        img = np.where(np.isnan(s), 128, np.where(s > 0, 255, 0)).astype(np.uint8)
        cv2.imwrite(str(md / f"{fi:06d}.png"), img)
        REC[fi] = {"k": int(v["k"]), "T_cam_from_world": np.asarray(v["T"]).tolist(), "K": list(map(float, v["K"])), "size": list(v["size"])}
    json.dump(REC, open(md / "views.json", "w"))
    return views, infos
TT.colour_views = wrapped
sys.exit(RT.main(sys.argv[1:]))
