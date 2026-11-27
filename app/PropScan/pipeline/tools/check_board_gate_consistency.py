"""板位姿判定两端常数一致性检查（2026-11-20）。

读 Swift 源码 Core/Sources/SessionMeta.swift 里的 BoardGateSpec.v1（Swift 端常数的唯一出处，BoardGate.swift 与 GuideLogic 都引用它），
与流水线 propscan/board_gate.py 的 constants() 逐项比较；另查 BoardGate.swift 确实引用 BoardGateSpec.v1、没有另写数值。
不需要编译，几毫秒完成。一致返回 0，不一致返回 1 并列出差别。
用法：.venv/bin/python tools/check_board_gate_consistency.py
"""
import re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from propscan import board_gate as BG  # noqa: E402

CORE = HERE.parent.parent / "Core" / "Sources"


def swift_constants():
    src = (CORE / "SessionMeta.swift").read_text()
    m = re.search(r"static let v1 = BoardGateSpec\((.*?)\)\n", src, re.S)
    if not m:
        raise SystemExit("SessionMeta.swift 里找不到 BoardGateSpec.v1")
    out = {}
    for k, v in re.findall(r"(\w+):\s*(\"[^\"]*\"|[-0-9.]+)", m.group(1)):
        out[k] = v.strip('"') if v.startswith('"') else (float(v) if "." in v else int(v))
    return out


def main():
    sw = swift_constants()
    py = BG.constants()
    bad = {k: (sw.get(k), py.get(k)) for k in sorted(set(sw) | set(py)) if sw.get(k) != py.get(k)}
    gate_src = (CORE / "Board" / "BoardGate.swift").read_text()
    if "BoardGateSpec.v1" not in gate_src:
        bad["BoardGate.swift"] = ("不引用 BoardGateSpec.v1", "")
    guide_src = (CORE / "CaptureGuide.swift").read_text()
    for name in ("boardGateName", "boardGateMinMarkers", "boardGateMaxRmsPx"):
        if not re.search(rf"static var {name}: \w+ {{ BoardGateSpec\.v1\.", guide_src):
            bad[f"CaptureGuide.swift {name}"] = ("不引用 BoardGateSpec.v1", "")
    if bad:
        print("两端板位姿判定常数不一致（Swift, Python）：")
        for k, v in bad.items():
            print(f"  {k}: {v[0]!r} / {v[1]!r}")
        return 1
    print(f"两端板位姿判定常数一致：{py}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
