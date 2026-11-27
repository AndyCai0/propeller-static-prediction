"""board_gate_v1 两端逐帧比较（2026-11-20）：Swift（Core/Tests/run_board_gate_replay.sh 的输出）与流水线（propscan/board_gate.py）的判定。

用法：.venv/bin/python tools/compare_board_gate.py --swift swift.json --python python.json [--json 汇总.json]
python.json：frames[] 里每帧有 frame_index、ok、reason、n_markers、rms_px（notes/workflow_lab/2026-11-20_board_gate_v1/run_py_v1.py 的输出，
或 board_poses.json 的 frames，键名 rejection_reason、reprojection_rms_px 也认）。
报告：判定一致率、原因一致率、标记数相同的比例、RMS 差（逐位相同的帧数、绝对差的分位数）、不一致的帧。
"""
import argparse, json
import numpy as np


def load(path):
    d = json.load(open(path))
    out = {}
    for r in d["frames"]:
        if "error" in r:
            continue
        reason = r.get("reason", r.get("rejection_reason"))
        ok = r.get("ok", reason is None)
        rms = r.get("rms_px", r.get("reprojection_rms_px"))
        out[int(r["frame_index"])] = {"ok": bool(ok), "reason": reason, "n": r["n_markers"], "rms": rms}
    return d, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--swift", required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    ds, S = load(a.swift)
    dp, P = load(a.python)
    common = sorted(set(S) & set(P))
    n = len(common)
    same_ok = sum(S[k]["ok"] == P[k]["ok"] for k in common)
    same_reason = sum(S[k]["reason"] == P[k]["reason"] for k in common)
    same_n = sum(S[k]["n"] == P[k]["n"] for k in common)
    both = [k for k in common if S[k]["rms"] is not None and P[k]["rms"] is not None]
    d = np.array([S[k]["rms"] - P[k]["rms"] for k in both], float)
    bit = int(np.sum(d == 0))
    res = {"n_common": n, "agree_ok": same_ok, "agree_ok_frac": same_ok / max(n, 1), "agree_reason": same_reason,
           "same_n_markers": same_n, "n_rms_both": len(both), "rms_identical": bit,
           "rms_absdiff": {q: float(np.percentile(np.abs(d), p)) for q, p in (("median", 50), ("p90", 90), ("p99", 99), ("max", 100))} if len(d) else None,
           "swift_ok": sum(S[k]["ok"] for k in common), "python_ok": sum(P[k]["ok"] for k in common),
           "swift_constants": ds.get("constants"), "python_constants": dp.get("constants"),
           "disagree": [{"frame_index": k, "swift": S[k], "python": P[k]} for k in common if S[k]["ok"] != P[k]["ok"] or S[k]["reason"] != P[k]["reason"]][:50]}
    res["constants_equal"] = ds.get("constants") == dp.get("constants") if dp.get("constants") else None
    print(f"共同帧 {n}：判定一致 {same_ok}（{100 * same_ok / max(n, 1):.2f}%），原因一致 {same_reason}，标记数相同 {same_n}；"
          f"两端都有 RMS 的 {len(both)} 帧里逐位相同 {bit}" + (f"，|差| 中位 {res['rms_absdiff']['median']:.2e}、最大 {res['rms_absdiff']['max']:.2e} px" if len(d) else ""))
    print(f"合格：Swift {res['swift_ok']}、Python {res['python_ok']}；常数相同：{res['constants_equal']}")
    if a.json:
        json.dump(res, open(a.json, "w"), ensure_ascii=False, indent=1)
    return 0 if same_ok == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
