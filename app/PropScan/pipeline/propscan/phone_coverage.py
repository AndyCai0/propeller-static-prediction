"""手机端覆盖统计文件（coverage.json）的查找（2026-10-10 加）。

Mac 端实时接收写的会话文件夹（名字以 _2 结尾）里没有手机端的 coverage.json，只有 Mac 端按收到的帧自己算的
coverage_mac.json（两者只差几帧，没有 torch 一节）；手机端自己的 coverage.json 在从手机拷过来的同名文件夹（没有 _2）里。
10-10 00:22 的会话因为只找 coverage.json，流水线没读到手机量的桨高，按掩码定高选到 38 mm（实际约 98 mm），全部站位不可信；
闪光灯检查也因此没有桨的位置、32 格一格都没算。
查找顺序：会话文件夹里的 coverage.json → 同名手机文件夹（去掉 _2）里的 coverage.json → 会话文件夹里的 coverage_mac.json。
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def find_phone_coverage(session_dir) -> Path | None:
    d = Path(session_dir)
    cands = [d / "coverage.json"]
    m = re.match(r"^(.*)_(\d+)$", d.name)
    if m:
        cands.append(d.parent / m.group(1) / "coverage.json")
    cands.append(d / "coverage_mac.json")
    for p in cands:
        if p.exists():
            return p
    return None


def load_phone_coverage(session_dir, log=None) -> dict:
    """读到的覆盖统计（dict）；没有时为空 dict。log 给出时说明读的是哪个文件。"""
    p = find_phone_coverage(session_dir)
    if p is None:
        return {}
    try:
        d = json.loads(p.read_text())
    except Exception as e:                       # 读不了就当没有
        if log:
            log(f"  手机端的覆盖统计 {p.name} 读不了：{e}")
        return {}
    if log and p.name != "coverage.json" or (log and p.parent != Path(session_dir)):
        log(f"  手机端的覆盖统计读的是 {p.parent.name}/{p.name}" + ("（Mac 端按收到的帧算的，与手机的只差几帧）" if p.name == "coverage_mac.json" else ""))
    return d
