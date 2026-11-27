#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r0：UIUC `apc*` 桨 ↔ APC PE0 文件名的对应表（规则见 PREREG_G18.md §2 r0）。
产物：out_r0_mapping.json、mapping_r0.csv、log_r0.txt。只读几何表；不碰 PERFILES。"""
import csv
import html as htmlmod
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import g18lib as L

HERE = Path(__file__).resolve().parent
TOL = 0.05  # inch


def uiuc_series_headings():
    """程序核对：UIUC 四卷网页里 APC 品牌块下的系列子标题 → 其后数据链接的前缀。"""
    out = defaultdict(Counter)
    for v in (1, 2, 3, 4):
        t = (L.DATA_ROOT / f"volume-{v}" / f"propDB-volume-{v}.html").read_text(errors="ignore")
        # 只取 <a name="APC"> 之后到下一个 <a name= 之前
        m = re.search(r'<a name="APC"></a>(.*?)(?=<a name=")', t, re.S)
        if not m:
            continue
        block = m.group(1)
        cur = None
        for ln in block.splitlines():
            h = re.search(r"<font color='#047'><b>([A-Za-z0-9 ]+)</b></font>\s*$", ln)
            if h and not re.search(r"\d+\s*X\s*\d", h.group(1)):
                cur = htmlmod.unescape(h.group(1)).strip()
                continue
            for lk in re.findall(r'href="data/([a-z0-9]+)_', ln):
                if cur:
                    out[cur][lk] += 1
    return {k: dict(v) for k, v in out.items()}


def main():
    rows, props, meta = L.load_rows()
    apc = [p for p in props if p["family"].startswith("apc")]
    pe0 = L.load_pe0_all()
    log = []
    log.append(f"UIUC 静态文件 {meta['n_static_files']}，主清单 {meta['n_props']} 支，apc* 前缀 {len(apc)} 支")
    log.append("apc* 前缀分布: " + json.dumps(Counter(p["family"] for p in apc), ensure_ascii=False))
    log.append(f"PE0 文件 {len(pe0)}；型号串无法切分的 {sum(1 for r in pe0 if r['d_str'] is None)}；"
               f"表解析失败的 {sum(1 for r in pe0 if 'unparsed' in r['decode_flag'])}")
    # 跑前断言
    assert len(pe0) == 453, len(pe0)
    assert all(r["d_str"] is not None for r in pe0), [r["model"] for r in pe0 if r["d_str"] is None]
    assert all("unparsed" not in r["decode_flag"] for r in pe0)
    log.append("decode_flag 非空的 PE0: " + json.dumps(
        [(r["model"], r["decode_flag"], r["D_pe0"], r["D_decoded"], r["P_quoted_max"], r["P_decoded"])
         for r in pe0 if r["decode_flag"]], ensure_ascii=False))
    log.append("PE0 后缀分布: " + json.dumps(Counter(r["suffix"] for r in pe0).most_common(), ensure_ascii=False))
    log.append("PE0 叶数分布: " + json.dumps(Counter(r["blades"] for r in pe0), ensure_ascii=False))
    heads = uiuc_series_headings()
    log.append("UIUC 网页 APC 块系列子标题 → 数据链接前缀: " + json.dumps(heads, ensure_ascii=False))

    # 规则 3：精确后缀 → UIUC 前缀
    for r in pe0:
        r["uiuc_series"] = L.SUFFIX_TO_UIUC.get(r["suffix"].upper() if r["suffix"] else "", None)

    matched, unmatched, one_to_many, size_only = [], [], [], []
    for p in apc:
        fam, D, P = p["family"], p["diameter_in"], p["pitch_in"]
        # 预注册修订 3：尺寸匹配改用文件第 1 行型号串的标称值（D_decoded, P_decoded），不用 2×RADIUS——
        # 13 寸 E 系列文件的 RADIUS 是 6.47（D=12.94），按 2×RADIUS 会把 13x10E/13x8E/13x6.5E 全漏掉；
        # 2×RADIUS 与标称直径之差另存为 pe0_D_minus_nominal 供核对。
        same_size = [r for r in pe0 if abs(r["D_decoded"] - D) <= TOL and abs(r["P_decoded"] - P) <= TOL]
        cands = [r for r in same_size if r["uiuc_series"] == fam]
        # 预注册修订 2（r0 跑出 1 个一对多后加的平局规则）：多个候选时优先取 decode_flag 为空的
        # （即文件自己的型号串与 RADIUS / 最大 QUOTED 螺距一致的那份）；仍多于一个才记一对多。
        cands_raw = list(cands)
        if len(cands) > 1:
            clean = [r for r in cands if not r["decode_flag"]]
            if len(clean) >= 1:
                cands = clean
        info = {"prop": p["prop"], "family": fam, "series_name_uiuc": L.UIUC_SERIES_NAME[fam],
                "D_in": D, "P_in": P, "n_rows": p["n_rows"], "volumes": p["volumes"],
                "same_size_other_series": [(r["file"], r["suffix"]) for r in same_size if r["uiuc_series"] != fam]}
        if fam in ("apcff", "apc29ff"):
            info["reason"] = "系列在 APC Nomenclature Rev 6 里无代码（Free Flight）"
            unmatched.append(info)
        elif len(cands) == 1:
            r = cands[0]
            info["pe0_candidates_before_tiebreak"] = [x["file"] for x in cands_raw]
            info.update(pe0_file=r["file"], pe0_model=r["model"], pe0_suffix=r["suffix"],
                        pe0_D=r["D_pe0"], pe0_D_minus_nominal=round(r["D_pe0"] - D, 4),
                        pe0_P_quoted_max=r["P_quoted_max"], pe0_blades=r["blades"],
                        pe0_sim_date=r["sim_date"], pe0_version=r["version"], pe0_n_stations=r["n_table_rows"])
            matched.append(info)
        elif len(cands) == 0:
            if same_size:
                info["reason"] = "该系列无此尺寸；只有其它后缀/修饰符版本"
            else:
                info["reason"] = "PE0 里无此尺寸"
            unmatched.append(info)
        else:
            info["pe0_candidates"] = [r["file"] for r in cands]
            one_to_many.append(info)
    assert all(m["pe0_blades"] == 2 for m in matched), [m for m in matched if m["pe0_blades"] != 2]
    # 反向：一个 PE0 被多支 UIUC 桨匹配？
    rev = Counter(m["pe0_file"] for m in matched)
    rev_multi = {k: [m["prop"] for m in matched if m["pe0_file"] == k] for k, c in rev.items() if c > 1}

    summary = {
        "n_uiuc_apc": len(apc), "n_matched_1to1": len(matched), "n_unmatched": len(unmatched),
        "n_one_to_many": len(one_to_many), "pe0_used_by_multiple_uiuc": rev_multi,
        "matched_by_family": dict(Counter(m["family"] for m in matched)),
        "unmatched_by_family": dict(Counter(u["family"] for u in unmatched)),
        "unmatched_by_reason": dict(Counter(u["reason"] for u in unmatched)),
        "uiuc_series_headings_from_html": heads,
        "suffix_rule": L.SUFFIX_TO_UIUC, "tolerance_in": TOL,
        "pe0_suffix_counts": Counter(r["suffix"] for r in pe0).most_common(),
        "pe0_blades_counts": dict(Counter(r["blades"] for r in pe0)),
        "pe0_decode_flags": [(r["model"], r["decode_flag"]) for r in pe0 if r["decode_flag"]],
    }
    out = {"summary": summary, "matched": matched, "unmatched": unmatched, "one_to_many": one_to_many}
    (HERE / "out_r0_mapping.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, sort_keys=True))
    with open(HERE / "mapping_r0.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["prop", "family", "series_name_uiuc", "D_in", "P_in", "status", "pe0_file", "pe0_model",
                    "pe0_suffix", "pe0_D_2R", "pe0_D_minus_nominal", "pe0_P_quoted_max", "pe0_n_stations", "pe0_sim_date", "reason",
                    "same_size_other_series", "n_rows_static", "volumes"])
        for m in matched:
            w.writerow([m["prop"], m["family"], m["series_name_uiuc"], m["D_in"], m["P_in"], "matched",
                        m["pe0_file"], m["pe0_model"], m["pe0_suffix"], m["pe0_D"], m["pe0_D_minus_nominal"], m["pe0_P_quoted_max"],
                        m["pe0_n_stations"], m["pe0_sim_date"], "",
                        ";".join(f"{a}[{b}]" for a, b in m["same_size_other_series"]), m["n_rows"], "|".join(m["volumes"])])
        for u in unmatched:
            w.writerow([u["prop"], u["family"], u["series_name_uiuc"], u["D_in"], u["P_in"], "unmatched",
                        "", "", "", "", "", "", "", "", u["reason"],
                        ";".join(f"{a}[{b}]" for a, b in u["same_size_other_series"]), u["n_rows"], "|".join(u["volumes"])])
        for o in one_to_many:
            w.writerow([o["prop"], o["family"], o["series_name_uiuc"], o["D_in"], o["P_in"], "one_to_many",
                        "|".join(o["pe0_candidates"]), "", "", "", "", "", "", "", "",
                        ";".join(f"{a}[{b}]" for a, b in o["same_size_other_series"]), o["n_rows"], "|".join(o["volumes"])])
    log.append(json.dumps({k: v for k, v in summary.items() if k not in ("uiuc_series_headings_from_html",)},
                          ensure_ascii=False, indent=1))
    log.append("UNMATCHED: " + json.dumps([(u["prop"], u["reason"], u["same_size_other_series"]) for u in unmatched],
                                          ensure_ascii=False))
    log.append("ONE_TO_MANY: " + json.dumps([(o["prop"], o["pe0_candidates"]) for o in one_to_many], ensure_ascii=False))
    (HERE / "log_r0.txt").write_text("\n".join(log))
    print("\n".join(log))


if __name__ == "__main__":
    main()
