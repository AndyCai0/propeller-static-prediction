# board_gate_v1：手机与流水线统一板位姿判定（2026-11-20）

起因：Andy 要求“照片不可用应在手机端剔除，到最后应用，标准完全一样”，补拍前做。实现后审了代码、重算核对。

规则、常数与依据写在 `app/PropScan/pipeline/propscan/board_gate.py` 开头和 `app/PropScan/README.md` §2.4。

## 核对结果（重算）

| 项目 | 结果 |
|---|---|
| 两端常数 | `tools/check_board_gate_consistency.py` 一致 |
| 两端逐帧判定（9-23 21:01 / 21:09、10-04、10-10 00:34，共 14455 帧） | 判定、原因、标记数全部一致，RMS 差最大 9e-13 px |
| 旧会话回归（9-23 21:01 默认参数，对 r0_base） | sections.csv、sections_contours.json、sections_pass1.csv、board_poses.json、alignment.json、board_plane_check.json 逐字节相同 |
| Swift 不需要数据的检查 | 121 项通过 |

## 文件

- `cmp_*.json`：两端逐帧比较汇总；`input_source*.json`：视频帧与 JPEG 输入差别。
- 脚本：`run_py_v1.py`、`compare_regress.py`、`input_source.py` 等。
- 不进 git（可重新生成）：逐帧判定 `py_v1_*.json`、`swift_v1_*.json`，重建输出 `regress_s0923a/`、`v1_s0923a/`，回放 `replay/`，日志。
