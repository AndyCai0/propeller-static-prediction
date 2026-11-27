#!/bin/zsh
# 叶素动量 Swift 版（Core/Sources/Perf/BEMT.swift）与 Python 第二版 bemt_v2.py 的一致性检验。
# 用 swiftc 把 BEMT.swift、ReferenceFiles.swift（读 PE0）与 BEMTCheck.swift 编成一个可执行文件，
# 再由 bemt_check.py 把同一份输入分别交给两边，比较 CT、CQ（判定线 1e-4）。
# 用法：app/PropScan/Core/Tests/run_bemt_check.sh [--out 结果.txt] [--sessions 会话根目录] [--datasets notes/datasets]
# Python 要有 numpy：默认用流水线的 .venv（工作区副本里没有时用主仓库那份），可用环境变量 PY 指定。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
BIN="${TMPDIR:-/tmp}/propscan_bemt_check"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ -z "$PY" ]]; then
  PY="$HERE/../../pipeline/.venv/bin/python"
  [[ -x "$PY" ]] || PY="$HOME/Desktop/Study/2026S2C/AERO2711/app/PropScan/pipeline/.venv/bin/python"
fi
xcrun swiftc -O -parse-as-library -module-name PropScanBEMTCheck \
  "$CORE/Perf/BEMT.swift" "$CORE/Live/ReferenceFiles.swift" "$HERE/BEMTCheck.swift" -o "$BIN"
"$PY" "$HERE/bemt_check.py" --swift-bin "$BIN" "$@"
