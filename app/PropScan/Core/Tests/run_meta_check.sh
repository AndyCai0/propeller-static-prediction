#!/bin/zsh
# meta.json 的 pose_source 与 board.margin_mm / board.name 编解码自测。
# 用法：app/PropScan/Core/Tests/run_meta_check.sh [写出样本 meta.json 的目录]
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_meta_check"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanMetaCheck \
  "$CORE/SessionMeta.swift" "$CORE/FrameHeader.swift" \
  "$HERE/MetaPoseSource.swift" -o "$OUT"
"$OUT" "$@"
