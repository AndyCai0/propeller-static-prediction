#!/bin/zsh
# 流帧格式往返自测：用 swiftc 把 Core 里只依赖 Foundation 的三个文件与测试主程序编成一个可执行文件并运行。
# 用法：app/PropScan/Core/Tests/run_roundtrip.sh
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_roundtrip"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanRoundTrip \
  "$CORE/SessionMeta.swift" "$CORE/FrameHeader.swift" "$CORE/StreamCodec.swift" \
  "$HERE/StreamRoundTrip.swift" -o "$OUT"
"$OUT"
