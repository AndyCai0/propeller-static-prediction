#!/bin/zsh
# 会话文件传输的回环自测：把 Core 里的 SessionTransfer.swift 与测试主程序编成一个可执行文件，在本机收发。
# 用法：app/PropScan/Core/Tests/run_transfer_loopback.sh [大文件的 MB 数，默认 1024]
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_transfer_loopback"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanTransferLoopback \
  "$CORE/SessionMeta.swift" "$CORE/FrameHeader.swift" "$CORE/StreamCodec.swift" \
  "$CORE/SessionTransfer.swift" "$HERE/TransferLoopback.swift" -o "$OUT"
"$OUT" "$@"
