#!/bin/zsh
# 本机集成检查：真实视频/文件收尾，以及生产 JPEG 发送端的 TCP 回环。
# iOS 的运动服务在 macOS 不可用；只替换其构造器为无硬件测试适配器，不替换视频、文件或 finish 实现。
set -euo pipefail
HERE="${0:A:h}"
APP="${HERE:h:h}"
CORE="$APP/Core/Sources"
CHECK_DIR=$(mktemp -d /tmp/propscan-finish-integration.XXXXXX)
trap 'rm -rf "$CHECK_DIR"' EXIT
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
python3 - "$APP/iOS/Sources/Recording/RawRecorder.swift" "$CHECK_DIR/RawRecorder.swift" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
assert source.count('CMMotionManager()') == 1
Path(sys.argv[2]).write_text(source.replace('CMMotionManager()', 'TestMotionManager()'))
PY
xcrun swiftc -O -parse-as-library "$CHECK_DIR/RawRecorder.swift" "$HERE/CaptureFinish/RawFinishCheck.swift" -o "$CHECK_DIR/raw"
"$CHECK_DIR/raw"
xcrun swiftc -O -emit-library -emit-module -module-name PropScanCore \
  "$CORE/SessionMeta.swift" "$CORE/FrameHeader.swift" "$CORE/StreamCodec.swift" \
  "$CORE/SessionTransfer.swift" "$CORE/CaptureFinishPipeline.swift" \
  -o "$CHECK_DIR/libPropScanCore.dylib" -emit-module-path "$CHECK_DIR/PropScanCore.swiftmodule"
xcrun swiftc -O -parse-as-library -I "$CHECK_DIR" -L "$CHECK_DIR" -lPropScanCore \
  -Xlinker -rpath -Xlinker "$CHECK_DIR" "$APP/iOS/Sources/Streaming/StreamClient.swift" \
  "$HERE/CaptureFinish/StreamFinishCheck.swift" -o "$CHECK_DIR/stream"
"$CHECK_DIR/stream"
