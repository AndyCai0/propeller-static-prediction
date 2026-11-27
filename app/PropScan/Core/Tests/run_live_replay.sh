#!/bin/zsh
# "假手机"：把已录好的会话按实时采集的协议和速率发给正在运行的 PropScanMac。先打开 PropScanMac。
# 用法：app/PropScan/Core/Tests/run_live_replay.sh <会话目录> [载入帧数=60] [发送帧率=30] [总共发送帧数] [hevc|raw，默认 hevc] [zdepth|rawdepth，默认 zdepth] [本地 .mov 路径]
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_live_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanLiveReplay \
  "$CORE/SessionMeta.swift" "$CORE/FrameHeader.swift" "$CORE/StreamCodec.swift" "$CORE/SessionTransfer.swift" "$CORE/LiveVideoCodec.swift" "$CORE/CaptureGuide.swift" "$CORE/FramePayload.swift" "$CORE/SharedVideoEncode.swift" \
  "$HERE/LiveReplaySender.swift" -o "$OUT"
"$OUT" "$@"
