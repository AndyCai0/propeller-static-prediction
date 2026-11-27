#!/bin/zsh
# 实时角度提示的回放检验：把 Core 里的 CaptureGuide.swift 与测试主程序编成一个可执行文件，用录好的真实帧回放。
# 先导出回放数据：pipeline/.venv/bin/python pipeline/tools/dump_guide_testdata.py <会话目录> --out <回放数据目录>
# 用法：app/PropScan/Core/Tests/run_guide_replay.sh <回放数据目录> [--board [--board-truth x,y,z] [--board-trace 输出.json] [--board-scan]
#        [--expect-provisional-by 秒] [--expect-settled-by 秒] [--max-centre-err-mm 毫米] [--allow-provisional] [--expect-no-board]]
# 板模式（桌面上有 iPad 标记板）要加 --board；SessionMeta.swift 一起编译，因为板模式要用 BoardSpec。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_guide_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanGuideReplay \
  "$CORE/CaptureGuide.swift" "$CORE/SessionMeta.swift" "$CORE/TorchTrigger.swift" "$HERE/GuideReplay.swift" -o "$OUT"
"$OUT" "$@"
