#!/bin/zsh
# board_gate_v1 的逐帧回放（2026-11-20）：手机与 Mac 端的 Swift 实现（Core/Sources/Board/BoardGate.swift）在保存的帧上逐帧判定。
# 先准备 OpenCV 静态库：app/PropScan/tools/build_opencv.sh（产物在 app/PropScan/vendor/，含回放用的 imgcodecs）。
# 用法：app/PropScan/Core/Tests/run_board_gate_replay.sh <会话目录> --out <输出.json> [--frames <帧号清单 JSON>] [--threads N] [--limit 帧数]
# 与流水线比较：pipeline/.venv/bin/python pipeline/tools/compare_board_gate.py --swift <输出.json> --python <流水线逐帧 JSON>
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
BIN="${TMPDIR:-/tmp}/propscan_board_gate_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
mkdir -p "$BIN.d"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -c "$CORE/Board/PSOpenCV.mm" -o "$BIN.d/PSOpenCV.o"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -I"$REPLAY_LIB/include" \
  -c "$HERE/PSOpenCVReplay.mm" -o "$BIN.d/PSOpenCVReplay.o"
xcrun swiftc -O -parse-as-library -module-name PropScanBoardGateReplay -import-objc-header "$HERE/PSOpenCVReplay.h" \
  "$CORE/Recon/ReconMath.swift" "$CORE/Board/BoardPose.swift" "$CORE/Board/BoardGate.swift" \
  "$CORE/CaptureGuide.swift" "$CORE/SessionMeta.swift" "$CORE/TorchTrigger.swift" "$HERE/BoardGateReplay.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSOpenCVReplay.o" "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
"$BIN" "$@"
