#!/bin/zsh
# 逐帧部分（Core/Sources/Board：标记检测、向内偏差、PnP、逐帧记录、板位姿门槛与补帧、运动模糊、选帧与覆盖）的回放核对：
# 读会话里的帧（只读），用 Swift 版逐帧算，与 Python 的逐帧记录逐项比较。
#
# 先准备两样：
#   1. OpenCV 静态库：app/PropScan/tools/build_opencv.sh（产物在 app/PropScan/vendor/，含回放用的 imgcodecs）
#   2. Python 的逐帧记录（会话目录只读；写到 <导出目录>/perframe/perframe.json）：
#        cd app/PropScan/pipeline
#        PROPSCAN_BOARD_MASK_GPU=1 .venv/bin/python tools/export_perframe.py <会话目录> --out <导出目录> --prop-model APC 11x5 Sport --max-frames 120
#
# 用法：app/PropScan/Core/Tests/run_perframe_replay.sh <会话目录> <导出目录> [--out 目录] [--threads N] [--limit 帧数]
#   结果写到 <导出目录>/swift/（或 --out）：perframe_check.json、perframe_check.txt。
#   --threads：cv::setNumThreads（默认不设，OpenCV 用 GCD 默认并行；0 为单线程，与 Python 原型相同）。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
BIN="${TMPDIR:-/tmp}/propscan_perframe_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
SESSION="$1"; EXPORT="$2"; shift 2
OUT="$EXPORT/swift"
ARGS=()
while (( $# )); do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    *) ARGS+=("$1"); shift;;
  esac
done
mkdir -p "$BIN.d"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -c "$CORE/Board/PSOpenCV.mm" -o "$BIN.d/PSOpenCV.o"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -I"$REPLAY_LIB/include" \
  -c "$HERE/PSOpenCVReplay.mm" -o "$BIN.d/PSOpenCVReplay.o"
xcrun swiftc -O -parse-as-library -module-name PropScanPerframeReplay -import-objc-header "$HERE/PSOpenCVReplay.h" \
  "$CORE/Recon/ReconMath.swift" "$CORE/Board/BoardPose.swift" "$CORE/Board/BoardPoses.swift" "$CORE/Board/FrameLog.swift" "$CORE/Board/FrameSelection.swift" "$HERE/PerframeReplay.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSOpenCVReplay.o" "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
"$BIN" "$SESSION" --export "$EXPORT/perframe/perframe.json" --out "$OUT" "${ARGS[@]}"
