#!/bin/zsh
# 板判据掩码（Core/Sources/BoardMask：移植清单第 10、13、14 项）的回放核对：
# 读 Python 导出的每次调用的输入（会话里的 JPEG 只读），用 Swift 版重算，与 Python 的掩码、"不知道"区域、区域图、记录逐项比较。
#
# 先准备两样：
#   1. OpenCV 静态库：app/PropScan/tools/build_opencv.sh（产物在 app/PropScan/vendor/，含回放用的 imgcodecs）
#   2. Python 的调用记录（会话目录只读；写到 <导出目录>/boardmask/）：
#        cd app/PropScan/pipeline
#        PROPSCAN_BOARD_MASK_GPU=1 .venv/bin/python tools/export_boardmask.py <会话目录> --out <导出目录> --prop-model APC 11x5 Sport --max-frames 120
#
# 用法：app/PropScan/Core/Tests/run_boardmask_replay.sh <导出目录> [--out 目录] [--limit N] [--usage pick,height,view] [--threads N]
#                                                     [--undistort-check k1,k2 --undistort-sha <Python 的 SHA-256>]
#   结果写到 <导出目录>/swift/（或 --out）：boardmask_check.json、boardmask_check.txt。
#   着色器用 Core/Sources/BoardMask/kernels_boardmask.metal（运行时编译，与 App 里离线编译用同样的精确数学选项）；
#   运行前核对它与 pipeline/tools/gpu/kernels_boardmask.metal 相同（以 Core 这份为准，不同就停下）。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
PIPE_METAL="$HERE/../../pipeline/tools/gpu/kernels_boardmask.metal"
CORE_METAL="$CORE/BoardMask/kernels_boardmask.metal"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
BIN="${TMPDIR:-/tmp}/propscan_boardmask_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
if ! cmp -s "$CORE_METAL" "$PIPE_METAL"; then
  echo "Core/Sources/BoardMask/kernels_boardmask.metal 与 pipeline/tools/gpu/kernels_boardmask.metal 不同（以 Core 这份为准，先同步）" >&2
  exit 3
fi
EXPORT="$1"; shift 1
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
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -c "$CORE/BoardMask/PSBoardMaskCV.mm" -o "$BIN.d/PSBoardMaskCV.o"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -I"$REPLAY_LIB/include" \
  -c "$HERE/BoardMaskReplayCV.mm" -o "$BIN.d/BoardMaskReplayCV.o"
xcrun swiftc -O -parse-as-library -module-name PropScanBoardMaskReplay -import-objc-header "$HERE/BoardMaskReplayCV.h" \
  "$CORE/Recon/ReconMath.swift" "$CORE/Recon/ReconGPU.swift" "$CORE/Recon/SupportRegion.swift" "$CORE"/Board/*.swift "$CORE"/BoardMask/*.swift \
  "$HERE/BoardMaskReplay.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSBoardMaskCV.o" "$BIN.d/BoardMaskReplayCV.o" "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
if [[ "$EXPORT" == "--build-only" ]]; then echo "编好：$BIN"; exit 0; fi
"$BIN" "$EXPORT" --metal "$CORE_METAL" --out "$OUT" "${ARGS[@]}"
