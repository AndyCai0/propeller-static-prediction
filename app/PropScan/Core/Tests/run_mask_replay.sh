#!/bin/zsh
# 逐帧掩码（Core/Sources/Mask：Vision 分割、colour_views 板判据之后的部分、缓存条目）的回放核对（2026-09-25，第三批 A）。
#
# 先准备：
#   1. OpenCV 静态库：app/PropScan/tools/build_opencv.sh（产物在 app/PropScan/vendor/，含回放用的 imgcodecs）
#   2. 编出 Swift 版 Vision 的服务端（导出时用）：app/PropScan/Core/Tests/run_mask_replay.sh --build-only
#      可执行文件在 ${TMPDIR}/propscan_mask_replay.d/MaskVisionServer
#   3. Python 导出（会话目录只读；写到 <导出目录>/export/masks/ 与 export/replay/）：
#        cd app/PropScan/pipeline
#        PROPSCAN_BOARD_MASK_GPU=1 .venv/bin/python tools/export_masks.py <会话目录> --out <导出目录> \
#          --prop-model APC 11x5 Sport --max-frames 120 --crop anchored --swift-vision ${TMPDIR}/propscan_mask_replay.d/MaskVisionServer
#
# 用法：app/PropScan/Core/Tests/run_mask_replay.sh <导出目录> [--out 目录] [--limit N] [--no-vision] [--no-resolve] [--repeat-vision N]
#   结果写到 <导出目录>/swift_masks/（或 --out）：mask_check.json、mask_check.txt，以及三种位图各一次重解的 sections_*.csv。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
PIPE_METAL="$HERE/../../pipeline/tools/gpu/kernels_sampling.metal"
BIN="${TMPDIR:-/tmp}/propscan_mask_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
if ! cmp -s "$CORE/Recon/kernels_sampling.metal" "$PIPE_METAL"; then
  echo "Core/Sources/Recon/kernels_sampling.metal 与 pipeline/tools/gpu/kernels_sampling.metal 不一致，先同步（以 Core 这份为准）" >&2
  exit 2
fi
mkdir -p "$BIN.d"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -c "$CORE/Mask/PSMaskCV.mm" -o "$BIN.d/PSMaskCV.o"
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -I"$REPLAY_LIB/include" \
  -c "$HERE/PSMaskReplay.mm" -o "$BIN.d/PSMaskReplay.o"
LINK=("$BIN.d/PSMaskCV.o" "$BIN.d/PSMaskReplay.o" "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a"
      -Xlinker -framework -Xlinker Accelerate -lz -lc++)
xcrun swiftc -O -parse-as-library -module-name PropScanMaskVisionServer -import-objc-header "$HERE/PSMaskReplay.h" \
  "$CORE"/Recon/*.swift "$CORE"/Mask/*.swift "$HERE/MaskReplayCommon.swift" "$HERE/MaskVisionServer.swift" \
  "${LINK[@]}" -o "$BIN.d/MaskVisionServer"
if [[ "$1" == "--build-only" ]]; then
  echo "编好：$BIN.d/MaskVisionServer"
  exit 0
fi
xcrun -sdk macosx metal -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -c "$CORE/Recon/kernels_sampling.metal" -o "$BIN.d/kernels_sampling.air"
xcrun -sdk macosx metallib "$BIN.d/kernels_sampling.air" -o "$BIN.d/kernels_sampling.metallib"
xcrun swiftc -O -parse-as-library -module-name PropScanMaskReplay -import-objc-header "$HERE/PSMaskReplay.h" \
  "$CORE"/Recon/*.swift "$CORE"/Mask/*.swift "$HERE/MaskReplayCommon.swift" "$HERE/MaskReplay.swift" \
  "${LINK[@]}" -o "$BIN"
EXPORT="$1"; shift
"$BIN" "$EXPORT" --metallib "$BIN.d/kernels_sampling.metallib" "$@"
