#!/bin/zsh
# 全局几何（Core/Sources/Geometry：找桨取点之后、毂顶、桨高搜索与稳定后保持、支撑物半径、T_tw2 与裁剪带）的回放核对：
# 读会话帧头与深度（只读）和 Python 的导出，按原型每 10 s 一次的输出时刻逐次比较。
#
# 先准备两样：
#   1. OpenCV 静态库：app/PropScan/tools/build_opencv.sh（产物在 app/PropScan/vendor/）
#   2. Python 的全局几何记录（会话目录只读；写到 <导出目录>/geometry/）：
#        cd app/PropScan/pipeline
#        PROPSCAN_BOARD_MASK_GPU=1 .venv/bin/python tools/export_geometry.py <会话目录> --out <导出目录> --prop-model APC 11x5 Sport --max-frames 120
#
# 用法：app/PropScan/Core/Tests/run_geometry_replay.sh <会话目录> <导出目录> [--out 目录] [--threads N] [--hub-margin mm] [--hub-zhi mm]
#   结果写到 <导出目录>/swift/（或 --out）：geometry_check.json、geometry_check.txt、final_geometry.json。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
BIN="${TMPDIR:-/tmp}/propscan_geometry_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" ]]; then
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
xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers" -c "$CORE/Geometry/PSGeometryCV.mm" -o "$BIN.d/PSGeometryCV.o"
cat > "$BIN.d/bridge.h" <<EOF
#include "$CORE/Board/PSOpenCV.h"
#include "$CORE/Geometry/PSGeometryCV.h"
EOF
xcrun swiftc -O -parse-as-library -module-name PropScanGeometryReplay -import-objc-header "$BIN.d/bridge.h" \
  "$CORE/Recon/ReconMath.swift" "$CORE"/Board/*.swift "$CORE"/Geometry/*.swift "$HERE/GeometryReplay.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSGeometryCV.o" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
"$BIN" "$SESSION" --export "$EXPORT/geometry" --out "$OUT" "${ARGS[@]}"
