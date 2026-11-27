#!/bin/zsh
# 正反面合并（SectionMerge）与三维对齐（FaceAlign）的命令行核对（2026-10-11，三维预览用；主程序 MergeAlignCheck.swift）。
# 编法与 run_incremental_replay.sh 相同（Core 的 Swift 源码整组编进来，链接同一组 OpenCV 外壳），只换主程序。
#
# 用法：app/PropScan/Core/Tests/run_merge_align_check.sh <正面结果文件夹> <反面结果文件夹> [--out 结果.json]
#   结果文件夹是重建器的 final/ 或 strict/（sections.csv、compare.json、sections_3d.json）。
#   与 Python 版逐站比较：notes/workflow_lab/2026-10-11_propscan_3d_preview/check_merge.py。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
BIN="${TMPDIR:-/tmp}/propscan_merge_align_check"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
mkdir -p "$BIN.d"
CXX=(xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers")
"${CXX[@]}" -c "$CORE/Board/PSOpenCV.mm" -o "$BIN.d/PSOpenCV.o"
"${CXX[@]}" -c "$CORE/BoardMask/PSBoardMaskCV.mm" -o "$BIN.d/PSBoardMaskCV.o"
"${CXX[@]}" -c "$CORE/Geometry/PSGeometryCV.mm" -o "$BIN.d/PSGeometryCV.o"
"${CXX[@]}" -c "$CORE/Mask/PSMaskCV.mm" -o "$BIN.d/PSMaskCV.o"
"${CXX[@]}" -I"$REPLAY_LIB/include" -c "$HERE/PSOpenCVReplay.mm" -o "$BIN.d/PSOpenCVReplay.o"
"${CXX[@]}" -I"$REPLAY_LIB/include" -c "$HERE/BoardMaskReplayCV.mm" -o "$BIN.d/BoardMaskReplayCV.o"
xcrun swiftc -O -parse-as-library -module-name PropScanMergeAlignCheck -import-objc-header "$HERE/IncrementalReplay.h" \
  "$CORE"/Recon/*.swift "$CORE"/Board/*.swift "$CORE"/BoardMask/*.swift "$CORE"/Geometry/*.swift "$CORE"/Mask/*.swift "$CORE"/Live/*.swift \
  "$CORE/CaptureGuide.swift" "$CORE/SessionMeta.swift" "$CORE/TorchTrigger.swift" \
  "$HERE/MergeAlignCheck.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSBoardMaskCV.o" "$BIN.d/PSGeometryCV.o" "$BIN.d/PSMaskCV.o" "$BIN.d/PSOpenCVReplay.o" "$BIN.d/BoardMaskReplayCV.o" \
  "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
"$BIN" "$@"
