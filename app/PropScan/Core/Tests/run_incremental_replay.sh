#!/bin/zsh
# 增量重建器（Core/Sources/Live/IncrementalReconstructor.swift，第三批 D）的命令行整段回放：
# 按时间顺序把会话里的全部帧（只读）喂给重建器，每 10 s 采集时间输出一次，结束时严格收尾；
# 给了 --python-timeline 时与 Python 原型（tools/incremental_reconstruct.py）同一会话每 10 s 的输出逐次对照，并按 Andy 9-25 定的线验收。
#
# 先准备：OpenCV 静态库（app/PropScan/tools/build_opencv.sh，产物在 app/PropScan/vendor/，含回放用的 imgcodecs）。
# 参照表默认按型号在 ~/Desktop/Study/2026S2C/AERO2711/notes/datasets 下找（--uiuc-root、--pe0-root 可改），也可 --ref-uiuc、--ref-pe0 直接给。
#
# 2026-10-11：Board/BoardAnchorSolver.swift（10-04 加）用到 CaptureGuide.swift 里的 GuideCamera、BoardAnchorSighting 与 SessionMeta.swift 的 BoardSpec，
# 编译清单补上这三个文件（不补时编不过）。
#
# 用法：app/PropScan/Core/Tests/run_incremental_replay.sh <会话目录> --out <目录> [--prop-model "APC 11x5 Sport"]
#         [--python-timeline <原型的 timeline.jsonl>] [--threads N] [--search-threads N] [--gray opencv|imageio] [--colour imageio|opencv]
#         [--pixels] [--no-strict] [--limit 帧数] [--label 名字] [--coverage 文件]
#       run_incremental_replay.sh --build-only
#   --threads：cv::setNumThreads（默认不设，OpenCV 用 GCD 默认并行，与 App 相同）。--search-threads：桨高搜索的并行线程数（默认 4）。
#   --gray：检测标记用的灰度图（opencv = cv::imread，与原型相同，默认；imageio = App 积压时的解码）。
#   --colour：板判据用的彩色图（imageio = App 的做法，默认；opencv = cv::imread，只作诊断）。--pixels：Vision 直接交像素（默认先编成内存 JPEG）。
#   --coverage：手机端桨高从这个文件读（默认会话文件夹的 coverage.json；Mac 收到的 _2 文件夹只有 coverage_mac.json）。
#   2026-10-11 起 final/、strict/ 里另有 sections_3d.json（各站各叶弦线两端点的三维坐标），给旧会话补算三维点也用这个脚本，
#   --out 指到 <补算根文件夹>/<会话文件夹名>（Mac App 默认 ~/Documents/PropScan/recon3d，见 Mac/Sources/SectionSources.swift）。
#   结果写到 --out：timeline.jsonl、timing.json、outputs/、final/、strict/（重建器写）与 replay_check.json、replay_check.txt。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
VENDOR="$HERE/../../vendor"
XCF="$VENDOR/opencv2.xcframework/macos-arm64"
REPLAY_LIB="$VENDOR/opencv-replay-macos"
BIN="${TMPDIR:-/tmp}/propscan_incremental_replay"
DATASETS="${PROPSCAN_DATASETS:-$HOME/Desktop/Study/2026S2C/AERO2711/notes/datasets}"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
if [[ ! -f "$XCF/libopencv2.a" || ! -f "$REPLAY_LIB/libopencv_replay_imgcodecs.a" ]]; then
  echo "没有找到 OpenCV 静态库，先运行 app/PropScan/tools/build_opencv.sh" >&2
  exit 2
fi
# 两份着色器源码必须与流水线的相同（以 Core 这份为准）
for pair in "Recon/kernels_sampling.metal:kernels_sampling.metal" "BoardMask/kernels_boardmask.metal:kernels_boardmask.metal"; do
  if ! cmp -s "$CORE/${pair%%:*}" "$HERE/../../pipeline/tools/gpu/${pair##*:}"; then
    echo "Core/Sources/${pair%%:*} 与 pipeline/tools/gpu/${pair##*:} 不同（以 Core 这份为准，先同步）" >&2
    exit 3
  fi
done
mkdir -p "$BIN.d"
CXX=(xcrun clang++ -std=c++17 -O2 -arch arm64 -mmacosx-version-min=15.0 -I"$XCF/Headers")
"${CXX[@]}" -c "$CORE/Board/PSOpenCV.mm" -o "$BIN.d/PSOpenCV.o"
"${CXX[@]}" -c "$CORE/BoardMask/PSBoardMaskCV.mm" -o "$BIN.d/PSBoardMaskCV.o"
"${CXX[@]}" -c "$CORE/Geometry/PSGeometryCV.mm" -o "$BIN.d/PSGeometryCV.o"
"${CXX[@]}" -c "$CORE/Mask/PSMaskCV.mm" -o "$BIN.d/PSMaskCV.o"
"${CXX[@]}" -I"$REPLAY_LIB/include" -c "$HERE/PSOpenCVReplay.mm" -o "$BIN.d/PSOpenCVReplay.o"
"${CXX[@]}" -I"$REPLAY_LIB/include" -c "$HERE/BoardMaskReplayCV.mm" -o "$BIN.d/BoardMaskReplayCV.o"
# 与 App 相同：两份 .metal 编进一个 metallib（Xcode 的设置：-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise）
xcrun -sdk macosx metal -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -c "$CORE/Recon/kernels_sampling.metal" -o "$BIN.d/kernels_sampling.air"
xcrun -sdk macosx metal -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -c "$CORE/BoardMask/kernels_boardmask.metal" -o "$BIN.d/kernels_boardmask.air"
xcrun -sdk macosx metallib "$BIN.d/kernels_sampling.air" "$BIN.d/kernels_boardmask.air" -o "$BIN.d/default.metallib"
xcrun swiftc -O -parse-as-library -module-name PropScanIncrementalReplay -import-objc-header "$HERE/IncrementalReplay.h" \
  "$CORE"/Recon/*.swift "$CORE"/Board/*.swift "$CORE"/BoardMask/*.swift "$CORE"/Geometry/*.swift "$CORE"/Mask/*.swift "$CORE"/Live/*.swift \
  "$CORE/CaptureGuide.swift" "$CORE/SessionMeta.swift" "$CORE/TorchTrigger.swift" \
  "$HERE/IncrementalReplay.swift" \
  "$BIN.d/PSOpenCV.o" "$BIN.d/PSBoardMaskCV.o" "$BIN.d/PSGeometryCV.o" "$BIN.d/PSMaskCV.o" "$BIN.d/PSOpenCVReplay.o" "$BIN.d/BoardMaskReplayCV.o" \
  "$REPLAY_LIB/libopencv_replay_imgcodecs.a" "$XCF/libopencv2.a" \
  -Xlinker -framework -Xlinker Accelerate -lz -lc++ -o "$BIN"
if [[ "$1" == "--build-only" ]]; then echo "编好：$BIN"; exit 0; fi
"$BIN" "$@" --metallib "$BIN.d/default.metallib" \
  --uiuc-root "$DATASETS/UIUC_propDB/UIUC-propDB" --pe0-root "$DATASETS/APC_official/PE0-FILES_WEB"
