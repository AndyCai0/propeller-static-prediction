#!/bin/zsh
# Swift 重解（Core/Sources/Recon）的回放核对：读导出的视角与全局几何，在 Mac 上用 Swift 重解，与 Python 这一次重解逐步、逐站比较。
# 先导出回放数据（会话目录只读；中间产物写到 --out）：
#   cd app/PropScan/pipeline
#   PROPSCAN_BOARD_MASK_GPU=1 .venv/bin/python tools/gpu/export_views.py <会话目录> --out <导出目录> --replay \
#     --prop-model APC 11x5 Sport --max-frames 120 --crop anchored --ref-pe0 <PE0> --ref-uiuc <UIUC geom>
# 用法：app/PropScan/Core/Tests/run_resolve_replay.sh <导出目录> [--source] [--out 目录] [--repeat N]
#   默认用离线编译的 metallib（-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise，与 App 里 Xcode 的设置相同）；
#   --source 改为运行时编译着色器源码（与 Python 用的 gpu_server 相同的做法）。
# 结果写到 <导出目录>/export/swift/（或 --out）：sections.csv、replay_check.json、replay_check.txt。
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
PIPE_METAL="$HERE/../../pipeline/tools/gpu/kernels_sampling.metal"
OUT="${TMPDIR:-/tmp}/propscan_resolve_replay"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
# 两份着色器源码必须相同（以 Core/Sources/Recon 这份为准）
if ! cmp -s "$CORE/Recon/kernels_sampling.metal" "$PIPE_METAL"; then
  echo "Core/Sources/Recon/kernels_sampling.metal 与 pipeline/tools/gpu/kernels_sampling.metal 不一致，先同步（以 Core 这份为准）" >&2
  exit 2
fi
mkdir -p "$OUT.d"
xcrun -sdk macosx metal -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -c "$CORE/Recon/kernels_sampling.metal" -o "$OUT.d/kernels_sampling.air"
xcrun -sdk macosx metallib "$OUT.d/kernels_sampling.air" -o "$OUT.d/kernels_sampling.metallib"
xcrun swiftc -O -parse-as-library -module-name PropScanResolveReplay \
  "$CORE"/Recon/*.swift "$HERE/ResolveReplay.swift" -o "$OUT"
ARGS=()
LIB=(--metallib "$OUT.d/kernels_sampling.metallib")
for a in "$@"; do
  if [[ "$a" == "--source" ]]; then LIB=(--metal-source "$CORE/Recon/kernels_sampling.metal"); else ARGS+=("$a"); fi
done
"$OUT" "${ARGS[@]}" "${LIB[@]}"
