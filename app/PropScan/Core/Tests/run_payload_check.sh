#!/bin/zsh
# FramePayload.swift、FrameTiming.swift 与 SharedVideoEncode.swift 的自测（共用 JSON、深度只压一次、回调计时汇总、
# 只编一遍时本地文件与推流各自收帧），并用 Python 的 zlib 核对压缩格式。
# 用法：app/PropScan/Core/Tests/run_payload_check.sh
set -e
HERE="${0:A:h}"
CORE="$HERE/../Sources"
OUT="${TMPDIR:-/tmp}/propscan_payload_check"
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
xcrun swiftc -O -parse-as-library -module-name PropScanPayloadCheck \
  "$CORE/FramePayload.swift" "$CORE/FrameTiming.swift" "$CORE/LiveVideoCodec.swift" "$CORE/SharedVideoEncode.swift" "$HERE/FramePayloadCheck.swift" -o "$OUT"
"$OUT" "$OUT.d"
python3 - "$OUT.d" <<'EOF'
import sys, zlib, pathlib
d = pathlib.Path(sys.argv[1])
raw = (d / "depth.raw").read_bytes(); z = (d / "depth.z").read_bytes()
ok = zlib.decompress(z, -15) == raw
print(("通过" if ok else "失败") + "  Python 的 zlib.decompress(buf, -15)（extract_raw.py 的读法）解出的深度与原字节相同")
sys.exit(0 if ok else 1)
EOF
