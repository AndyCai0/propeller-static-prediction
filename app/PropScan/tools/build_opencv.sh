#!/bin/zsh
# 编 PropScan 用的 OpenCV 4.11.0 静态库（2026-09-25，第二阶段第二批）。
#
# 为什么不用 OpenCV 自带的 CMake 脚本：这台机器没有 cmake，按规矩也不装包管理器。所以这里把 CMake 配置那一步
# 做的事照着 4.11.0 的 cmake/ 与各模块 CMakeLists.txt 手写成一个 Python 生成器（配置头文件、分派声明、OpenCL 空头文件、
# Makefile），再用 Xcode 的 clang 与系统 make 编。选项尽量与流水线 Python 用的 cv2（opencv-contrib-python 4.11.0，
# cv2.getBuildInformation()）一致，差别写在下面“与 cv2 的差别”。
#
# 产物：
#   <out>/opencv2.xcframework          三个平台（macOS arm64、iOS arm64、iOS 模拟器 arm64）的静态库 libopencv2.a 与头文件
#                                       模块：core imgproc calib3d features2d flann objdetect，加 carotene（NEON HAL）
#   <out>/opencv-replay-macos/          只给 Mac 上的回放测试用：imgcodecs 与 OpenCV 自带 libjpeg-turbo 3.0.3 的静态库、头文件。
#                                       App 不链接它（App 拿到的是相机像素，不需要解 JPEG）。
# <out> 默认是本仓库的 app/PropScan/vendor（已在 app/PropScan/.gitignore 里，第三方编译产物不进 git）。
#
# 用法：
#   app/PropScan/tools/build_opencv.sh [--work 目录] [--out 目录] [--jobs N] [--tar 源码包] [--platforms "macos ios iossim"]
#   --work   源码解压与中间文件的目录（默认 $TMPDIR/propscan_opencv_build）
#   --tar    已下载的源码包；不给时从 GitHub 下载到 --work 下。无论哪种都先核对 SHA-256。
#   --jobs   并行编译数（默认 4）。整个编译在 nice -n 10 下运行。
#
# 与 cv2（pip 包 opencv-contrib-python 4.11.0）的差别（影响数值的项逐条说明，其余只影响体积或不用的功能）：
#   相同：版本 4.11.0；Release -O3、-fsigned-char、C++11；CPU 基线 NEON FP16 NEON_DOTPROD NEON_FP16，分派 NEON_BF16
#         （本库用到的文件里没有 NEON_BF16 分派，与 cv2 的 “NEON_BF16 (0 files)” 相同）；Carotene HAL；并行后端 GCD
#         （Apple 平台上由 parallel.cpp 自动选）；LAPACK 用 Accelerate 的旧接口（dgesdd_ 等，不定义 ACCELERATE_NEW_LAPACK；
#         cv2 的最低系统是 macOS 13.0，低于 CMake 打开新接口的 13.3，所以 cv2 也用旧接口，已用 nm 核对 cv2.abi3.so）；
#         算法提示默认 ALGO_HINT_ACCURATE。
#   不同：编译器是 Xcode 27 的 Apple clang 21（cv2 是 Apple clang 15），浮点乘加合并与向量化可能不同；
#         没有 OpenCL（cv2 有；标记检测与 PnP 只用 Mat，不走 OpenCL 路径）；没有 ITT 跟踪、没有并行插件；
#         没有 dnn、videoio、highgui、Python、Java、测试；libjpeg-turbo 不带 SIMD（cv2 带 NEON；解灰度图时只有 Huffman
#         解码与整数 IDCT，libjpeg-turbo 的 NEON 整数 IDCT 与 C 版逐位相同，回放测试另行逐帧核对解码结果）；
#         iOS 两个平台加 -mcpu=apple-a13（iOS 26 最低 A13，支持 dotprod 与 fp16），使 CPU 基线与 Mac 相同；
#         iOS 模拟器只有 arm64 切片（project.yml 里模拟器构建排除 x86_64）。
#   浮点乘加合并用 clang 默认的 -ffp-contract=on：试过 off 与 fast，PnP 与单应的结果都比 on 离 cv2 更远
#   （notes/workflow_lab/2026-09-25_stage2_perframe_a/REPORT.md 第 2 节）。
#   另加 -ffile-prefix-map，目标文件里不含源码与构建目录的绝对路径：换目录重建，目标文件逐字节相同。
# 用时（M1 Max，nice -n 10，--jobs 4，机器上另有 Andy 的程序）：三个平台从头编约 4 分钟。
set -euo pipefail

OPENCV_VERSION=4.11.0
OPENCV_URL=https://github.com/opencv/opencv/archive/refs/tags/4.11.0.tar.gz
OPENCV_SHA256=9a7c11f924eff5f8d8070e297b322ee68b9227e003fd600d4b8122198091665f

HERE="${0:A:h}"
WORK="${TMPDIR:-/tmp}/propscan_opencv_build"
OUT="$HERE/../vendor"
JOBS=4
TAR=""
PLATFORMS="macos ios iossim"
while (( $# )); do
  case "$1" in
    --work) WORK="$2"; shift 2;;
    --out) OUT="$2"; shift 2;;
    --jobs) JOBS="$2"; shift 2;;
    --tar) TAR="$2"; shift 2;;
    --platforms) PLATFORMS="$2"; shift 2;;
    *) echo "不认识的参数 $1" >&2; exit 2;;
  esac
done
export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}"
mkdir -p "$WORK" "$OUT"
WORK="${WORK:A}"; OUT="${OUT:A}"
T0=$(date +%s)

# 1. 源码包：核对 SHA-256，解压
if [[ -z "$TAR" ]]; then
  TAR="$WORK/opencv-$OPENCV_VERSION.tar.gz"
  if [[ ! -f "$TAR" ]]; then
    echo "下载 $OPENCV_URL"
    curl -fsSL -o "$TAR" "$OPENCV_URL"
  fi
fi
SUM=$(shasum -a 256 "$TAR" | cut -d' ' -f1)
if [[ "$SUM" != "$OPENCV_SHA256" ]]; then
  echo "源码包 SHA-256 不对：$SUM（应为 $OPENCV_SHA256）" >&2; exit 3
fi
SRC="$WORK/opencv-$OPENCV_VERSION"
if [[ ! -f "$SRC/CMakeLists.txt" ]]; then
  echo "解压 $TAR"
  tar -xzf "$TAR" -C "$WORK"
fi

# 2. 生成配置头文件与 Makefile（CMake 配置那一步的手写版本）
BUILD="$WORK/build"
mkdir -p "$BUILD"
/usr/bin/python3 "$HERE/build_opencv_gen.py" --src "$SRC" --build "$BUILD" --platforms "$PLATFORMS"

# 3. 编译（nice -n 10，并行数 $JOBS）
T1=$(date +%s)
nice -n 10 make -C "$BUILD" -f build.mk -j "$JOBS" all
T2=$(date +%s)

# 4. 打包：xcframework（手写 Info.plist，不调 xcodebuild）与回放用的 Mac 库
XCF="$OUT/opencv2.xcframework"
rm -rf "$XCF"
mkdir -p "$XCF"
typeset -A SLICE=(macos macos-arm64 ios ios-arm64 iossim ios-arm64-simulator)
PLIST_LIBS=""
for p in ${=PLATFORMS}; do
  d="$XCF/${SLICE[$p]}"
  mkdir -p "$d"
  cp "$BUILD/$p/libopencv2.a" "$d/libopencv2.a"
  cp -R "$BUILD/headers" "$d/Headers"
  case $p in
    macos) plat=macos; variant="";;
    ios) plat=ios; variant="";;
    iossim) plat=ios; variant="<key>SupportedPlatformVariant</key><string>simulator</string>";;
  esac
  PLIST_LIBS+="<dict><key>BinaryPath</key><string>libopencv2.a</string><key>HeadersPath</key><string>Headers</string>"
  PLIST_LIBS+="<key>LibraryIdentifier</key><string>${SLICE[$p]}</string><key>LibraryPath</key><string>libopencv2.a</string>"
  PLIST_LIBS+="<key>SupportedArchitectures</key><array><string>arm64</string></array>"
  PLIST_LIBS+="<key>SupportedPlatform</key><string>$plat</string>$variant</dict>"
done
cat > "$XCF/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict><key>AvailableLibraries</key><array>$PLIST_LIBS</array>
<key>CFBundlePackageType</key><string>XFWK</string><key>XCFrameworkFormatVersion</key><string>1.0</string></dict></plist>
EOF
plutil -lint "$XCF/Info.plist" >/dev/null

if [[ " $PLATFORMS " == *" macos "* ]]; then
  R="$OUT/opencv-replay-macos"
  rm -rf "$R"; mkdir -p "$R/include/opencv2"
  cp "$BUILD/macos/libopencv_replay_imgcodecs.a" "$R/"
  cp "$SRC/modules/imgcodecs/include/opencv2/imgcodecs.hpp" "$R/include/opencv2/"
  cp -R "$SRC/modules/imgcodecs/include/opencv2/imgcodecs" "$R/include/opencv2/"
fi
cp "$BUILD/build_info.txt" "$XCF/build_info.txt"
T3=$(date +%s)
echo "完成：生成 $((T1 - T0)) s，编译 $((T2 - T1)) s，打包 $((T3 - T2)) s，共 $((T3 - T0)) s"
du -sh "$XCF" "$XCF"/*/libopencv2.a "$OUT/opencv-replay-macos" 2>/dev/null || true
