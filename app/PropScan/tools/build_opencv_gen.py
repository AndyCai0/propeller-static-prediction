#!/usr/bin/env python3
"""build_opencv.sh 的配置一步：代替 OpenCV 4.11.0 的 CMake 配置，写出配置头文件、分派声明、OpenCL 空头文件和 Makefile。

每一项都照 4.11.0 源码里对应的 CMake 代码写（文件名见各函数的说明）。只用 Python 标准库。
选项取值见 build_opencv.sh 开头的说明（与 cv2.getBuildInformation() 对照过）。
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
from pathlib import Path

VERSION = "4.11.0"
# 模块与依赖（各模块 CMakeLists.txt 的 ocv_define_module / ocv_add_module；只列这里编的模块）
MODULES = ["core", "imgproc", "flann", "features2d", "calib3d", "objdetect"]
DEPS = {
    "core": [],
    "imgproc": ["core"],
    "flann": ["core"],
    "features2d": ["core", "imgproc", "flann"],
    "calib3d": ["core", "imgproc", "features2d", "flann"],
    "objdetect": ["core", "imgproc", "calib3d", "features2d", "flann"],
    "imgcodecs": ["core", "imgproc"],
}
# CPU 基线与分派：与 cv2 相同（Baseline: NEON FP16 NEON_DOTPROD NEON_FP16；Dispatched: NEON_BF16）
CPU_BASELINE = ["NEON", "FP16", "NEON_DOTPROD", "NEON_FP16"]
CPU_DISPATCH = ["NEON_BF16"]

PLATFORMS = {
    # 名字: (SDK, clang -target, 另加的选项)
    "macos": ("macosx", "arm64-apple-macos15.0", []),
    "ios": ("iphoneos", "arm64-apple-ios26.0", ["-mcpu=apple-a13"]),
    "iossim": ("iphonesimulator", "arm64-apple-ios26.0-simulator", ["-mcpu=apple-a13"]),
}

# cmake/OpenCVCompilerOptions.cmake 在 clang Release 下的选项（与 cv2 的 “C++ flags (Release)” 相同，警告选项换成 -w）
COMMON_FLAGS = ["-fsigned-char", "-ffunction-sections", "-fdata-sections", "-fvisibility=hidden", "-O3", "-DNDEBUG", "-w"]
CXX_FLAGS = ["-std=c++11", "-fvisibility-inlines-hidden"]
# cmake/OpenCVModule.cmake 第 217–219、923 行；core/CMakeLists.txt 的分配器统计类型
MODULE_DEFS = ["-D__OPENCV_BUILD=1", "-D_USE_MATH_DEFINES", "-D__STDC_CONSTANT_MACROS", "-D__STDC_LIMIT_MACROS",
               "-D__STDC_FORMAT_MACROS", "'-DOPENCV_ALLOCATOR_STATS_COUNTER_TYPE=long long'"]

# 3rdparty/libjpeg-turbo/CMakeLists.txt 的源文件表（3.0.3）
JPEG16 = "jcapistd.c jccolor.c jcdiffct.c jclossls.c jcmainct.c jcprepct.c jcsample.c jdapistd.c jdcolor.c jddiffct.c jdlossls.c jdmainct.c jdpostct.c jdsample.c jutils.c".split()
JPEG12 = JPEG16 + "jccoefct.c jcdctmgr.c jdcoefct.c jddctmgr.c jdmerge.c jfdctfst.c jfdctint.c jidctflt.c jidctfst.c jidctint.c jidctred.c jquant1.c jquant2.c".split()
JPEG8 = JPEG12 + ("jcapimin.c jchuff.c jcicc.c jcinit.c jclhuff.c jcmarker.c jcmaster.c jcomapi.c jcparam.c jcphuff.c jctrans.c "
                  "jdapimin.c jdatadst.c jdatasrc.c jdhuff.c jdicc.c jdinput.c jdlhuff.c jdmarker.c jdmaster.c jdphuff.c jdtrans.c "
                  "jerror.c jfdctflt.c jmemmgr.c jmemnobs.c jpeg_nbits.c jaricom.c jcarith.c jdarith.c").split()


def write_if_changed(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def cvconfig(extra=()):
    """cmake/templates/cvconfig.h.in：只列定义了的项（其余在 CMake 里是 /* #undef */）。"""
    lines = ["#ifndef OPENCV_CVCONFIG_H_INCLUDED", "#define OPENCV_CVCONFIG_H_INCLUDED",
             "#define CV_ENABLE_INTRINSICS", '#define CUDA_ARCH_BIN ""', '#define CUDA_ARCH_FEATURES ""', '#define CUDA_ARCH_PTX ""',
             "#define HAVE_INTTYPES_H 1", "#define HAVE_PTHREAD", "#define HAVE_PTHREADS_PF", "#define HAVE_LAPACK"]
    lines += [f"#define {x}" for x in extra]
    lines += ["#endif // OPENCV_CVCONFIG_H_INCLUDED", ""]
    return "\n".join(lines)


def cv_cpu_config():
    """cmake/OpenCVCompilerOptimizations.cmake 的 ocv_compiler_optimization_fill_cpu_config。"""
    s = "// OpenCV CPU baseline features\n"
    for o in CPU_BASELINE:
        s += f"\n#define CV_CPU_COMPILE_{o} 1\n#define CV_CPU_BASELINE_COMPILE_{o} 1\n"
    s += "\n#define CV_CPU_BASELINE_FEATURES 0 \\"
    for o in CPU_BASELINE:
        s += f"\n    , CV_CPU_{o} \\"
    s += "\n\n\n// OpenCV supported CPU dispatched features\n"
    for o in CPU_DISPATCH:
        s += f"\n#define CV_CPU_DISPATCH_COMPILE_{o} 1"
    s += "\n\n\n#define CV_CPU_DISPATCH_FEATURES 0 \\"
    for o in CPU_DISPATCH:
        s += f"\n    , CV_CPU_{o} \\"
    return s + "\n\n"


def simd_declarations(src_dir: Path, name: str, opts):
    """__ocv_add_dispatched_file：只有落在 CPU_DISPATCH_FINAL 里的优化才另编一份。
    这里 CPU_DISPATCH_FINAL 只有 NEON_BF16，而本库的分派文件都不含 NEON_BF16，所以只有 BASELINE（与 cv2 的 “0 files” 相同）。"""
    decl = f'#define CV_CPU_SIMD_FILENAME "{src_dir}/{name}.simd.hpp"'
    modes = "BASELINE"
    for o in opts:
        if re.search(o, ";" + ";".join(CPU_DISPATCH) + ";"):
            raise SystemExit(f"{name}: 分派 {o} 需要另编一份，本脚本没有实现")
    return decl + f"\n#define CV_CPU_DISPATCH_MODES_ALL {modes}\n\n#undef CV_CPU_SIMD_FILENAME\n"


def dispatched_files(cmakelists: Path):
    out = []
    for m in re.finditer(r"^ocv_add_dispatched_file\((\w+)([^)]*)\)", cmakelists.read_text(), re.M):
        out.append((m.group(1), m.group(2).split()))
    return out


def opencl_stub(module):
    """cmake/cl2cpp.cmake 写的头文件；没有 HAVE_OPENCL 时 #ifdef 里面不会用到，只留外壳。"""
    return ("// This file is auto-generated. Do not edit!\n\n#include \"opencv2/core/ocl.hpp\"\n#include \"opencv2/core/ocl_genbase.hpp\"\n"
            "#include \"opencv2/core/opencl/ocl_defs.hpp\"\n\n#ifdef HAVE_OPENCL\n#error \"built without OpenCL\"\n#endif\n")


def keep_source(name: str) -> bool:
    """cmake/OpenCVCompilerOptimizations.cmake 的 ocv_compiler_optimization_process_sources。"""
    m = re.match(r".+\.([^.]*)\.cpp$", name.lower())
    if not m:
        return True
    opt = m.group(1).upper()
    if re.match(r"(CUDA.*|DISPATCH.*|OCL)", opt):
        return True
    if opt in CPU_BASELINE:
        raise SystemExit(f"{name}: 基线优化的单独源文件要加 CV_CPU_DISPATCH_MODE，本脚本没有实现")
    if opt in CPU_DISPATCH:
        raise SystemExit(f"{name}: 分派优化的单独源文件本脚本没有实现")
    return False


def sh(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--build", required=True)
    ap.add_argument("--platforms", default="macos ios iossim")
    ap.add_argument("--extra-flags", default="", help="只供试验：加在全部编译选项后面（例如 -ffp-contract=off）")
    a = ap.parse_args()
    if a.extra_flags:
        COMMON_FLAGS.extend(a.extra_flags.split())
    src, build = Path(a.src).resolve(), Path(a.build).resolve()
    # 断言与报错里的 __FILE__ 会把源码的绝对路径写进目标文件；换成固定前缀，换目录重建也逐字节相同
    COMMON_FLAGS.extend([f"-ffile-prefix-map={src}=opencv-{VERSION}", f"-ffile-prefix-map={build}=build"])
    plats = a.platforms.split()
    gen = build / "gen"
    # ---- 配置头文件（三个平台相同）
    write_if_changed(gen / "cvconfig.h", cvconfig())
    write_if_changed(gen / "opencv2" / "cvconfig.h", cvconfig())
    write_if_changed(gen / "cv_cpu_config.h", cv_cpu_config())
    write_if_changed(gen / "custom_hal.hpp", '#ifndef _CUSTOM_HAL_INCLUDED_\n#define _CUSTOM_HAL_INCLUDED_\n\n\n#include "carotene/tegra_hal.hpp"\n\n#endif\n')
    mods = "".join(f"#define HAVE_OPENCV_{m.upper()}\n" for m in sorted(MODULES))
    write_if_changed(gen / "opencv2" / "opencv_modules.hpp",
                     "/*\n *      ** File generated automatically, do not modify **\n *\n * This file defines the list of modules available in current build configuration\n *\n *\n*/\n\n"
                     "// This definition means that OpenCV is built with enabled non-free code.\n// For example, patented algorithms for non-profit/non-commercial use only.\n"
                     "/* #undef OPENCV_ENABLE_NONFREE */\n\n" + mods + "\n")
    # cmake/OpenCVFindLAPACK.cmake 的 opencv_lapack.h（Apple：不加 extern "C"；不定义 ACCELERATE_NEW_LAPACK，与 cv2 相同）
    write_if_changed(gen / "opencv_lapack.h",
                     "// This file is auto-generated\n\n#ifdef _MSC_VER\n#include <complex.h>\n#define lapack_complex_float _Fcomplex\n"
                     "#define lapack_complex_double _Dcomplex\n#endif\n\n#include \"Accelerate/Accelerate.h\"\n\n"
                     "#if defined(LAPACK_GLOBAL) || defined(LAPACK_NAME)\n#define OCV_LAPACK_FUNC(f) LAPACK_##f\n#else\n#define OCV_LAPACK_FUNC(f) f##_\n#endif\n\n")
    write_if_changed(gen / "opencv_data_config.hpp",
                     '\n#define OPENCV_INSTALL_PREFIX "/usr/local"\n\n#define OPENCV_DATA_INSTALL_PATH "share/opencv4"\n\n'
                     f'#define OPENCV_BUILD_DIR "build"\n\n#define OPENCV_DATA_BUILD_DIR_SEARCH_PATHS \\\n    "../opencv-{VERSION}/"\n\n'
                     '#define OPENCV_INSTALL_DATA_DIR_RELATIVE "../share/opencv4"\n')
    # 3rdparty/carotene/hal/CMakeLists.txt 复制到构建目录的头文件
    car = src / "3rdparty" / "carotene"
    for f in ("types.hpp", "definitions.hpp", "functions.hpp"):
        write_if_changed(gen / "carotene" / f, (car / "include" / "carotene" / f).read_text())
    write_if_changed(gen / "carotene" / "tegra_hal.hpp", (car / "hal" / "tegra_hal.hpp").read_text())
    # imgcodecs 另用一份 cvconfig（多 HAVE_JPEG）；libjpeg-turbo 的三个配置头
    genj = build / "gen_imgcodecs"
    write_if_changed(genj / "cvconfig.h", cvconfig(["HAVE_JPEG"]))
    jt = src / "3rdparty" / "libjpeg-turbo"
    genjpeg = build / "gen_jpeg"
    write_if_changed(genjpeg / "jconfig.h",
                     "#define JPEG_LIB_VERSION  70\n#define LIBJPEG_TURBO_VERSION  3.0.3\n#define LIBJPEG_TURBO_VERSION_NUMBER  3000003\n"
                     "#define C_ARITH_CODING_SUPPORTED 1\n#define D_ARITH_CODING_SUPPORTED 1\n#define MEM_SRCDST_SUPPORTED  1\n"
                     "/* #undef WITH_SIMD */\n#ifndef BITS_IN_JSAMPLE\n#define BITS_IN_JSAMPLE  8\n#endif\n/* #undef RIGHT_SHIFT_IS_UNSIGNED */\n")
    # HIDDEN、INLINE 在 OpenCV 的 libjpeg-turbo CMakeLists 里没有设，configure_file 后是空的
    write_if_changed(genjpeg / "jconfigint.h",
                     f'#define BUILD  "opencv-{VERSION}-libjpeg-turbo"\n#define HIDDEN  \n#undef inline\n#define INLINE  \n#define THREAD_LOCAL  \n'
                     '#define PACKAGE_NAME  "libjpeg-turbo"\n#define VERSION  "3.0.3"\n#define SIZEOF_SIZE_T  8\n#define HAVE_BUILTIN_CTZL\n'
                     "/* #undef HAVE_INTRIN_H */\n#if defined(__has_attribute)\n#if __has_attribute(fallthrough)\n"
                     "#define FALLTHROUGH  __attribute__((fallthrough));\n#else\n#define FALLTHROUGH\n#endif\n#else\n#define FALLTHROUGH\n#endif\n"
                     "#ifndef BITS_IN_JSAMPLE\n#define BITS_IN_JSAMPLE  8\n#endif\n#undef C_ARITH_CODING_SUPPORTED\n#undef D_ARITH_CODING_SUPPORTED\n"
                     "#undef WITH_SIMD\n#if BITS_IN_JSAMPLE == 8\n#define C_ARITH_CODING_SUPPORTED 1\n#define D_ARITH_CODING_SUPPORTED 1\n#endif\n")
    jv = (jt / "jversion.h.in").read_text().replace("@COPYRIGHT_YEAR@", "1991-2024")
    write_if_changed(genjpeg / "jversion.h", jv)

    # ---- 各模块：分派声明、OpenCL 空头文件、core 的 version_string.inc
    clang = sh(["xcrun", "-f", "clang"])
    clangxx = sh(["xcrun", "-f", "clang++"])
    cc_ver = sh([clang, "--version"]).splitlines()[0]
    for m in MODULES + ["imgcodecs"]:
        mdir = src / "modules" / m
        bdir = build / "modules" / m
        for name, opts in dispatched_files(mdir / "CMakeLists.txt"):
            write_if_changed(bdir / f"{name}.simd_declarations.hpp", simd_declarations(mdir / "src", name, opts))
        if (mdir / "src" / "opencl").is_dir():
            write_if_changed(bdir / f"opencl_kernels_{m}.hpp", opencl_stub(m))
    info = (f"General configuration for OpenCV {VERSION} (PropScan app/PropScan/tools/build_opencv.sh) =====\n"
            f"  Built without CMake; config headers written by build_opencv_gen.py\n"
            f"  C++ Compiler: {cc_ver}\n  C++ flags (Release): {' '.join(x for x in COMMON_FLAGS + CXX_FLAGS if not x.startswith('-ffile-prefix-map'))}\n"
            f"  CPU/HW features: Baseline: {' '.join(CPU_BASELINE)}; Dispatched: {' '.join(CPU_DISPATCH)} (0 files)\n"
            f"  Modules: {' '.join(MODULES)} (+ imgcodecs/libjpeg-turbo 3.0.3 without SIMD for the macOS replay test only)\n"
            f"  Custom HAL: carotene (ver 0.0.1)\n  Parallel framework: GCD\n  Lapack: Accelerate (legacy CLAPACK interface)\n"
            f"  OpenCL: NO; Trace: NO; Algorithm Hint: ALGO_HINT_ACCURATE\n")
    write_if_changed(build / "modules" / "core" / "version_string.inc",
                     "\n".join('"' + line.replace("\\", "\\\\").replace('"', '\\"') + '\\n"' for line in info.splitlines()) + "\n")

    # ---- 公开头文件（xcframework 的 Headers）
    hdr = build / "headers"
    if hdr.exists():
        shutil.rmtree(hdr)
    for m in MODULES:
        shutil.copytree(src / "modules" / m / "include", hdr, dirs_exist_ok=True)
    shutil.copy(gen / "opencv2" / "opencv_modules.hpp", hdr / "opencv2" / "opencv_modules.hpp")

    # ---- Makefile
    rules, libs = [], []
    info_lines = [info, f"source: {src}"]
    for p in plats:
        sdk_name, target, extra = PLATFORMS[p]
        sdk = sh(["xcrun", "--sdk", sdk_name, "--show-sdk-path"])
        info_lines.append(f"{p}: SDK {sdk}, -target {target} {' '.join(extra)}")
        base = COMMON_FLAGS + ["-target", target, "-isysroot", sdk] + extra
        objs_main, objs_replay = [], []

        def add(srcfile: Path, obj: Path, compiler, flags, bucket):
            rules.append(f"{obj}: {srcfile}\n\t@mkdir -p {obj.parent}\n\t{compiler} {' '.join(flags)} -MMD -MP -c {srcfile} -o {obj}\n")
            bucket.append(obj)

        for m in MODULES + (["imgcodecs"] if p == "macos" else []):
            mdir = src / "modules" / m
            incs = [f"-I{build / ('gen_imgcodecs' if m == 'imgcodecs' else 'gen')}", f"-I{gen}", f"-I{mdir / 'include'}", f"-I{mdir / 'src'}",
                    f"-I{build / 'modules' / m}"] + [f"-I{src / 'modules' / d / 'include'}" for d in DEPS[m]]
            flags = base + CXX_FLAGS + MODULE_DEFS + incs
            if m == "imgcodecs":
                names = ["loadsave.cpp", "utils.cpp", "bitstrm.cpp", "rgbe.cpp", "exif.cpp"] + sorted(x.name for x in (mdir / "src").glob("grfmt*.cpp"))
                files = [mdir / "src" / n for n in names]
                flags = flags + [f"-I{genjpeg}", f"-I{jt / 'src'}"]
                bucket = objs_replay
            else:
                # ocv_glob_module_sources：src/ 下全部 .cpp（递归）；再按 ocv_compiler_optimization_process_sources
                # 去掉 name.<优化>.cpp 里优化不在基线或分派里的（avx2、sse4_1、lasx 等）
                files = [f for f in sorted((mdir / "src").rglob("*.cpp")) if keep_source(f.name)]
                bucket = objs_main
            for f in files:
                rel = str(f.relative_to(mdir / "src")).replace("/", "__")
                add(f, build / p / "obj" / m / (rel[:-4] + ".o"), clangxx, flags, bucket)
        # carotene（3rdparty/carotene/CMakeLists.txt 与 hal/CMakeLists.txt）
        cflags = base + CXX_FLAGS + ["-fwrapv", "-DCAROTENE_NS=carotene_o4t", "-DWITH_NEON", f"-I{car / 'include'}"]
        for f in sorted((car / "src").glob("*.cpp")):
            add(f, build / p / "obj" / "carotene" / (f.stem + ".o"), clangxx, cflags, objs_main)
        lib = build / p / "libopencv2.a"
        rules.append(f"{lib}: {' '.join(map(str, objs_main))}\n\trm -f {lib}\n\txcrun libtool -static -no_warning_for_no_symbols -o {lib} $^\n")
        libs.append(lib)
        if p == "macos":
            jflags = base + ["-std=gnu99", "-DNO_GETENV", "-DNO_PUTENV", f"-I{genjpeg}", f"-I{jt / 'src'}"]
            for bits, names in ((8, JPEG8), (12, JPEG12), (16, JPEG16)):
                for n in names:
                    fl = jflags + ([f"-DBITS_IN_JSAMPLE={bits}"] if bits != 8 else [])
                    add(jt / "src" / n, build / p / "obj" / f"jpeg{bits}" / (n[:-2] + ".o"), clang, fl, objs_replay)
            rl = build / p / "libopencv_replay_imgcodecs.a"
            rules.append(f"{rl}: {' '.join(map(str, objs_replay))}\n\trm -f {rl}\n\txcrun libtool -static -no_warning_for_no_symbols -o {rl} $^\n")
            libs.append(rl)
    mk = ["# 自动生成（build_opencv_gen.py），不要手改", "all: " + " ".join(map(str, libs)), ""] + rules
    mk.append("-include $(shell find " + str(build) + " -name '*.d' 2>/dev/null)\n")
    write_if_changed(build / "build.mk", "\n".join(mk))
    (build / "build_info.txt").write_text("\n".join(info_lines) + "\n")
    n_obj = sum(1 for r in rules if r.endswith(".o\n"))
    print(f"生成完成：{len(rules)} 条规则，平台 {' '.join(plats)}")


if __name__ == "__main__":
    main()
