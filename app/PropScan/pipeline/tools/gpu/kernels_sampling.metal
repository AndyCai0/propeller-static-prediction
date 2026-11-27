// PropScan 桌面板模式重解的 GPU 内核（2026-09-24，试验）：带符号距离图、截面雕刻 / 粗外形的第 k 小、逐帧取样。
//
// 与 Python CPU 路径（propscan/silhouette.py、tabletop.py）逐位对得上的约定：
// 1. 距离图复现 cv2.distanceTransform(DIST_L2, 5)（OpenCV 4.11 distransform.cpp 的 distanceTransform_5x5）：
//    定点 16 位，横竖 65536、对角 91750、日字 143976，边界与上限 DIST_MAX = UINT_MAX - 143976，前向一遍、后向一遍；
//    整数最小值运算与顺序无关，所以每行的"左邻/右邻"递推改成线程组内的并行前缀最小（带饱和加法），结果与逐像素顺序算相同。
//    输出 float(t) * 2^-16，物体内 d - 0.5，物体外 -(d - 0.5)（silhouette.signed_distance_px）。
// 2. 双线性取样复现 cv2.remap(float32 图, float32 坐标, INTER_LINEAR, BORDER_REPLICATE)：
//    坐标乘 32 按"四舍六入五成双"取整（1/32 像素），权重 (1-fy)(1-fx) 等，四个邻点按
//    fma(v3,w3, fma(v2,w2, fma(v0,w0, v1*w1))) 求和（与 OpenCV 4.11 在 arm64 上的结果逐位相同，见 REPORT）；
//    任一邻点为 NaN 结果为 NaN。不用硬件采样器。
// 3. 投影在 CPU 上是 float64，这里用双单精度（两个 float 表示一个数，约 48 位有效位）算，最后按 float32 舍入，
//    与 numpy 的 float64 结果转 float32 在极少数恰好落在舍入边界的点上才可能不同。
// 编译时必须关掉快速数学（Swift 端 mathMode = .safe）：双单精度的误差项和 NaN 判断依赖 IEEE 语义。
// 只用 Metal 标准库，iOS 与 macOS 相同。

#include <metal_stdlib>
using namespace metal;

// ------------------------------------------------------------------ 双单精度
struct df { float hi; float lo; };

static inline df df_make(float2 v) { df r; r.hi = v.x; r.lo = v.y; return r; }
static inline df two_sum(float a, float b) { float s = a + b; float bb = s - a; float e = (a - (s - bb)) + (b - bb); df r; r.hi = s; r.lo = e; return r; }
static inline df quick_two_sum(float a, float b) { float s = a + b; float e = b - (s - a); df r; r.hi = s; r.lo = e; return r; }
static inline df df_add(df a, df b) {
    df s = two_sum(a.hi, b.hi);
    df t = two_sum(a.lo, b.lo);
    s.lo += t.hi;
    s = quick_two_sum(s.hi, s.lo);
    s.lo += t.lo;
    return quick_two_sum(s.hi, s.lo);
}
static inline df df_neg(df a) { df r; r.hi = -a.hi; r.lo = -a.lo; return r; }
static inline df df_sub(df a, df b) { return df_add(a, df_neg(b)); }
static inline df df_mul(df a, df b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p);
    e = fma(a.hi, b.lo, e);
    e = fma(a.lo, b.hi, e);
    return quick_two_sum(p, e);
}
static inline df df_mul_f(df a, float b) {
    float p = a.hi * b;
    float e = fma(a.hi, b, -p);
    e = fma(a.lo, b, e);
    return quick_two_sum(p, e);
}
static inline df df_div(df a, df b) {
    float q1 = a.hi / b.hi;
    df r = df_sub(a, df_mul_f(b, q1));
    float q2 = r.hi / b.hi;
    r = df_sub(r, df_mul_f(b, q2));
    float q3 = r.hi / b.hi;
    df q = quick_two_sum(q1, q2);
    df c; c.hi = q3; c.lo = 0.0f;
    return df_add(q, c);
}
// a > c（c 是可精确表示的 float）
static inline bool df_gt(df a, float c) { return a.hi > c || (a.hi == c && a.lo > 0.0f); }
static inline bool df_ge(df a, float c) { return a.hi > c || (a.hi == c && a.lo >= 0.0f); }
static inline bool df_le(df a, float c) { return a.hi < c || (a.hi == c && a.lo <= 0.0f); }

// ------------------------------------------------------------------ 视角（取样用）
// 与 gpu_server.swift 里 writeSampleView 的字节布局一致：共 168 字节。
struct SampleView {
    device const float* sdf;   // rect 里的距离图，W*H，行优先
    int w, h;                  // 逻辑数组尺寸（边缘裁掉与 BORDER_REPLICATE 按它算）
    int X0, Y0, W, H;          // rect：逻辑坐标 [X0, X0+W) × [Y0, Y0+H) 有数据，其余为 NaN
    int pad0, pad1;
    float2 M[12];              // 点坐标 → 相机坐标（mm）的 3×4 变换，行优先，双单精度
    float2 K[4];               // fx, fy, cx, cy
};

static inline float texel(device const SampleView& v, int x, int y) {
    if (x < v.X0 || y < v.Y0 || x >= v.X0 + v.W || y >= v.Y0 + v.H) return NAN;
    return v.sdf[(y - v.Y0) * v.W + (x - v.X0)];
}

// cv2.remap(INTER_LINEAR, BORDER_REPLICATE) 在 (uf, vf) 处的值
static inline float remap_bilinear(device const SampleView& v, float uf, float vf) {
    int sx = int(rint(uf * 32.0f));
    int sy = int(rint(vf * 32.0f));
    int ix = sx >> 5, iy = sy >> 5;
    float fx = float(sx & 31) * 0.03125f;
    float fy = float(sy & 31) * 0.03125f;
    float w0 = (1.0f - fy) * (1.0f - fx);
    float w1 = (1.0f - fy) * fx;
    float w2 = fy * (1.0f - fx);
    float w3 = fy * fx;
    int x0 = clamp(ix, 0, v.w - 1), x1 = clamp(ix + 1, 0, v.w - 1);
    int y0 = clamp(iy, 0, v.h - 1), y1 = clamp(iy + 1, 0, v.h - 1);
    float v0 = texel(v, x0, y0), v1 = texel(v, x1, y0), v2 = texel(v, x0, y1), v3 = texel(v, x1, y1);
    float r = v1 * w1;
    r = fma(v0, w0, r);
    r = fma(v2, w2, r);
    r = fma(v3, w3, r);
    return r;
}

// 点（双单精度）投到一个视角。返回是否"看得到"（z>1、离画面边不少于 em 像素），并给出 float32 坐标与 z。
static inline bool project(device const SampleView& v, df px, df py, df pz, int em, thread float& uf, thread float& vf, thread df& z) {
    df x = df_add(df_add(df_add(df_mul(df_make(v.M[0]), px), df_mul(df_make(v.M[1]), py)), df_mul(df_make(v.M[2]), pz)), df_make(v.M[3]));
    df y = df_add(df_add(df_add(df_mul(df_make(v.M[4]), px), df_mul(df_make(v.M[5]), py)), df_mul(df_make(v.M[6]), pz)), df_make(v.M[7]));
    z = df_add(df_add(df_add(df_mul(df_make(v.M[8]), px), df_mul(df_make(v.M[9]), py)), df_mul(df_make(v.M[10]), pz)), df_make(v.M[11]));
    if (!df_gt(z, 1.0f)) return false;
    df u = df_add(df_div(df_mul(df_make(v.K[0]), x), z), df_make(v.K[2]));
    df w = df_add(df_div(df_mul(df_make(v.K[1]), y), z), df_make(v.K[3]));
    float lo = float(em);
    float hiu = float(v.w - 1 - em), hiv = float(v.h - 1 - em);
    if (!(df_ge(u, lo) && df_le(u, hiu) && df_ge(w, lo) && df_le(w, hiv))) return false;
    uf = u.hi;
    vf = w.hi;
    return true;
}

// ------------------------------------------------------------------ 截面雕刻 / 粗外形：每点所有视角里第 k 小的值与看到的视角数
#define KMAX 64

struct CarveArgs {
    uint n;        // 点数
    uint nx, ny, nz;
    uint nviews;
    uint k;        // 取第 k 小（从 0 数）；k < KMAX
    int em;        // 离画面边的像素数
    uint mode;     // 0 = 网格 (xs, ys, zs)，下标 (iz*nx + ix)*ny + iy；1 = 点列表 pts[n*3]
};

kernel void carve_kth(constant CarveArgs& a [[buffer(0)]],
                      device const SampleView* views [[buffer(1)]],
                      device const float2* xs [[buffer(2)]],
                      device const float2* ys [[buffer(3)]],
                      device const float2* zs [[buffer(4)]],
                      device const float2* pts [[buffer(5)]],
                      device float* out_kth [[buffer(6)]],
                      device int* out_seen [[buffer(7)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= a.n) return;
    df px, py, pz;
    if (a.mode == 0) {
        uint nxy = a.nx * a.ny;
        uint iz = gid / nxy, rem = gid % nxy;
        uint ix = rem / a.ny, iy = rem % a.ny;
        px = df_make(xs[ix]); py = df_make(ys[iy]); pz = df_make(zs[iz]);
    } else {
        px = df_make(pts[3 * gid]); py = df_make(pts[3 * gid + 1]); pz = df_make(pts[3 * gid + 2]);
    }
    float best[KMAX];
    uint cnt = 0, keep = a.k + 1;
    int seen = 0;
    for (uint vi = 0; vi < a.nviews; ++vi) {
        device const SampleView& v = views[vi];
        float uf, vf; df z;
        if (!project(v, px, py, pz, a.em, uf, vf, z)) continue;
        float s = remap_bilinear(v, uf, vf);
        if (!isfinite(s)) continue;
        seen += 1;
        // 保留最小的 keep 个值，升序
        if (cnt < keep) {
            uint j = cnt++;
            while (j > 0 && best[j - 1] > s) { best[j] = best[j - 1]; --j; }
            best[j] = s;
        } else if (s < best[keep - 1]) {
            uint j = keep - 1;
            while (j > 0 && best[j - 1] > s) { best[j] = best[j - 1]; --j; }
            best[j] = s;
        }
    }
    out_kth[gid] = (cnt >= keep) ? best[a.k] : INFINITY;
    out_seen[gid] = seen;
}

// ------------------------------------------------------------------ 逐视角取样：值（看不到为 NaN）与每像素的物方尺寸（mm/像素）
struct SampleArgs { uint n; uint nviews; int em; uint pad; };

kernel void sample_views(constant SampleArgs& a [[buffer(0)]],
                         device const SampleView* views [[buffer(1)]],
                         device const float2* pts [[buffer(2)]],
                         device float* out_val [[buffer(3)]],
                         device float* out_mm [[buffer(4)]],
                         uint2 gid [[thread_position_in_grid]]) {
    uint i = gid.x, vi = gid.y;
    if (i >= a.n || vi >= a.nviews) return;
    device const SampleView& v = views[vi];
    df px = df_make(pts[3 * i]), py = df_make(pts[3 * i + 1]), pz = df_make(pts[3 * i + 2]);
    float uf = 0.0f, vf = 0.0f; df z;
    bool ok = project(v, px, py, pz, a.em, uf, vf, z);
    float s = NAN;
    if (ok) s = remap_bilinear(v, uf, vf);
    // _sample_view：zz = z（z > 1 时）否则 1，返回 float32(zz / fx)；与边缘裁掉无关
    df zz = z;
    if (!df_gt(z, 1.0f)) { zz.hi = 1.0f; zz.lo = 0.0f; }
    df mm = df_div(zz, df_make(v.K[0]));
    out_val[vi * a.n + i] = s;
    out_mm[vi * a.n + i] = mm.hi;
}

// ------------------------------------------------------------------ 距离图
constant uint HV = 65536u;
constant uint DG = 91750u;
constant uint LG = 143976u;
constant uint DIST_MAX = 0xFFFFFFFFu - 143976u;
#define MAXC 8

// 与 gpu_server.swift 里 writeBuildItem 的字节布局一致：共 72 字节。
struct BuildItem {
    device const uchar* maskbits;   // np.packbits(rect 掩码)，行优先，高位在前
    device const uchar* unkbits;    // 同上，"不知道"的区域
    device uchar* m8;               // 解包后的掩码（切掉 cut 区域），W*H
    device uint* t;                 // 距离图缓冲（先当 uint 用，最后原地改成 float）
    device atomic_uint* area;       // 掩码像素数
    int W, H, X0, Y0;               // rect
    int w, h;                       // 逻辑尺寸
    int cut, nanr;                  // 区域描述在 spec 缓冲里的起点（int 下标），-1 = 没有
};

// 区域：一个凸多边形在画面里填出的像素（cv2.fillConvexPoly，已裁到逻辑画面内），再用 (2k+1) 行的椭圆结构元膨胀（cv2.dilate）。
// 按行存成若干段 [xl, xr]。spec[o..]：y0, nrows, xmin, xmax, k, hw[2k+1], rowstart[nrows+1], 然后各段 (xl, xr)。
// 第 r 行（画面行 y0 + r）的段是下标 rowstart[r] .. rowstart[r+1]-1。
static inline bool in_region(device const int* spec, int o, int x, int y) {
    int y0 = spec[o], nrows = spec[o + 1], xmin = spec[o + 2], xmax = spec[o + 3], k = spec[o + 4];
    if (y < y0 - k || y > y0 + nrows - 1 + k || x < xmin - k || x > xmax + k) return false;
    int hwo = o + 5;
    int rso = hwo + 2 * k + 1;
    int ro = rso + nrows + 1;
    for (int dy = -k; dy <= k; ++dy) {
        int r = y + dy - y0;
        if (r < 0 || r >= nrows) continue;
        int hw = spec[hwo + dy + k];
        for (int q = spec[rso + r]; q < spec[rso + r + 1]; ++q) {
            int xl = spec[ro + 2 * q], xr = spec[ro + 2 * q + 1];
            if (xl <= x + hw && xr >= x - hw) return true;
        }
    }
    return false;
}

static inline bool bit_at(device const uchar* bits, uint idx) { return (bits[idx >> 3] >> (7u - (idx & 7u))) & 1u; }

kernel void prep_mask(device const BuildItem* items [[buffer(0)]],
                      device const int* spec [[buffer(1)]],
                      constant uint& item [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    device const BuildItem& it = items[item];
    bool inside = gid.x < uint(it.W) && gid.y < uint(it.H);
    uint on = 0;
    if (inside) {
        uint idx = gid.y * uint(it.W) + gid.x;
        bool m = bit_at(it.maskbits, idx);
        if (m && it.cut >= 0 && in_region(spec, it.cut, int(gid.x) + it.X0, int(gid.y) + it.Y0)) m = false;
        it.m8[idx] = m ? 1 : 0;
        on = m ? 1u : 0u;
    }
    uint tot = simd_sum(on);
    if (lane == 0 && tot > 0) atomic_fetch_add_explicit(it.area, tot, memory_order_relaxed);
}

static inline uint sat_add(uint x, uint h) { return (x > DIST_MAX - h) ? DIST_MAX : x + h; }

struct Seg { uint A; uint len; };
static inline Seg seg_id() { Seg s; s.A = DIST_MAX; s.len = 0; return s; }
// a 在前、b 在后（按扫描方向）
static inline Seg seg_combine(Seg a, Seg b) { Seg r; r.A = min(b.A, sat_add(a.A, b.len * HV)); r.len = a.len + b.len; return r; }

// 线程组内的前缀（exclusive），两组段（din、dout）一起算：forward = true 时按线程号从小到大，否则从大到小。
// 所有线程都要调用（内部有线程组栅栏）；simd 洗牌只在整组一致的分支里用。
static inline Seg sh_up(Seg s, ushort off) { Seg o; o.A = simd_shuffle_up(s.A, off); o.len = simd_shuffle_up(s.len, off); return o; }
static inline Seg sh_down(Seg s, ushort off) { Seg o; o.A = simd_shuffle_down(s.A, off); o.len = simd_shuffle_down(s.len, off); return o; }

static inline void simd_scan2(thread Seg& a, thread Seg& b, thread Seg& ea, thread Seg& eb, bool forward, uint lane) {
    for (ushort off = 1; off < 32; off <<= 1) {
        if (forward) {
            Seg oa = sh_up(a, off), ob = sh_up(b, off);
            if (lane >= off) { a = seg_combine(oa, a); b = seg_combine(ob, b); }
        } else {
            Seg oa = sh_down(a, off), ob = sh_down(b, off);
            if (lane + off < 32) { a = seg_combine(oa, a); b = seg_combine(ob, b); }
        }
    }
    if (forward) { ea = sh_up(a, 1); eb = sh_up(b, 1); if (lane == 0) { ea = seg_id(); eb = seg_id(); } }
    else { ea = sh_down(a, 1); eb = sh_down(b, 1); if (lane == 31) { ea = seg_id(); eb = seg_id(); } }
}

static inline void tg_exclusive2(Seg mineA, Seg mineB, thread Seg& outA, thread Seg& outB, bool forward,
                                 uint lane, uint sg, uint nsg, threadgroup uint* sh) {
    // sh: 4 × 32 个 uint（A 段的 A、len，B 段的 A、len）
    Seg a = mineA, b = mineB, ea, eb;
    simd_scan2(a, b, ea, eb, forward, lane);
    uint last = forward ? 31u : 0u;
    if (lane == last) { sh[sg] = a.A; sh[32 + sg] = a.len; sh[64 + sg] = b.A; sh[96 + sg] = b.len; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Seg ga = seg_id(), gb = seg_id();
    if (sg == 0) {
        Seg ta = seg_id(), tb = seg_id();
        if (lane < nsg) { ta.A = sh[lane]; ta.len = sh[32 + lane]; tb.A = sh[64 + lane]; tb.len = sh[96 + lane]; }
        simd_scan2(ta, tb, ga, gb, forward, lane);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane < nsg) { sh[lane] = ga.A; sh[32 + lane] = ga.len; sh[64 + lane] = gb.A; sh[96 + lane] = gb.len; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    Seg pa, pb;
    pa.A = sh[sg]; pa.len = sh[32 + sg]; pb.A = sh[64 + sg]; pb.len = sh[96 + sg];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    outA = seg_combine(pa, ea);
    outB = seg_combine(pb, eb);
}

// 读邻点：din 用 m ? t : 0，dout 用 m ? 0 : t。
// rect 外面、逻辑数组里面的像素（左上角对齐时 rect 左边、上边的两条带）在 CPU 路径里是掩码为 0 的真实像素：
// 对 din 是零点（值 0）；对 dout 记 DIST_MAX（掩码全在 rect 里，最短的倒角路径不会绕到 rect 外面）。
// 只需要 rect 外一两列 / 行：更远的零点沿坐标方向挪到这一列 / 行上距离不会变大。逻辑数组外面对两者都是 DIST_MAX（图像边界）。
static inline void nb(device const uchar* m8, device const uint* t, int W, int H, int X0, int Y0, int w, int h,
                      int y, int x, thread uint& vD, thread uint& vE) {
    if (x < 0 || y < 0 || x >= W || y >= H) {
        bool inLogical = (x + X0 >= 0) && (y + Y0 >= 0) && (x + X0 < w) && (y + Y0 < h);
        vD = inLogical ? 0u : DIST_MAX;
        vE = DIST_MAX;
        return;
    }
    uint idx = uint(y * W + x);
    uint tv = t[idx];
    bool m = m8[idx] != 0;
    vD = m ? tv : 0u;
    vE = m ? 0u : tv;
}

// 一个线程组算一个视角的两张倒角距离图（物体内 din、物体外 dout），存在同一个 uint 缓冲里：t = m ? din : dout。
kernel void chamfer5(device const BuildItem* items [[buffer(0)]],
                     uint tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint tpt [[threads_per_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint nsg [[simdgroups_per_threadgroup]]) {
    device const BuildItem& it = items[tg];
    const int W = it.W, H = it.H, X0 = it.X0, Y0 = it.Y0, wl = it.w, hl = it.h;
    device const uchar* m8 = it.m8;
    device uint* t = it.t;
    threadgroup uint sh[128];
    const int C = (W + int(tpt) - 1) / int(tpt);
    const int j0 = int(tid) * C;
    const int j1 = min(j0 + C, W);
    const int cnt = max(j1 - j0, 0);
    uint LD[MAXC], LE[MAXC];
    // 前向：从上到下，每行从左到右
    for (int i = 0; i < H; ++i) {
        for (int c = 0; c < cnt; ++c) {
            int p = j0 + c;
            uint idx = uint(i * W + p);
            bool m = m8[idx] != 0;
            uint cD = DIST_MAX, cE = DIST_MAX, vD, vE;
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 2, p - 1, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 2, p + 1, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 1, p - 2, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 1, p - 1, vD, vE); cD = min(cD, sat_add(vD, DG)); cE = min(cE, sat_add(vE, DG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 1, p, vD, vE);     cD = min(cD, sat_add(vD, HV)); cE = min(cE, sat_add(vE, HV));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 1, p + 1, vD, vE); cD = min(cD, sat_add(vD, DG)); cE = min(cE, sat_add(vE, DG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i - 1, p + 2, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            uint iD = m ? cD : 0u, iE = m ? 0u : cE;
            if (c == 0) { LD[c] = iD; LE[c] = iE; }
            else { LD[c] = min(iD, sat_add(LD[c - 1], HV)); LE[c] = min(iE, sat_add(LE[c - 1], HV)); }
        }
        Seg sD, sE;
        if (cnt > 0) { sD.A = LD[cnt - 1]; sD.len = uint(cnt); sE.A = LE[cnt - 1]; sE.len = uint(cnt); }
        else { sD = seg_id(); sE = seg_id(); }
        Seg xD, xE;
        tg_exclusive2(sD, sE, xD, xE, true, lane, sg, nsg, sh);
        // 行左端外面那一列（第 -1 列）：在逻辑数组里时对 din 是零点
        Seg bL; bL.A = (X0 >= 1) ? 0u : DIST_MAX; bL.len = 0;
        xD = seg_combine(bL, xD);
        for (int c = 0; c < cnt; ++c) {
            int p = j0 + c;
            uint idx = uint(i * W + p);
            bool m = m8[idx] != 0;
            uint D = min(LD[c], sat_add(xD.A, uint(c + 1) * HV));
            uint E = min(LE[c], sat_add(xE.A, uint(c + 1) * HV));
            t[idx] = m ? D : E;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
    // 后向：从下到上，每行从右到左
    for (int i = H - 1; i >= 0; --i) {
        for (int c = cnt - 1; c >= 0; --c) {
            int p = j0 + c;
            uint idx = uint(i * W + p);
            bool m = m8[idx] != 0;
            uint tf = t[idx];
            uint cD = m ? tf : 0u, cE = m ? 0u : tf, vD, vE;
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 2, p + 1, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 2, p - 1, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 1, p + 2, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 1, p + 1, vD, vE); cD = min(cD, sat_add(vD, DG)); cE = min(cE, sat_add(vE, DG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 1, p, vD, vE);     cD = min(cD, sat_add(vD, HV)); cE = min(cE, sat_add(vE, HV));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 1, p - 1, vD, vE); cD = min(cD, sat_add(vD, DG)); cE = min(cE, sat_add(vE, DG));
            nb(m8, t, W, H, X0, Y0, wl, hl, i + 1, p - 2, vD, vE); cD = min(cD, sat_add(vD, LG)); cE = min(cE, sat_add(vE, LG));
            uint iD = m ? cD : 0u, iE = m ? 0u : cE;
            if (c == cnt - 1) { LD[c] = iD; LE[c] = iE; }
            else { LD[c] = min(iD, sat_add(LD[c + 1], HV)); LE[c] = min(iE, sat_add(LE[c + 1], HV)); }
        }
        Seg sD, sE;
        if (cnt > 0) { sD.A = LD[0]; sD.len = uint(cnt); sE.A = LE[0]; sE.len = uint(cnt); }
        else { sD = seg_id(); sE = seg_id(); }
        // 这一行的读都做完了才能写（邻线程读的是下面两行，不是这一行；这一行只由本线程写）
        Seg xD, xE;
        tg_exclusive2(sD, sE, xD, xE, false, lane, sg, nsg, sh);
        // 行右端外面那一列（第 W 列）：在逻辑数组里时对 din 是零点
        Seg bR; bR.A = (X0 + W < wl) ? 0u : DIST_MAX; bR.len = 0;
        xD = seg_combine(bR, xD);
        for (int c = cnt - 1; c >= 0; --c) {
            int p = j0 + c;
            uint idx = uint(i * W + p);
            bool m = m8[idx] != 0;
            uint D = min(LD[c], sat_add(xD.A, uint(cnt - c) * HV));
            uint E = min(LE[c], sat_add(xE.A, uint(cnt - c) * HV));
            t[idx] = m ? D : E;
        }
        threadgroup_barrier(mem_flags::mem_device);
    }
}

// uint 距离 → 带符号距离（float，原地）；unknown 与 nan 区域置 NaN
kernel void finish_sdf(device const BuildItem* items [[buffer(0)]],
                       device const int* spec [[buffer(1)]],
                       constant uint& item [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    device const BuildItem& it = items[item];
    if (gid.x >= uint(it.W) || gid.y >= uint(it.H)) return;
    uint idx = gid.y * uint(it.W) + gid.x;
    uint tv = it.t[idx];
    float d = float(tv) * (1.0f / 65536.0f);
    float s = (it.m8[idx] != 0) ? (d - 0.5f) : -(d - 0.5f);
    if (bit_at(it.unkbits, idx)) s = NAN;
    else if (it.nanr >= 0 && in_region(spec, it.nanr, int(gid.x) + it.X0, int(gid.y) + it.Y0)) s = NAN;
    device float* f = (device float*)it.t;
    f[idx] = s;
}

// 已有距离图里一块区域置 NaN（apply_support_mask）
kernel void nan_region(device const BuildItem* items [[buffer(0)]],
                       device const int* spec [[buffer(1)]],
                       constant uint& item [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]]) {
    device const BuildItem& it = items[item];
    if (gid.x >= uint(it.W) || gid.y >= uint(it.H)) return;
    if (in_region(spec, it.nanr, int(gid.x) + it.X0, int(gid.y) + it.Y0)) {
        device float* f = (device float*)it.t;
        f[gid.y * uint(it.W) + gid.x] = NAN;
    }
}
