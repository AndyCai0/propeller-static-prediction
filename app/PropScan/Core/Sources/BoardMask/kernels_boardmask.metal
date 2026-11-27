// 板判据掩码（propscan/board_mask.py 的 occlusion_mask）逐像素部分的 GPU 内核。
//
// 由 board_mask_server.swift 在运行时读入、用 MTLDevice.makeLibrary(source:) 编译（编译选项 mathMode = .safe、
// mathFloatingPointFunctions = .precise）；以后可原样放进 iOS 的 Xcode 工程。只用 Metal 标准库，不用 MPS。
//
// 与 CPU 版逐像素一致的做法：
// - 浮点运算按 numpy float32 的顺序写，关掉乘加合并（下面的 pragma），开方与除法用精确版：
//   2026-09-24 在 M1 Max 上核对过 100 万组随机数，sqrt、除法、a*b+c、三项平方和开方与 numpy 逐位相同。
// - 形态学（膨胀、腐蚀、闭开运算）按 OpenCV 的椭圆结构元逐行半宽表做，结构元由 Python 端用
//   cv2.getStructuringElement 生成后传入；图外像素按 OpenCV 缺省（膨胀时不算、腐蚀时不影响）。
// - 盒式滤波（cv2.blur，边界 REFLECT_101）：OpenCV 对 float32 用 double 累加，这里用两个 float 表示的
//   "双单精度"累加（误差约 1e-14），最后乘 1/窗口面积并舍入到 float，与 OpenCV 只在舍入边界上相差。
// - 颜色中位数：输入是 uint8 高斯模糊后的整数值，中位数用 256 格直方图求，与 np.median 相同。
// - 距离变换：OpenCV 3×3、5×5 倒角距离的定点整数结果，按"每行水平最近的种子点"逐行取最小复现（见 bm_row_min）。
// 离线编译（Xcode）须加 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise，缺省的 fast 模式开方、除法不逐位相同。
//
// 类别编号与 board_mask.py 相同：OUTSIDE 0, BEZEL 1, SCREEN_BG 2, WHITE 3, BLACK 4, SCREEN_CORNER 5, OUTER_CORNER 6, SIDE 7。
// 颜色模型的四个类按 ci 编号：0 BEZEL、1 SCREEN_BG、2 WHITE、3 BLACK（与 board_mask.py 里 members 的顺序相同）。
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp contract(off)

constant uchar L_OUTSIDE = 0, L_BEZEL = 1, L_SCREEN_BG = 2, L_WHITE = 3, L_BLACK = 4, L_OUTER_CORNER = 6, L_SIDE = 7;

// ------------------------------------------------------------------ 形态学
// 每个像素到同一行里最近的"选中"像素的水平距离（最多查 R，查不到记 R+1）。
// 选中：(setmask >> src[x]) & 1。src 取值须小于 32（类别图 0..7，0/1 掩码）。图外像素不算选中。
// P: w, h, setmask, R
kernel void bm_hdist(device const uchar* src [[buffer(0)]], device ushort* H [[buffer(1)]],
                     constant uint* P [[buffer(2)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1], setmask = P[2], R = P[3];
    if (g.x >= w || g.y >= h) return;
    device const uchar* row = src + g.y * w;
    const int x = int(g.x), iw = int(w);
    ushort out = ushort(R + 1);
    for (int k = 0; k <= int(R); ++k) {
        const int xl = x - k, xr = x + k;
        bool s = false;
        if (xl >= 0) { const uint v = row[xl]; s = v < 32 && ((setmask >> v) & 1u); }
        if (!s && xr < iw) { const uint v = row[xr]; s = v < 32 && ((setmask >> v) & 1u); }
        if (s) { out = ushort(k); break; }
    }
    H[g.y * w + g.x] = out;
}

// 竖直方向：结构元第 dy 行的半宽为 tab[dy + r]，某一行 H ≤ 半宽即命中（二值膨胀）。
// usezone 时按 zone（0/1/2）选三个结构元之一（board_mask.py 里 dilate() 的分区容差）。
// invert：输出取反（腐蚀 = 对补集膨胀再取反）。outbit 为 0 时输出 0/1 字节，否则只改这一位。
// P: w, h, usezone, invert, outbit, r0, r1, r2, off0, off1, off2
kernel void bm_vdilate(device const ushort* H [[buffer(0)]], device const uchar* zone [[buffer(1)]], device uchar* out [[buffer(2)]],
                       constant uint* P [[buffer(3)]], constant int* T [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const uint i = g.y * w + g.x;
    const uint z = P[2] ? min(uint(zone[i]), 2u) : 0u;
    const int r = int(P[5 + z]);
    constant int* tab = T + P[8 + z];
    const int y = int(g.y);
    const int ylo = max(-r, -y), yhi = min(r, int(h) - 1 - y);
    bool hit = false;
    for (int dy = ylo; dy <= yhi; ++dy) {
        if (int(H[uint(y + dy) * w + g.x]) <= tab[dy + r]) { hit = true; break; }
    }
    if (P[3]) hit = !hit;
    const uint bit = P[4];
    if (bit == 0) out[i] = hit ? 1 : 0;
    else out[i] = uchar((uint(out[i]) & ~bit) | (hit ? bit : 0u));
}

// 多个掩码一起做（最多 8 个，来源同一张图）：取值 v（< 32）属于哪些掩码由 memb[v] 的各位给出。
// H8[i*8 + m] = 第 m 个掩码在同一行里最近的选中像素的水平距离（最多查 R，查不到记 R+1；R ≤ 254）。
// 与逐个掩码做 bm_hdist 的结果相同，只是每个像素只读一遍。线程内不用按下标访问的数组（会放进内存而变慢），用向量 select。
// P: w, h, R, nmask
inline bool4 bm_bits4(uint b) { return bool4((b & 1u) != 0u, (b & 2u) != 0u, (b & 4u) != 0u, (b & 8u) != 0u); }
inline uint bm_pack4(bool4 v) { return uint(v.x) | (uint(v.y) << 1) | (uint(v.z) << 2) | (uint(v.w) << 3); }

kernel void bm_hdist_multi(device const uchar* src [[buffer(0)]], device uchar4* H8 [[buffer(1)]], constant uint* P [[buffer(2)]],
                           constant uchar* memb [[buffer(3)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1], R = P[2], nm = P[3];
    if (g.x >= w || g.y >= h) return;
    device const uchar* row = src + g.y * w;
    const int x = int(g.x), iw = int(w);
    const uint all = (1u << nm) - 1u;
    uint found = 0;
    uchar4 lo = uchar4(uchar(R + 1)), hi = lo;
    for (int k = 0; k <= int(R) && found != all; ++k) {
        uint bits = 0;
        const int xl = x - k, xr = x + k;
        if (xl >= 0) { const uint v = row[xl]; if (v < 32) bits |= uint(memb[v]); }
        if (xr < iw) { const uint v = row[xr]; if (v < 32) bits |= uint(memb[v]); }
        const uint nw = bits & ~found & all;
        if (nw) {
            const uchar4 kk = uchar4(uchar(k));
            lo = select(lo, kk, bm_bits4(nw));
            hi = select(hi, kk, bm_bits4(nw >> 4));
            found |= nw;
        }
    }
    const uint i = g.y * w + g.x;
    H8[2 * i] = lo;
    H8[2 * i + 1] = hi;
}

// 多个掩码的竖直一步：同一次运算的掩码用同一个结构元（usezone 时按 zone 在三个里选），结果（invmask 的位取反）
// 写到 out 的 obit[k] 位。
// P: w, h, nmask, usezone, r0, r1, r2, off0, off1, off2, invmask, obit[8] (11..18)
kernel void bm_vdilate_multi(device const uchar4* H8 [[buffer(0)]], device const uchar* zone [[buffer(1)]], device uchar* out [[buffer(2)]],
                             constant uint* P [[buffer(3)]], constant int* T [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1], nm = P[2];
    if (g.x >= w || g.y >= h) return;
    const uint i = g.y * w + g.x;
    const uint z = P[3] ? min(uint(zone[i]), 2u) : 0u;
    const int r = int(P[4 + z]);
    constant int* tab = T + P[7 + z];
    const uint all = (1u << nm) - 1u;
    uint hit = 0;
    const int y = int(g.y);
    const int ylo = max(-r, -y), yhi = min(r, int(h) - 1 - y);
    for (int dy = ylo; dy <= yhi; ++dy) {
        const int t = tab[dy + r];
        if (t < 0) continue;
        const uint j = uint(y + dy) * w + g.x;
        const uchar4 tv = uchar4(uchar(min(t, 255)));
        hit |= bm_pack4(H8[2 * j] <= tv) | (bm_pack4(H8[2 * j + 1] <= tv) << 4);
        hit &= all;
        if (hit == all) break;
    }
    hit ^= P[10] & all;
    uint o = out[i];
    for (uint k = 0; k < nm; ++k) {
        const uint bit = P[11 + k];
        o = (o & ~bit) | (((hit >> k) & 1u) ? bit : 0u);
    }
    out[i] = uchar(o);
}

// ------------------------------------------------------------------ 暗区分档
// np.clip(np.digitize(d_bright, bins) - 1, 0, 11)，bins = [0,2,4,6,8,11,14,18,23,30,40,60,1e9]
kernel void bm_bidx(device const float* d [[buffer(0)]], device uchar* b [[buffer(1)]], constant uint* P [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= P[0]) return;
    const float x = d[gid];
    const float edges[13] = {0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 11.0f, 14.0f, 18.0f, 23.0f, 30.0f, 40.0f, 60.0f, 1e9f};
    int c = 0;
    for (int k = 0; k < 13; ++k) c += (edges[k] <= x) ? 1 : 0;
    b[gid] = uchar(clamp(c - 1, 0, 11));
}

// ------------------------------------------------------------------ uint8 高斯模糊（OpenCV 的逐位一致定点算法）
// cv2.GaussianBlur(uint8 BGR, (0, 0), 0.7)：5 抽头对称整数核 k0 k1 k2 k1 k0（和为 256，Python 端核对过），
// 水平一步保留全部小数位（最大 255·256，放得进 uint16），竖直一步后 (v + 2^15) >> 16；边界 REFLECT_101。
// P: w, h, k0, k1, k2
inline int bm_r101(int j, int n) { return j < 0 ? -j : (j >= n ? 2 * n - 2 - j : j); }

kernel void bm_gauss_h(device const uchar* src [[buffer(0)]], device ushort* tmp [[buffer(1)]], constant uint* P [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const int x = int(g.x), iw = int(w);
    device const uchar* row = src + g.y * w * 3;
    const uint a0 = uint(bm_r101(x - 2, iw)) * 3, a1 = uint(bm_r101(x - 1, iw)) * 3, a2 = uint(x) * 3;
    const uint a3 = uint(bm_r101(x + 1, iw)) * 3, a4 = uint(bm_r101(x + 2, iw)) * 3;
    const uint i = g.y * w + g.x;
    for (uint c = 0; c < 3; ++c) {
        const uint s = P[2] * (uint(row[a0 + c]) + uint(row[a4 + c])) + P[3] * (uint(row[a1 + c]) + uint(row[a3 + c])) + P[4] * uint(row[a2 + c]);
        tmp[3 * i + c] = ushort(s);
    }
}

kernel void bm_gauss_v(device const ushort* tmp [[buffer(0)]], device uchar* f [[buffer(1)]], constant uint* P [[buffer(2)]],
                       uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const int y = int(g.y), ih = int(h);
    const uint r0 = uint(bm_r101(y - 2, ih)) * w, r1 = uint(bm_r101(y - 1, ih)) * w, r2 = uint(y) * w;
    const uint r3 = uint(bm_r101(y + 1, ih)) * w, r4 = uint(bm_r101(y + 2, ih)) * w;
    const uint x = g.x;
    for (uint c = 0; c < 3; ++c) {
        const uint v = P[2] * (uint(tmp[3 * (r0 + x) + c]) + uint(tmp[3 * (r4 + x) + c])) + P[3] * (uint(tmp[3 * (r1 + x) + c]) + uint(tmp[3 * (r3 + x) + c]))
                     + P[4] * uint(tmp[3 * (r2 + x) + c]);
        f[3 * (r2 + x) + c] = uchar((v + 32768u) >> 16);
    }
}

// ------------------------------------------------------------------ 距离变换（OpenCV 倒角距离的逐位复现）
// cv2.distanceTransform(src, DIST_L2, 3 或 5) 用定点整数（16 位小数）两遍扫描求倒角距离：种子点（src == 0）为 0，
// 3×3：直走 HV、斜走 DIAG；5×5：再加马步 LONG。在不受阻挡的矩形里，两遍扫描的结果等于对所有种子点取
// 代价公式的最小值；同一行里代价随水平距离单调增，所以只需每行水平最近的种子点：d = min_dy cost(H(y+dy), |dy|)。
// 行距 k 的代价不小于 HV·k，据此提前停止。最后与 OpenCV 相同地换成 float：float(整数) × 2^-16，再除以 scale。

// 每行里到最近种子点的水平距离（逐行扫两遍，一个线程一行；没有种子点记 65535）。种子：(setmask >> src) & 1。
// P: w, h, setmask
kernel void bm_row_nearest(device const uchar* src [[buffer(0)]], device ushort* H [[buffer(1)]], constant uint* P [[buffer(2)]],
                           uint y [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1], setmask = P[2];
    if (y >= h) return;
    device const uchar* row = src + y * w;
    device ushort* out = H + y * w;
    int last = -70000;
    for (int x = 0; x < int(w); ++x) {
        const uint v = row[x];
        if (v < 32 && ((setmask >> v) & 1u)) last = x;
        out[x] = ushort(min(x - last, 65535));
    }
    last = 1 << 30;
    for (int x = int(w) - 1; x >= 0; --x) {
        const uint v = row[x];
        if (v < 32 && ((setmask >> v) & 1u)) last = x;
        const int d = min(last - x, 65535);
        if (d < int(out[x])) out[x] = ushort(d);
    }
}

inline uint bm_cost3(uint dx, uint dy, uint HV, uint DIAG) {
    const uint mn = min(dx, dy), mx = max(dx, dy);
    return DIAG * mn + HV * (mx - mn);
}
inline uint bm_cost5(uint dx, uint dy, uint HV, uint DIAG, uint LONG) {
    const uint mn = min(dx, dy), mx = max(dx, dy);
    return (mx >= 2 * mn) ? LONG * mn + HV * (mx - 2 * mn) : LONG * (mx - mn) + DIAG * (2 * mn - mx);
}

// 每 16 行一块、每列的最小水平距离（给 bm_row_min 求块的下界）。P: w, h
kernel void bm_block_min(device const ushort* Hrow [[buffer(0)]], device ushort* Hb [[buffer(1)]], constant uint* P [[buffer(2)]],
                         uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    const uint r0 = g.y * 16;
    if (g.x >= w || r0 >= h) return;
    ushort mn = 65535;
    for (uint r = r0; r < min(r0 + 16, h); ++r) mn = min(mn, Hrow[r * w + g.x]);
    Hb[g.y * w + g.x] = mn;
}

// 行最小：返回 min(真值, 超过 LIMIT 的某个值)；只要真值 ≤ LIMIT 就是真值。水平距离截到 4096（代价远超 LIMIT，不会溢出）。
// 按块由近到远：块里最近的一行离 y 的行距 mindy、块里最小水平距离给出下界 cost(minH, mindy)（代价对两者都单调不减），
// 下界超过 min(当前最好值, LIMIT) 就跳过整块；块的行距下界 16d − 15 的直走代价超过它就停。
inline uint bm_row_min(device const ushort* Hrow, device const ushort* Hb, uint w, uint h, uint x, int y, uint HV, uint DIAG, uint LONG,
                       uint LIMIT, bool five) {
    uint best = 0xFFFFFFFFu;
    const int nb = int((h + 15) / 16), yb = y / 16;
    for (int d = 0; ; ++d) {
        bool any = false;
        for (int sg = -1; sg <= 1; sg += 2) {
            if (d == 0 && sg == 1) continue;
            const int bb = yb + sg * d;
            if (bb < 0 || bb >= nb) continue;
            any = true;
            const int r0 = bb * 16, r1 = min(r0 + 15, int(h) - 1);
            const uint mindy = uint(bb == yb ? 0 : (sg < 0 ? y - r1 : r0 - y));
            const uint lim = min(best, LIMIT);
            if (HV * mindy > lim) continue;
            const uint mh = min(uint(Hb[uint(bb) * w + x]), 4096u);
            const uint lb = five ? bm_cost5(mh, mindy, HV, DIAG, LONG) : bm_cost3(mh, mindy, HV, DIAG);
            if (lb > lim) continue;
            for (int rr = r0; rr <= r1; ++rr) {
                const uint dy = uint(abs(rr - y));
                const uint dx = min(uint(Hrow[uint(rr) * w + x]), 4096u);
                const uint c = five ? bm_cost5(dx, dy, HV, DIAG, LONG) : bm_cost3(dx, dy, HV, DIAG);
                best = min(best, c);
            }
        }
        if (!any) break;
        if (HV * uint(16 * (d + 1) - 15) > min(best, LIMIT)) break;
    }
    return best;
}

// 分区（board_mask.py 第 290–300 行）：离检出标记的 3×3 倒角距离 / scale > t1 记 1，> t2 记 2。
// P: w, h, HV, DIAG, LIMIT；F: scale, t1, t2
kernel void bm_chamfer_zone(device const ushort* Hrow [[buffer(0)]], device const ushort* Hb [[buffer(1)]], device uchar* zone [[buffer(2)]],
                            constant uint* P [[buffer(3)]], constant float* F [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const uint LIMIT = P[4];
    const uint best = bm_row_min(Hrow, Hb, w, h, g.x, int(g.y), P[2], P[3], 0u, LIMIT, false);
    uchar z = 2;
    if (best <= LIMIT) {
        const float d = (float(best) * (1.0f / 65536.0f)) / F[0];
        z = d > F[2] ? 2 : (d > F[1] ? 1 : 0);
    }
    zone[g.y * w + g.x] = z;
}

// 暗区分档（board_mask.py 第 316–319 行）：离亮区的 5×5 倒角距离 / scale，按 bins 分成 0..11。
// P: w, h, HV, DIAG, LONG, LIMIT；F: scale
kernel void bm_chamfer_bidx(device const ushort* Hrow [[buffer(0)]], device const ushort* Hb [[buffer(1)]], device uchar* b [[buffer(2)]],
                            constant uint* P [[buffer(3)]], constant float* F [[buffer(4)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const uint LIMIT = P[5];
    const uint best = bm_row_min(Hrow, Hb, w, h, g.x, int(g.y), P[2], P[3], P[4], LIMIT, true);
    int c = 12;
    if (best <= LIMIT) {
        const float x = (float(best) * (1.0f / 65536.0f)) / F[0];
        const float edges[13] = {0.0f, 2.0f, 4.0f, 6.0f, 8.0f, 11.0f, 14.0f, 18.0f, 23.0f, 30.0f, 40.0f, 60.0f, 1e9f};
        c = 0;
        for (int k = 0; k < 13; ++k) c += (edges[k] <= x) ? 1 : 0;
    }
    b[g.y * w + g.x] = uchar(clamp(c - 1, 0, 11));
}

// ------------------------------------------------------------------ 直方图（中位数用）
// 各类内部（core 第 ci 位，且在 roi 内）三个通道的 256 格直方图：hist[ci*768 + ch*256 + v]
// P: n, useroi, per（每个线程组处理的像素数）
kernel void bm_hist_colour(device const uchar* f [[buffer(0)]], device const uchar* core [[buffer(1)]], device const uchar* roi [[buffer(2)]],
                           device atomic_uint* hist [[buffer(3)]], constant uint* P [[buffer(4)]],
                           uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]],
                           uint tgs [[threads_per_threadgroup]]) {
    threadgroup atomic_uint lh[3072];
    for (uint k = tid; k < 3072; k += tgs) atomic_store_explicit(&lh[k], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = P[0], useroi = P[1], per = P[2];
    const uint start = tgid * per, end = min(start + per, n);
    for (uint i = start + tid; i < end; i += tgs) {
        const uint cb = core[i];
        if (cb == 0) continue;
        if (useroi && roi[i] == 0) continue;
        const uint b = f[3 * i], gg = f[3 * i + 1], r = f[3 * i + 2];
        for (uint c = 0; c < 4; ++c) {
            if (cb & (1u << c)) {
                atomic_fetch_add_explicit(&lh[c * 768 + b], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&lh[c * 768 + 256 + gg], 1u, memory_order_relaxed);
                atomic_fetch_add_explicit(&lh[c * 768 + 512 + r], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < 3072; k += tgs) {
        const uint v = atomic_load_explicit(&lh[k], memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(&hist[k], v, memory_order_relaxed);
    }
}

// 暗区分档亮度的直方图，一次一个通道：hist[(k*3 + ch)*12*256 + bin*256 + v]，k 0 = BLACK（有 clean 时只取 clean 内）、1 = BEZEL。
// 不乘 roi（与 board_mask.py 相同）。aux 第 2 位是腐蚀后的 clean。
// P: n, ch, hasclean, per
kernel void bm_hist_profile(device const uchar* f [[buffer(0)]], device const uchar* lab [[buffer(1)]], device const uchar* aux [[buffer(2)]],
                            device const uchar* bidx [[buffer(3)]], device atomic_uint* hist [[buffer(4)]], constant uint* P [[buffer(5)]],
                            uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]],
                            uint tgs [[threads_per_threadgroup]]) {
    threadgroup atomic_uint lh[6144];
    for (uint k = tid; k < 6144; k += tgs) atomic_store_explicit(&lh[k], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = P[0], ch = P[1], hasclean = P[2], per = P[3];
    const uint start = tgid * per, end = min(start + per, n);
    for (uint i = start + tid; i < end; i += tgs) {
        const uchar l = lab[i];
        int k = -1;
        if (l == L_BLACK) { if (!hasclean || (aux[i] & 4u)) k = 0; }
        else if (l == L_BEZEL) k = 1;
        if (k < 0) continue;
        atomic_fetch_add_explicit(&lh[uint(k) * 3072 + uint(bidx[i]) * 256 + f[3 * i + ch]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < 6144; k += tgs) {
        const uint v = atomic_load_explicit(&lh[k], memory_order_relaxed);
        if (v) {
            const uint kk = k / 3072, rest = k % 3072;
            atomic_fetch_add_explicit(&hist[(kk * 3 + ch) * 3072 + rest], v, memory_order_relaxed);
        }
    }
}

// 噪声（各类内部像素到中位色的距离的中位数）：q = Σ(2·像素 − 2·中位)²（整数，= 4·距离²），q > 2000 记 2001。
// hist[ci*2002 + q]。M: 各类 2·中位（整数）ci*3 + ch。
// 截到 2000 不影响阈值：阈值 = clip(6·噪声, 30, 60) 只在噪声 ≤ 10（q ≤ 400）时不是 60；中位数落在截断格时噪声 ≥ √500 / 2 > 10。
// P: n, useroi, per, present（位）
kernel void bm_hist_noise(device const uchar* f [[buffer(0)]], device const uchar* core [[buffer(1)]], device const uchar* roi [[buffer(2)]],
                          device atomic_uint* hist [[buffer(3)]], constant uint* P [[buffer(4)]], constant int* M [[buffer(5)]],
                          uint tid [[thread_index_in_threadgroup]], uint tgid [[threadgroup_position_in_grid]],
                          uint tgs [[threads_per_threadgroup]]) {
    threadgroup atomic_uint lh[8008];
    for (uint k = tid; k < 8008; k += tgs) atomic_store_explicit(&lh[k], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = P[0], useroi = P[1], per = P[2], present = P[3];
    const uint start = tgid * per, end = min(start + per, n);
    for (uint i = start + tid; i < end; i += tgs) {
        const uint cb = core[i] & present;
        if (cb == 0) continue;
        if (useroi && roi[i] == 0) continue;
        const int v0 = 2 * int(f[3 * i]), v1 = 2 * int(f[3 * i + 1]), v2 = 2 * int(f[3 * i + 2]);
        for (uint c = 0; c < 4; ++c) {
            if (cb & (1u << c)) {
                const int d0 = v0 - M[c * 3], d1 = v1 - M[c * 3 + 1], d2 = v2 - M[c * 3 + 2];
                const int q = min(d0 * d0 + d1 * d1 + d2 * d2, 2001);
                atomic_fetch_add_explicit(&lh[c * 2002 + uint(q)], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = tid; k < 8008; k += tgs) {
        const uint v = atomic_load_explicit(&lh[k], memory_order_relaxed);
        if (v) atomic_fetch_add_explicit(&hist[k], v, memory_order_relaxed);
    }
}

// ------------------------------------------------------------------ 颜色差 D、屏幕以内、可能是桌面、桌面判据范围
// D 与 board_mask.py 第 366–379 行逐项相同（float32，同样的运算顺序）。
// F: col[4][3] (0..11), etab[4][12] (12..59), efall[4] (60..63), thr (64), thr_dark (65), seg[5][8] (66..105: a0,a1,a2,ab0,ab1,ab2,L,degenerate)
// P: n, present（位）, hasprof（位）, nseg, segA[5] (4..8), segB[5] (9..13), useroi
// poss：第 0–3 位各类可能出现的范围，第 4 位外形以外膨胀后的范围。flags 输出：bit0 display，bit1 tableish，bit2 region
kernel void bm_colour_diff(device const uchar* f [[buffer(0)]], device const uchar* lab [[buffer(1)]], device const uchar* poss [[buffer(2)]],
                           device const uchar* aux [[buffer(3)]], device const uchar* bidx [[buffer(4)]], device const uchar* roi [[buffer(5)]],
                           device float* Dout [[buffer(6)]], device uchar* flags [[buffer(7)]], device uchar* region [[buffer(8)]],
                           device atomic_uint* cnt [[buffer(9)]], constant uint* P [[buffer(10)]], constant float* F [[buffer(11)]],
                           uint gid [[thread_position_in_grid]]) {
    const uint n = P[0];
    uint reg = 0;
    if (gid < n) {
        const float fb = float(f[3 * gid]), fg = float(f[3 * gid + 1]), fr = float(f[3 * gid + 2]);
        const float lum = ((fb + fg) + fr) / 3.0f;
        const uint present = P[1], hasprof = P[2], pb = poss[gid];
        const float thr = F[64], thr_dark = F[65];
        float D = INFINITY;
        for (uint c = 0; c < 4; ++c) {
            if (!((present >> c) & 1u) || !((pb >> c) & 1u)) continue;
            float d;
            if (c == 0 || c == 3) {                       // BEZEL、BLACK：只看比应有的亮了多少
                const float e = ((hasprof >> c) & 1u) ? F[12 + c * 12 + bidx[gid]] : F[60 + c];
                d = max(lum - e, 0.0f) / thr_dark;
            } else {
                const float x0 = fb - F[c * 3], x1 = fg - F[c * 3 + 1], x2 = fr - F[c * 3 + 2];
                d = sqrt((x0 * x0 + x1 * x1) + x2 * x2) / thr;
            }
            D = min(D, d);
        }
        const uint nseg = P[3];
        for (uint s = 0; s < nseg; ++s) {
            const uint a = P[4 + s], b = P[9 + s];
            if (!((pb >> a) & 1u) || !((pb >> b) & 1u)) continue;
            constant float* S = F + 66 + s * 8;
            float q0, q1, q2;
            if (S[7] != 0.0f) {                           // 两色重合：到点的距离
                q0 = fb - S[0]; q1 = fg - S[1]; q2 = fr - S[2];
            } else {
                const float x0 = fb - S[0], x1 = fg - S[1], x2 = fr - S[2];
                float t = ((x0 * S[3] + x1 * S[4]) + x2 * S[5]) / S[6];
                t = min(max(t, 0.0f), 1.0f);
                q0 = fb - (S[0] + t * S[3]); q1 = fg - (S[1] + t * S[4]); q2 = fr - (S[2] + t * S[5]);
            }
            const float sd = sqrt((q0 * q0 + q1 * q1) + q2 * q2) / thr;
            D = min(D, sd);
        }
        Dout[gid] = D;
        const uchar l = lab[gid];
        const bool display = l != L_OUTSIDE;
        const bool tableish = !display || l == L_OUTER_CORNER || l == L_SIDE || (pb & 16u);
        const bool rg = tableish && (P[14] == 0 || roi[gid] != 0);
        reg = rg ? 1u : 0u;
        flags[gid] = uchar((display ? 1u : 0u) | (tableish ? 2u : 0u) | (rg ? 4u : 0u));
        region[gid] = uchar(reg);
    }
    const uint s = simd_sum(reg);
    if (simd_is_first() && s) atomic_fetch_add_explicit(cnt, s, memory_order_relaxed);
}

// ------------------------------------------------------------------ 图案判据
// 双单精度累加（两个 float 表示一个数，误差约 1e-14）
inline float2 dd_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float e = (a - (s - bb)) + (b - bb);
    return float2(s, e);
}
inline float2 dd_add_f(float2 x, float y) {
    const float2 s = dd_two_sum(x.x, y);
    const float lo = s.y + x.y;
    const float hi = s.x + lo;
    return float2(hi, lo - (hi - s.x));
}
inline float2 dd_add(float2 x, float2 y) {
    const float2 s = dd_two_sum(x.x, y.x);
    const float2 t = dd_two_sum(x.y, y.y);
    float lo = s.y + t.x;
    float hi = s.x + lo;
    lo = lo - (hi - s.x);
    lo = lo + t.y;
    const float h2 = hi + lo;
    return float2(h2, lo - (h2 - hi));
}
// (x_hi + x_lo)·(c_hi + c_lo) 舍入到 float
inline float dd_mul_round(float2 x, float2 c) {
    const float p = x.x * c.x;
    float e = fma(x.x, c.x, -p);
    e = e + (x.x * c.y + x.y * c.x);
    return p + e;
}
inline int reflect101(int j, int n) {
    if (j < 0) j = -j;
    if (j >= n) j = 2 * n - 2 - j;
    return j;
}

// Ln = (lum − lb) / den（float32），与 board_mask.py 第 419 行相同
// P: n; F: lb, den
kernel void bm_ln(device const uchar* f [[buffer(0)]], device float* Ln [[buffer(1)]], constant uint* P [[buffer(2)]],
                  constant float* F [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= P[0]) return;
    const float lum = ((float(f[3 * gid]) + float(f[3 * gid + 1])) + float(f[3 * gid + 2])) / 3.0f;
    Ln[gid] = (lum - F[0]) / F[1];
}

// 盒式滤波的水平一步：E = (lab == WHITE) 的个数（整数），Ln 与 Ln·Ln 的双单精度和。窗口 [x − a, x + a]，边界 REFLECT_101。
// P: w, h, a
kernel void bm_hbox(device const uchar* lab [[buffer(0)]], device const float* Ln [[buffer(1)]], device uint* hE [[buffer(2)]],
                    device float2* hL [[buffer(3)]], device float2* hL2 [[buffer(4)]], constant uint* P [[buffer(5)]],
                    uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    if (g.x >= w || g.y >= h) return;
    const int a = int(P[2]);
    const uint row = g.y * w;
    uint se = 0;
    float2 sl = float2(0.0f), sl2 = float2(0.0f);
    for (int k = -a; k <= a; ++k) {
        const uint j = row + uint(reflect101(int(g.x) + k, int(w)));
        se += (lab[j] == L_WHITE) ? 1u : 0u;
        const float v = Ln[j];
        sl = dd_add_f(sl, v);
        sl2 = dd_add_f(sl2, v * v);
    }
    const uint i = row + g.x;
    hE[i] = se;
    hL[i] = sl;
    hL2[i] = sl2;
}

// 盒式滤波的竖直一步，然后按 board_mask.py 第 409–427 行算应有对比 C_E、实拍对比 C_L、被挡住（hidden）、
// 均匀处（uniform）、图案判据结果 occ_pat，以及颜色差判据 occ_disp 与桌面物体 table_obj。
// 桌面物体：tmode 1 = 外部掩码（ext，Vision），2 = Python 端的桌面判据结果（tobj），0 = 没有；usetroi 时再乘 table_roi。
// P: w, h, a, pattern_on, tmode, usetroi
// F: c_hi, c_lo（1/窗口面积的双单精度表示）
// 输出 om：bit0 occ_disp（未经图案门限），bit1 occ_pat，bit2 table_obj；cnt[0] = hidden 个数，cnt[1] = occ_disp 个数
kernel void bm_vbox_pattern(device const uint* hE [[buffer(0)]], device const float2* hL [[buffer(1)]], device const float2* hL2 [[buffer(2)]],
                            device const uchar* lab [[buffer(3)]], device const uchar* flags [[buffer(4)]], device const float* D [[buffer(5)]],
                            device const uchar* ext [[buffer(6)]], device const uchar* tobj [[buffer(7)]], device const uchar* troi [[buffer(8)]],
                            device uchar* om [[buffer(9)]], device atomic_uint* cnt [[buffer(10)]], constant uint* P [[buffer(11)]],
                            constant float* F [[buffer(12)]], uint2 g [[thread_position_in_grid]]) {
    const uint w = P[0], h = P[1];
    const bool inside = g.x < w && g.y < h;
    uint nh = 0, nc = 0;
    if (inside) {
        const uint i = g.y * w + g.x;
        const uint fl = flags[i];
        const bool display = fl & 1u, tableish = fl & 2u, region = fl & 4u;
        const uint tmode = P[4];
        bool table_obj = false;
        if (tmode == 1) table_obj = ext[i] != 0 && region;
        else if (tmode == 2) table_obj = tobj[i] != 0 && region;
        if (P[5] && troi[i] == 0) table_obj = false;
        const bool keep = !(tableish && !table_obj);
        const float Dv = D[i];
        const bool occ_disp = display && (Dv > 1.0f) && keep;
        bool occ_pat = false;
        if (P[3]) {
            const int a = int(P[2]);
            uint se = 0;
            float2 sl = float2(0.0f), sl2 = float2(0.0f);
            for (int k = -a; k <= a; ++k) {
                const uint j = uint(reflect101(int(g.y) + k, int(h))) * w + g.x;
                se += hE[j];
                sl = dd_add(sl, hL[j]);
                sl2 = dd_add(sl2, hL2[j]);
            }
            const float2 c = float2(F[0], F[1]);
            const float m1 = dd_mul_round(float2(float(se), 0.0f), c);
            const float n1 = dd_mul_round(sl, c);
            const float n2 = dd_mul_round(sl2, c);
            const float C_E = sqrt(max(m1 - m1 * m1, 0.0f));
            const float C_L = sqrt(max(n2 - n1 * n1, 0.0f));
            const uchar l = lab[i];
            const bool grid = l == L_WHITE || l == L_BLACK || l == L_SCREEN_BG;
            const bool hidden = grid && (C_E >= 0.25f) && (C_L < 0.4f * C_E);
            const bool uniform = display && (C_E < 0.08f);
            occ_pat = (hidden || (uniform && Dv > 1.0f)) && keep;
            nh = hidden ? 1u : 0u;
        }
        nc = occ_disp ? 1u : 0u;
        om[i] = uchar((occ_disp ? 1u : 0u) | (occ_pat ? 2u : 0u) | (table_obj ? 4u : 0u));
    }
    const uint s0 = simd_sum(nh), s1 = simd_sum(nc);
    if (simd_is_first()) {
        if (s0) atomic_fetch_add_explicit(&cnt[0], s0, memory_order_relaxed);
        if (s1) atomic_fetch_add_explicit(&cnt[1], s1, memory_order_relaxed);
    }
}

// 拼出遮挡物与"不知道"（board_mask.py 第 428–444 行）。
// P: n, pmode（0 off，1 only，2 gate）, extmode, unknown_all, useroi
// poss 第 5 位：外形以内按分区容差膨胀后的范围（rim 用）。gate：图案判据结果膨胀一格半后的 0/1。
kernel void bm_assemble(device const uchar* om [[buffer(0)]], device const uchar* gate [[buffer(1)]], device const uchar* flags [[buffer(2)]],
                        device const uchar* poss [[buffer(3)]], device const uchar* ext [[buffer(4)]], device const uchar* roi [[buffer(5)]],
                        device uchar* occ [[buffer(6)]], device uchar* unk [[buffer(7)]], constant uint* P [[buffer(8)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= P[0]) return;
    const uint o = om[gid], fl = flags[gid];
    const bool display = fl & 1u, tableish = fl & 2u;
    const bool table_obj = o & 4u;
    bool occ_disp = o & 1u;
    const uint pmode = P[1];
    if (pmode == 1) occ_disp = o & 2u;
    else if (pmode == 2) occ_disp = occ_disp && gate[gid] != 0;
    bool oc = occ_disp || (!display && table_obj);
    const bool rim = (display && tableish) || (!display && (poss[gid] & 32u));
    bool un = false;
    if (P[2]) {
        oc = (oc && !rim) || (rim && ext[gid] != 0);
    } else {
        un = P[3] ? !display : false;
        un = un || (oc && rim);
        oc = oc && !rim;
    }
    if (P[4] && roi[gid] == 0) oc = false;
    occ[gid] = oc ? 1 : 0;
    unk[gid] = un ? 1 : 0;
}

// 最后：m &= roi；unk = unknown & (m == 0) & roi。P: n, useroi
kernel void bm_final(device const uchar* opened [[buffer(0)]], device const uchar* unknown [[buffer(1)]], device const uchar* roi [[buffer(2)]],
                     device uchar* m_out [[buffer(3)]], device uchar* unk_out [[buffer(4)]], device atomic_uint* cnt [[buffer(5)]],
                     constant uint* P [[buffer(6)]], uint gid [[thread_position_in_grid]]) {
    uint mm = 0;
    if (gid < P[0]) {
        const bool r = P[1] == 0 || roi[gid] != 0;
        const bool m = opened[gid] != 0 && r;
        mm = m ? 1u : 0u;
        m_out[gid] = uchar(mm);
        unk_out[gid] = (unknown[gid] != 0 && !m && r) ? 1 : 0;
    }
    const uint s = simd_sum(mm);
    if (simd_is_first() && s) atomic_fetch_add_explicit(cnt, s, memory_order_relaxed);
}
