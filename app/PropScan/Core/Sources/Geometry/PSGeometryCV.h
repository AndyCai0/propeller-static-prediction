// 全局几何（移植清单第 15 项）用到的 OpenCV 与 LAPACK 外壳（2026-09-25，第二阶段第三批 C）。只用 C 类型。
// 实现在 PSGeometryCV.mm；OpenCV 的 C++ 头文件只在 .mm 里。
#ifndef PS_GEOMETRY_CV_H
#define PS_GEOMETRY_CV_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// prop_picks 里 _split 之后的部分（tabletop.py 第 598–629 行）：在四分之一分辨率的 0/1 掩码里找"细长、实心、不碰画面边"
/// 的最大一块，取最小外接矩形长轴两端的中点。坐标是四分之一分辨率像素，与 Python 的 box 同为 float32（还没有除以 0.25）。
typedef struct {
    int32_t found;        // 1 找到，0 没有
    int32_t area;         // 这一块的像素数
    int32_t n_components; // connectedComponentsWithStats 的块数（含背景）
    float rx, ry;         // 最小外接矩形中心
    float e1x, e1y;       // 长轴一端的中点（float32，与 Python 的 0.5 * (box[i] + box[j]) 相同）
    float e2x, e2y;
} PSPropPick;

/// mask：h 行、每行 stride 字节，非 0 即物体。返回 0 表示参数不对。
int ps_prop_pick_select(const uint8_t *mask, int32_t w, int32_t h, int32_t stride, PSPropPick *out);

/// numpy.linalg.svd(A, full_matrices=False) 的 vt[0]：A 为 m×3（行主序），用 LAPACK dgesdd（jobz='S'，与 numpy 同一例程）。
/// 返回 1 成功。
int ps_svd_first_right(const double *rowMajor, int32_t m, double vt0[3]);

/// prop_picks 的搜索范围（第 583–591 行）：多边形各点（四分之一分辨率像素，int32，按 np.round 取整后的值）填成 0/1 掩码。
/// n < 3 时整幅为 1。out 为 h*w 字节。
void ps_fill_poly_roi(const int32_t *xy, int32_t n, int32_t w, int32_t h, uint8_t *out);

#ifdef __cplusplus
}
#endif

#endif
