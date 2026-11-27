// 逐帧掩码（清单第 11、12 项）用的 OpenCV 函数的 C 接口外壳（2026-09-25，第二阶段第三批 A）。
//
// 实现在 PSMaskCV.mm（Objective-C++），链接 vendor/opencv2.xcframework。只用 C 类型，Swift 经伞头文件 PropScanCore.h 看到它。
// 每个函数照 propscan/tabletop.py colour_views 与 _fill_holes 里 cv2 的调用写：输入数组的形状与类型与 cv2 从 numpy 转成的
// cv::Mat 相同，走 OpenCV 里同一条代码路径。图都是 8 位单通道，rowBytes 是行宽（字节）。
// 这些函数没有共享状态，可以在任意线程上调用。
#ifndef PSMASKCV_H
#define PSMASKCV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// cv2.fillConvexPoly(img, cv2.convexHull(pts), value)：pts 是 n×2 的 int32（与 np.round(uv).astype(np.int32) 相同）。
/// 返回 1；出错返回 -1。
int ps_mask_fill_convex_hull(uint8_t *img, int width, int height, size_t rowBytes, const int32_t *pts, int n, int value);

/// cv2.fillPoly(img, [pts], value)：一个 n×2 int32 多边形；offsetX、offsetY 是 cv::fillPoly 的 offset（加到每个点上）。
int ps_mask_fill_poly(uint8_t *img, int width, int height, size_t rowBytes, const int32_t *pts, int n, int value,
                      int offsetX, int offsetY);

/// cv2.boundingRect(img)（8 位图：非零像素的外接矩形）。rect：x, y, w, h。
int ps_mask_bounding_rect(const uint8_t *img, int width, int height, size_t rowBytes, int32_t *rect);

/// cv2.connectedComponentsWithStats(img, connectivity=8)（标号 CV_32S）。
/// labels：width×height 个 int32（行宽 width）。stats：每个标号 5 个 int32（x, y, w, h, area），最多 maxLabels 个。
/// 返回标号数（含背景 0）；出错返回 -1。标号数大于 maxLabels 时只写前 maxLabels 个的 stats，返回值仍是全部标号数。
int ps_mask_connected_components(const uint8_t *img, int width, int height, size_t rowBytes, int32_t *labels,
                                 int32_t *stats, int maxLabels);

/// tabletop._fill_holes：findContours(RETR_EXTERNAL, CHAIN_APPROX_NONE)，在全 0 的输出图上 drawContours(-1, 1, FILLED)。
/// out 与 img 同尺寸（行宽 outRowBytes），先被清零。
int ps_mask_fill_holes(const uint8_t *img, int width, int height, size_t rowBytes, uint8_t *out, size_t outRowBytes);

/// cv2.dilate(img, np.ones((k, k), np.uint8))（方形结构元，默认锚点与边界）。out 与 img 同尺寸。
int ps_mask_dilate_square(const uint8_t *img, int width, int height, size_t rowBytes, int k, uint8_t *out, size_t outRowBytes);

/// cv2.resize(src, (dstW, dstH), interpolation=INTER_LINEAR)（8 位单通道；Vision 的掩码与裁剪图尺寸不同时用）。
int ps_mask_resize_linear(const uint8_t *src, int srcW, int srcH, size_t srcRowBytes, uint8_t *dst, int dstW, int dstH);

#ifdef __cplusplus
}
#endif

#endif
