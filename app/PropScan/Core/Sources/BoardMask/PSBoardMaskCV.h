// 板判据掩码用的 OpenCV 与 LAPACK 外壳（2026-09-25，第二阶段第三批 B：移植清单第 10、13、14 项）。
//
// 实现在 PSBoardMaskCV.mm（Objective-C++），链接 vendor/opencv2.xcframework 与 Accelerate。只用 C 类型，
// Swift 经伞头文件 PropScanCore.h 看到它（命令行回放经 -import-objc-header）。
// 每个函数照流水线 Python（propscan/board_mask.py、board_mask_gpu.py、tabletop.py）里 cv2 / numpy 的调用写：
// 数组形状与类型与 cv2 从 numpy 转成的 cv::Mat 相同，走 OpenCV 里同一条代码路径。
// 图像都是行优先、紧密排列（行宽 = 宽 × 通道数），另给 rowBytes 的除外。成功返回 0，出错返回 -1。
// 没有全局状态，可以在任何线程调用。
#ifndef PSBOARDMASKCV_H
#define PSBOARDMASKCV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/// cv::getStructuringElement(MORPH_ELLIPSE, (2r+1, 2r+1))，写 (2r+1)² 个字节（0/1）。
int ps_bm_ellipse(int r, uint8_t *out);

/// cv::aruco::generateImageMarker(getPredefinedDictionary(dictionary), id, side)，写 side² 个字节（0 或 255）。
int ps_bm_aruco_marker(int dictionary, int markerId, int side, uint8_t *out);

/// cv::resize(src, (dw, dh), INTER_LINEAR)，单通道 float32（board_mask.label_image 的格点坐标放大）。
int ps_bm_resize_linear_f32(const float *src, int sw, int sh, float *dst, int dw, int dh);

/// cv::remap(src, mx, my, INTER_NEAREST, BORDER_CONSTANT, border)，src 单通道 uint8，mx、my 为 dw×dh 的 float32。
int ps_bm_remap_nearest_u8(const uint8_t *src, int sw, int sh, const float *mx, const float *my, int dw, int dh, uint8_t border,
                           uint8_t *dst);

/// cv::convexHull(pts)（pts 为 n×2 的 int32），再 cv::fillConvexPoly(img, hull, value)。img 单通道 uint8。
int ps_bm_fill_hull(uint8_t *img, int w, int h, const int32_t *pts, int n, int value);

/// cv::fillConvexPoly(img, pts, value)（pts 为 n×2 的 int32）。img 单通道 uint8。
int ps_bm_fill_convex(uint8_t *img, int w, int h, const int32_t *pts, int n, int value);

/// cv::resize(src, (dw, dh), INTER_AREA)，src 为 uint8、ch 通道、行宽 srcRowBytes 的一块（numpy 切片）。
int ps_bm_resize_area_u8(const uint8_t *src, int sw, int sh, size_t srcRowBytes, int ch, uint8_t *dst, int dw, int dh);

/// cv::GaussianBlur(src, (0, 0), sigma)，uint8 ch 通道；src 行宽 srcRowBytes，dst 紧密排列。
int ps_bm_gaussian_u8(const uint8_t *src, int w, int h, size_t srcRowBytes, int ch, double sigma, uint8_t *dst);

/// cv::GaussianBlur(src, (0, 0), sigma)，单通道 float32。
int ps_bm_gaussian_f32(const float *src, int w, int h, double sigma, float *dst);

/// cv::cvtColor(src, COLOR_BGR2HSV)，uint8 三通道；src 行宽 srcRowBytes，dst 紧密排列。
int ps_bm_bgr2hsv(const uint8_t *src, int w, int h, size_t srcRowBytes, uint8_t *dst);

/// cv::morphologyEx(img, MORPH_OPEN, getStructuringElement(MORPH_ELLIPSE, (ksize, ksize)))，单通道 uint8，原地。
int ps_bm_open_ellipse(uint8_t *img, int w, int h, int ksize);

/// numpy.linalg.lstsq(X, y, rcond=None)：LAPACK dgelsd（Accelerate），rcond = eps·max(m, n)。
/// X 为 m×n 行优先 float64，y 长 m；coef 写 n 个数。成功返回秩，失败返回 -1。
int ps_bm_lstsq(const double *X, int m, int n, const double *y, double *coef);

/// 彩色帧去畸变（tabletop.read_bgr 的 --board-undistort 分支）：
/// cv::initUndistortRectifyMap(K, D, 无, K, (w, h), CV_16SC2) 建表，cv::remap(img, map1, map2, INTER_LINEAR, BORDER_CONSTANT)。
typedef struct PSBMUndistortMap PSBMUndistortMap;
/// K4：fx fy cx cy；D：畸变系数（k1 k2 p1 p2 [k3 ...]），nD 个。
PSBMUndistortMap *ps_bm_undistort_create(const double *K4, const double *D, int nD, int w, int h);
/// src、dst 为 uint8 ch 通道，各自的行宽；尺寸须与建表时相同。
int ps_bm_undistort_apply(const PSBMUndistortMap *map, const uint8_t *src, size_t srcRowBytes, int ch, uint8_t *dst, size_t dstRowBytes);
void ps_bm_undistort_destroy(PSBMUndistortMap *map);

#ifdef __cplusplus
}
#endif

#endif
