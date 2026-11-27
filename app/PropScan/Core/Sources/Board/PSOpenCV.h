// OpenCV 的 C 接口外壳（2026-09-25，第二阶段第二批）：标记检测、单应、PnP。
//
// 实现在 PSOpenCV.mm（Objective-C++），链接 vendor/opencv2.xcframework（app/PropScan/tools/build_opencv.sh 编出）。
// 这个头文件只用 C 类型，Swift 通过 PropScanCore.h 看到它；OpenCV 的 C++ 头文件只在 .mm 里包含，不出现在这里。
// 每个函数的调用方式都照流水线 Python（propscan/board.py 的 BoardPoseEstimator）里 cv2 的调用写：
// 数组的形状与类型与 cv2 从 numpy 转成的 cv::Mat 相同，这样走的是 OpenCV 里同一条代码路径。
// 检测器对象不是线程安全的：一个对象只在一个串行队列上用。
#ifndef PSOPENCV_H
#define PSOPENCV_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PSArucoDetector PSArucoDetector;

/// OpenCV 版本字符串（例如 "4.11.0"）。
const char *ps_opencv_version(void);
/// cv::setNumThreads / cv::getNumThreads。
void ps_opencv_set_num_threads(int n);
int ps_opencv_get_num_threads(void);

/// cv::aruco::ArucoDetector(getPredefinedDictionary(dictionary), 参数)；参数只改角点细化方法与窗口，其余取默认值。
/// dictionary：cv::aruco::PredefinedDictionaryType 的值（DICT_4X4_50 = 0）；refinement：CORNER_REFINE_SUBPIX = 1。
PSArucoDetector *ps_aruco_create(int dictionary, int refinement, int refinementWinSize);
void ps_aruco_destroy(PSArucoDetector *detector);

/// detectMarkers(8 位灰度图)。返回检出的标记数 n（出错返回 -1）；前 min(n, maxMarkers) 个写进 ids 与 corners
/// （每个标记 4 个角、每角 x y，float32，顺序与 OpenCV 输出相同：左上、右上、右下、左下）。
int ps_aruco_detect(PSArucoDetector *detector, const uint8_t *gray, int width, int height, size_t rowBytes,
                    int32_t *ids, float *corners, int maxMarkers);

/// 板位姿判定 board_gate_v1 的第 1 到 4 步（2026-11-20，与流水线 propscan/board_gate.py BoardGateV1.detect 逐步相同）：
/// 原图灰度 full（W×H，行宽 rowBytes）按 downscale×downscale 块平均缩小（(和 + n/2) / n，n = downscale²，宽高整除），
/// detector（建时细化方法 CORNER_REFINE_SUBPIX、窗口 3）在缩小图上检测，角点换回原图（x * downscale + (downscale - 1) / 2，float32），
/// 再在原图上 cv::cornerSubPix(窗口 fullWin、零区 (-1,-1)、TermCriteria(MAX_ITER | EPS, maxIter, eps))。
/// 返回检出的标记数 n（出错 -1），前 min(n, maxMarkers) 个写进 ids 与 corners（与 ps_aruco_detect 同样的排列）。
/// 只细化写出的那些标记；板上没有的编号由调用方去掉（cornerSubPix 逐点独立，先去后去结果相同）。
int ps_board_gate_v1_corners(PSArucoDetector *detector, const uint8_t *full, int width, int height, size_t rowBytes,
                             int downscale, int fullWin, int maxIter, double eps,
                             int32_t *ids, float *corners, int maxMarkers);

/// cv::findHomography(src, dst, 0)，src、dst 是 n×2 的 CV_64F（与 numpy (n,2) float64 相同）。H 行优先 9 个数。
/// 求不出（结果为空）返回 0，否则 1；出错 -1。
int ps_find_homography(const double *src, const double *dst, int n, double *H);

/// cv::perspectiveTransform(pts, out, H)，pts 是 n×1 的 CV_64FC2（与 numpy (n,1,2) float64 相同）。
int ps_perspective_transform(const double *pts, int n, const double *H, double *out);

/// board.py BoardPoseEstimator.solve 的 OpenCV 部分：
/// solvePnP(obj, img, K, 无畸变, SOLVEPNP_IPPE)；成功后以它为初值 solvePnP(..., useExtrinsicGuess, SOLVEPNP_ITERATIVE)；
/// projectPoints(obj, rvec, tvec, K)；Rodrigues(rvec)。
/// obj：n×3 CV_64F（mm）；img：n×2 CV_64F（像素）；K4：fx fy cx cy；dist5：NULL 表示无畸变，否则 k1 k2 p1 p2 k3。
/// 输出 rvec[3]、tvec[3]、R[9]（行优先）、proj[2n]。IPPE 失败返回 0；成功返回 1；出错 -1。
int ps_solve_pnp_ippe_iterative(const double *obj, const double *img, int n, const double *K4, const double *dist5,
                                double *rvec, double *tvec, double *R, double *proj);

#ifdef __cplusplus
}
#endif

#endif
