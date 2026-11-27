// 板判据掩码回放测试专用（2026-09-25，第三批 B）：用 OpenCV 的 imgcodecs（自带 libjpeg-turbo）读彩色图，
// 与流水线 cv2.imread(IMREAD_COLOR) 同一段代码。App 不用它；只链接 vendor/opencv-replay-macos 的静态库。
#ifndef BOARDMASK_REPLAY_CV_H
#define BOARDMASK_REPLAY_CV_H

#include <stdint.h>
#include "../Sources/Board/PSOpenCV.h"
#include "../Sources/BoardMask/PSBoardMaskCV.h"

#ifdef __cplusplus
extern "C" {
#endif

/// cv::imread(path, IMREAD_COLOR)（BGR）。成功返回 1，*out 用 malloc 分配（调用方 free），行宽等于 width × 3。
int ps_bm_imread_color(const char *path, uint8_t **out, int *width, int *height);

#ifdef __cplusplus
}
#endif

#endif
