// 回放测试专用：用 OpenCV 的 imgcodecs（自带 libjpeg-turbo）读灰度图，与流水线 cv2.imread(IMREAD_GRAYSCALE) 同一段代码。
// App 不用它（App 拿到的是相机像素）；只链接 vendor/opencv-replay-macos 的静态库。
#ifndef PSOPENCV_REPLAY_H
#define PSOPENCV_REPLAY_H

#include <stdint.h>
#include "../Sources/Board/PSOpenCV.h"

#ifdef __cplusplus
extern "C" {
#endif

/// cv::imread(path, IMREAD_GRAYSCALE)。成功返回 1，*out 用 malloc 分配（调用方 free），行宽等于 width。
int ps_imread_gray(const char *path, uint8_t **out, int *width, int *height);

#ifdef __cplusplus
}
#endif

#endif
