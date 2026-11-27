// 逐帧掩码回放测试专用（2026-09-25，第三批 A）：用 OpenCV 的 imgcodecs（自带 libjpeg-turbo）读彩色原图，
// 与流水线 tabletop.read_bgr 的 cv2.imread(IMREAD_COLOR) 同一段代码。App 不用它；只链接 vendor/opencv-replay-macos 的静态库。
#ifndef PSMASK_REPLAY_H
#define PSMASK_REPLAY_H

#include <stddef.h>
#include <stdint.h>
#include "../Sources/Mask/PSMaskCV.h"

#ifdef __cplusplus
extern "C" {
#endif

/// cv::imread(path, IMREAD_COLOR)，再按 B、G、R、255 排成 BGRA（kCVPixelFormatType_32BGRA 的字节顺序）写进 dst。
/// dst 行宽 dstRowBytes；dst 为 NULL 时只读尺寸。成功返回 1。
int ps_imread_bgra(const char *path, uint8_t *dst, size_t dstRowBytes, int *width, int *height);

#ifdef __cplusplus
}
#endif

#endif
