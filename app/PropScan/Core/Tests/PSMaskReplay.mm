#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstring>

#include "PSMaskReplay.h"

extern "C" int ps_imread_bgra(const char *path, uint8_t *dst, size_t dstRowBytes, int *width, int *height) {
    try {
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if (img.empty() || img.type() != CV_8UC3) return 0;
        *width = img.cols;
        *height = img.rows;
        if (dst == nullptr) return 1;
        for (int r = 0; r < img.rows; r++) {
            const uint8_t *s = img.ptr<uint8_t>(r);
            uint8_t *d = dst + (size_t)r * dstRowBytes;
            for (int c = 0; c < img.cols; c++) {
                d[4 * c] = s[3 * c];
                d[4 * c + 1] = s[3 * c + 1];
                d[4 * c + 2] = s[3 * c + 2];
                d[4 * c + 3] = 255;
            }
        }
        return 1;
    } catch (...) {
        return 0;
    }
}
