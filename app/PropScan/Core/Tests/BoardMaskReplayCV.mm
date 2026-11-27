#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdlib>
#include <cstring>

#include "BoardMaskReplayCV.h"

extern "C" int ps_bm_imread_color(const char *path, uint8_t **out, int *width, int *height) {
    try {
        cv::Mat img = cv::imread(path, cv::IMREAD_COLOR);
        if (img.empty() || img.type() != CV_8UC3) return 0;
        *width = img.cols;
        *height = img.rows;
        size_t row = (size_t)img.cols * 3;
        *out = (uint8_t *)std::malloc(row * img.rows);
        for (int r = 0; r < img.rows; r++) std::memcpy(*out + row * r, img.ptr<uint8_t>(r), row);
        return 1;
    } catch (...) {
        return 0;
    }
}
