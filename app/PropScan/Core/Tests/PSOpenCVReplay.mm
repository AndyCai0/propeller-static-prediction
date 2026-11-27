#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include <cstdlib>
#include <cstring>

#include "PSOpenCVReplay.h"

extern "C" int ps_imread_gray(const char *path, uint8_t **out, int *width, int *height) {
    try {
        cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty() || img.type() != CV_8UC1) return 0;
        *width = img.cols;
        *height = img.rows;
        *out = (uint8_t *)std::malloc((size_t)img.cols * img.rows);
        for (int r = 0; r < img.rows; r++) std::memcpy(*out + (size_t)r * img.cols, img.ptr<uint8_t>(r), img.cols);
        return 1;
    } catch (...) {
        return 0;
    }
}
