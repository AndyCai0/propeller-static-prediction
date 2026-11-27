// PSMaskCV.h 的实现（Objective-C++）。只用 OpenCV 的 C++ 接口，不引入 Foundation。
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#pragma clang diagnostic ignored "-Wdocumentation-deprecated-sync"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#pragma clang diagnostic pop

#include <cstring>
#include <vector>

#include "PSMaskCV.h"

extern "C" {

int ps_mask_fill_convex_hull(uint8_t *img, int width, int height, size_t rowBytes, const int32_t *pts, int n, int value) {
    try {
        cv::Mat m(height, width, CV_8UC1, img, rowBytes);
        // numpy (n, 2) int32 → cv::Mat n×2 CV_32S（单通道），与 cv2 的转换相同
        cv::Mat p(n, 2, CV_32S, const_cast<int32_t *>(pts));
        cv::Mat hull;
        cv::convexHull(p, hull);
        cv::fillConvexPoly(m, hull, cv::Scalar(value));
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_mask_fill_poly(uint8_t *img, int width, int height, size_t rowBytes, const int32_t *pts, int n, int value,
                      int offsetX, int offsetY) {
    try {
        cv::Mat m(height, width, CV_8UC1, img, rowBytes);
        cv::Mat p(n, 2, CV_32S, const_cast<int32_t *>(pts));
        std::vector<cv::Mat> polys{p};
        cv::fillPoly(m, polys, cv::Scalar(value), cv::LINE_8, 0, cv::Point(offsetX, offsetY));
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_mask_bounding_rect(const uint8_t *img, int width, int height, size_t rowBytes, int32_t *rect) {
    try {
        cv::Mat m(height, width, CV_8UC1, const_cast<uint8_t *>(img), rowBytes);
        cv::Rect r = cv::boundingRect(m);
        rect[0] = r.x; rect[1] = r.y; rect[2] = r.width; rect[3] = r.height;
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_mask_connected_components(const uint8_t *img, int width, int height, size_t rowBytes, int32_t *labels,
                                 int32_t *stats, int maxLabels) {
    try {
        cv::Mat m(height, width, CV_8UC1, const_cast<uint8_t *>(img), rowBytes);
        cv::Mat lab(height, width, CV_32S, labels, (size_t)width * sizeof(int32_t));
        cv::Mat st, cen;
        int n = cv::connectedComponentsWithStats(m, lab, st, cen, 8, CV_32S);
        if (lab.data != (uchar *)labels) return -1;       // 输出没有写进调用方的缓冲（尺寸或类型不符）
        int k = n < maxLabels ? n : maxLabels;
        for (int i = 0; i < k; i++)
            for (int j = 0; j < 5; j++) stats[i * 5 + j] = st.at<int>(i, j);
        return n;
    } catch (...) {
        return -1;
    }
}

int ps_mask_fill_holes(const uint8_t *img, int width, int height, size_t rowBytes, uint8_t *out, size_t outRowBytes) {
    try {
        cv::Mat m(height, width, CV_8UC1, const_cast<uint8_t *>(img), rowBytes);
        cv::Mat o(height, width, CV_8UC1, out, outRowBytes);
        o.setTo(cv::Scalar(0));
        std::vector<std::vector<cv::Point>> cnt;
        cv::findContours(m, cnt, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);
        cv::drawContours(o, cnt, -1, cv::Scalar(1), cv::FILLED);
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_mask_dilate_square(const uint8_t *img, int width, int height, size_t rowBytes, int k, uint8_t *out, size_t outRowBytes) {
    try {
        cv::Mat m(height, width, CV_8UC1, const_cast<uint8_t *>(img), rowBytes);
        cv::Mat o(height, width, CV_8UC1, out, outRowBytes);
        cv::Mat ker = cv::Mat::ones(k, k, CV_8U);
        cv::dilate(m, o, ker);
        return o.data == out ? 1 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_mask_resize_linear(const uint8_t *src, int srcW, int srcH, size_t srcRowBytes, uint8_t *dst, int dstW, int dstH) {
    try {
        cv::Mat s(srcH, srcW, CV_8UC1, const_cast<uint8_t *>(src), srcRowBytes);
        cv::Mat d(dstH, dstW, CV_8UC1, dst, (size_t)dstW);
        cv::resize(s, d, cv::Size(dstW, dstH), 0, 0, cv::INTER_LINEAR);
        return d.data == dst ? 1 : -1;
    } catch (...) {
        return -1;
    }
}

}
