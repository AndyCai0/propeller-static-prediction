// PSBoardMaskCV.h 的实现（Objective-C++）。只用 OpenCV 的 C++ 接口与 Accelerate 的 LAPACK，不引入 Foundation。
// OpenCV 头文件里的文档注释不合 clang 的 -Wdocumentation 检查（Xcode 默认打开），只在这里关掉
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#pragma clang diagnostic ignored "-Wdocumentation-deprecated-sync"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#pragma clang diagnostic pop

#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>

#include <cfloat>
#include <cstring>
#include <vector>

#include "PSBoardMaskCV.h"

struct PSBMUndistortMap {
    cv::Mat map1, map2;
    int w, h;
};

extern "C" {

int ps_bm_ellipse(int r, uint8_t *out) {
    try {
        cv::Mat k = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r + 1, 2 * r + 1));
        if (k.type() != CV_8UC1 || !k.isContinuous()) return -1;
        std::memcpy(out, k.data, (size_t)(2 * r + 1) * (size_t)(2 * r + 1));
        return 0;
    } catch (...) {
        return -1;
    }
}

int ps_bm_aruco_marker(int dictionary, int markerId, int side, uint8_t *out) {
    try {
        cv::aruco::Dictionary dic = cv::aruco::getPredefinedDictionary(dictionary);
        cv::Mat img;
        cv::aruco::generateImageMarker(dic, markerId, side, img);
        if (img.rows != side || img.cols != side || img.type() != CV_8UC1) return -1;
        for (int r = 0; r < side; ++r) std::memcpy(out + (size_t)r * side, img.ptr<uint8_t>(r), side);
        return 0;
    } catch (...) {
        return -1;
    }
}

int ps_bm_resize_linear_f32(const float *src, int sw, int sh, float *dst, int dw, int dh) {
    try {
        cv::Mat s(sh, sw, CV_32FC1, (void *)src);
        cv::Mat d(dh, dw, CV_32FC1, dst);
        cv::resize(s, d, cv::Size(dw, dh), 0, 0, cv::INTER_LINEAR);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_remap_nearest_u8(const uint8_t *src, int sw, int sh, const float *mx, const float *my, int dw, int dh, uint8_t border,
                           uint8_t *dst) {
    try {
        cv::Mat s(sh, sw, CV_8UC1, (void *)src);
        cv::Mat X(dh, dw, CV_32FC1, (void *)mx), Y(dh, dw, CV_32FC1, (void *)my);
        cv::Mat d(dh, dw, CV_8UC1, dst);
        cv::remap(s, d, X, Y, cv::INTER_NEAREST, cv::BORDER_CONSTANT, cv::Scalar(border));
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_fill_hull(uint8_t *img, int w, int h, const int32_t *pts, int n, int value) {
    try {
        cv::Mat P(n, 2, CV_32SC1, (void *)pts);
        cv::Mat hull;
        cv::convexHull(P, hull);
        cv::Mat m(h, w, CV_8UC1, img);
        cv::fillConvexPoly(m, hull, cv::Scalar(value));
        return 0;
    } catch (...) {
        return -1;
    }
}

int ps_bm_fill_convex(uint8_t *img, int w, int h, const int32_t *pts, int n, int value) {
    try {
        cv::Mat P(n, 2, CV_32SC1, (void *)pts);
        cv::Mat m(h, w, CV_8UC1, img);
        cv::fillConvexPoly(m, P, cv::Scalar(value));
        return 0;
    } catch (...) {
        return -1;
    }
}

int ps_bm_resize_area_u8(const uint8_t *src, int sw, int sh, size_t srcRowBytes, int ch, uint8_t *dst, int dw, int dh) {
    try {
        cv::Mat s(sh, sw, CV_8UC(ch), (void *)src, srcRowBytes);
        cv::Mat d(dh, dw, CV_8UC(ch), dst);
        cv::resize(s, d, cv::Size(dw, dh), 0, 0, cv::INTER_AREA);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_gaussian_u8(const uint8_t *src, int w, int h, size_t srcRowBytes, int ch, double sigma, uint8_t *dst) {
    try {
        cv::Mat s(h, w, CV_8UC(ch), (void *)src, srcRowBytes);
        cv::Mat d(h, w, CV_8UC(ch), dst);
        cv::GaussianBlur(s, d, cv::Size(0, 0), sigma);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_gaussian_f32(const float *src, int w, int h, double sigma, float *dst) {
    try {
        cv::Mat s(h, w, CV_32FC1, (void *)src);
        cv::Mat d(h, w, CV_32FC1, dst);
        cv::GaussianBlur(s, d, cv::Size(0, 0), sigma);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_bgr2hsv(const uint8_t *src, int w, int h, size_t srcRowBytes, uint8_t *dst) {
    try {
        cv::Mat s(h, w, CV_8UC3, (void *)src, srcRowBytes);
        cv::Mat d(h, w, CV_8UC3, dst);
        cv::cvtColor(s, d, cv::COLOR_BGR2HSV);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

int ps_bm_open_ellipse(uint8_t *img, int w, int h, int ksize) {
    try {
        cv::Mat m(h, w, CV_8UC1, img);
        cv::Mat out;
        cv::morphologyEx(m, out, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(ksize, ksize)));
        out.copyTo(m);
        return 0;
    } catch (...) {
        return -1;
    }
}

int ps_bm_lstsq(const double *X, int m, int n, const double *y, double *coef) {
    // LAPACK 是列主元：把行优先的 X 转成列优先；b 至少 max(m, n) 行
    __LAPACK_int M = m, N = n, NRHS = 1, LDA = m, LDB = m > n ? m : n, rank = 0, info = 0;
    std::vector<double> A((size_t)m * n), B((size_t)LDB, 0.0), S((size_t)(m < n ? m : n));
    for (int i = 0; i < m; ++i)
        for (int j = 0; j < n; ++j) A[(size_t)j * m + i] = X[(size_t)i * n + j];
    for (int i = 0; i < m; ++i) B[i] = y[i];
    double rcond = DBL_EPSILON * (double)(m > n ? m : n);
    double wq = 0;
    __LAPACK_int iwq = 0, lwork = -1;
    dgelsd_(&M, &N, &NRHS, A.data(), &LDA, B.data(), &LDB, S.data(), &rcond, &rank, &wq, &lwork, &iwq, &info);
    if (info != 0) return -1;
    lwork = (__LAPACK_int)wq;
    std::vector<double> work((size_t)lwork);
    std::vector<__LAPACK_int> iwork((size_t)(iwq > 1 ? iwq : 1));
    dgelsd_(&M, &N, &NRHS, A.data(), &LDA, B.data(), &LDB, S.data(), &rcond, &rank, work.data(), &lwork, iwork.data(), &info);
    if (info != 0) return -1;
    for (int j = 0; j < n; ++j) coef[j] = B[j];
    return (int)rank;
}

PSBMUndistortMap *ps_bm_undistort_create(const double *K4, const double *D, int nD, int w, int h) {
    try {
        cv::Mat K = (cv::Mat_<double>(3, 3) << K4[0], 0, K4[2], 0, K4[1], K4[3], 0, 0, 1.0);
        cv::Mat dist(1, nD, CV_64FC1, (void *)D);
        auto *m = new PSBMUndistortMap();
        cv::initUndistortRectifyMap(K, dist, cv::noArray(), K, cv::Size(w, h), CV_16SC2, m->map1, m->map2);
        m->w = w;
        m->h = h;
        return m;
    } catch (...) {
        return nullptr;
    }
}

int ps_bm_undistort_apply(const PSBMUndistortMap *map, const uint8_t *src, size_t srcRowBytes, int ch, uint8_t *dst, size_t dstRowBytes) {
    try {
        cv::Mat s(map->h, map->w, CV_8UC(ch), (void *)src, srcRowBytes);
        cv::Mat d(map->h, map->w, CV_8UC(ch), dst, dstRowBytes);
        cv::remap(s, d, map->map1, map->map2, cv::INTER_LINEAR, cv::BORDER_CONSTANT);
        return d.data == (uchar *)dst ? 0 : -1;
    } catch (...) {
        return -1;
    }
}

void ps_bm_undistort_destroy(PSBMUndistortMap *map) { delete map; }

}  // extern "C"
