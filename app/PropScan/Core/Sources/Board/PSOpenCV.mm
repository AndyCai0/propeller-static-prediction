// PSOpenCV.h 的实现（Objective-C++）。只用 OpenCV 的 C++ 接口，不引入 Foundation，避免 Apple 头文件的宏与 OpenCV 冲突。
// OpenCV 头文件里的文档注释不合 clang 的 -Wdocumentation 检查（Xcode 默认打开），只在这里关掉
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#pragma clang diagnostic ignored "-Wdocumentation-deprecated-sync"
#include <opencv2/core.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/objdetect/aruco_detector.hpp>
#pragma clang diagnostic pop

#include <cstring>
#include <vector>

#include "PSOpenCV.h"

struct PSArucoDetector {
    cv::aruco::ArucoDetector detector;
};

extern "C" {

const char *ps_opencv_version(void) { return CV_VERSION; }

void ps_opencv_set_num_threads(int n) { cv::setNumThreads(n); }

int ps_opencv_get_num_threads(void) { return cv::getNumThreads(); }

PSArucoDetector *ps_aruco_create(int dictionary, int refinement, int refinementWinSize) {
    try {
        cv::aruco::DetectorParameters params;
        params.cornerRefinementMethod = refinement;
        params.cornerRefinementWinSize = refinementWinSize;
        cv::aruco::Dictionary dict = cv::aruco::getPredefinedDictionary(dictionary);
        return new PSArucoDetector{cv::aruco::ArucoDetector(dict, params)};
    } catch (...) {
        return nullptr;
    }
}

void ps_aruco_destroy(PSArucoDetector *detector) { delete detector; }

int ps_aruco_detect(PSArucoDetector *detector, const uint8_t *gray, int width, int height, size_t rowBytes,
                    int32_t *ids, float *corners, int maxMarkers) {
    try {
        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(gray), rowBytes);
        // cv2 的 detectMarkers 返回 (corners, ids, rejected)：三个输出都要，这里也给 rejected 一个输出
        std::vector<std::vector<cv::Point2f>> c, rejected;
        std::vector<int> i;
        detector->detector.detectMarkers(img, c, i, rejected);
        int n = (int)i.size();
        int m = n < maxMarkers ? n : maxMarkers;
        for (int k = 0; k < m; k++) {
            ids[k] = i[k];
            for (int j = 0; j < 4; j++) {
                corners[k * 8 + j * 2] = c[k][j].x;
                corners[k * 8 + j * 2 + 1] = c[k][j].y;
            }
        }
        return n;
    } catch (...) {
        return -1;
    }
}

int ps_board_gate_v1_corners(PSArucoDetector *detector, const uint8_t *full, int width, int height, size_t rowBytes,
                             int downscale, int fullWin, int maxIter, double eps,
                             int32_t *ids, float *corners, int maxMarkers) {
    try {
        const int f = downscale;
        if (f < 1 || width < f || height < f) return -1;
        const int w = width / f, h = height / f;
        const uint32_t n = (uint32_t)(f * f);
        cv::Mat small(h, w, CV_8UC1);
        for (int j = 0; j < h; j++) {
            uint8_t *dst = small.ptr<uint8_t>(j);
            for (int i = 0; i < w; i++) {
                uint32_t s = 0;
                for (int b = 0; b < f; b++) {
                    const uint8_t *row = full + (size_t)(j * f + b) * rowBytes + (size_t)i * f;
                    for (int a = 0; a < f; a++) s += row[a];
                }
                dst[i] = (uint8_t)((s + n / 2) / n);
            }
        }
        std::vector<std::vector<cv::Point2f>> c, rejected;
        std::vector<int> i;
        detector->detector.detectMarkers(small, c, i, rejected);
        int total = (int)i.size();
        int m = total < maxMarkers ? total : maxMarkers;
        if (m <= 0) return total;
        std::vector<cv::Point2f> pts;
        pts.reserve(4 * m);
        const float sf = (float)f, off = (float)((f - 1) / 2.0);
        for (int k = 0; k < m; k++)
            for (int j = 0; j < 4; j++) pts.emplace_back(c[k][j].x * sf + off, c[k][j].y * sf + off);
        cv::Mat img(height, width, CV_8UC1, const_cast<uint8_t *>(full), rowBytes);
        cv::cornerSubPix(img, pts, cv::Size(fullWin, fullWin), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::MAX_ITER | cv::TermCriteria::EPS, maxIter, eps));
        for (int k = 0; k < m; k++) {
            ids[k] = i[k];
            for (int j = 0; j < 4; j++) {
                corners[k * 8 + j * 2] = pts[4 * k + j].x;
                corners[k * 8 + j * 2 + 1] = pts[4 * k + j].y;
            }
        }
        return total;
    } catch (...) {
        return -1;
    }
}

int ps_find_homography(const double *src, const double *dst, int n, double *H) {
    try {
        cv::Mat s(n, 2, CV_64F, const_cast<double *>(src)), d(n, 2, CV_64F, const_cast<double *>(dst));
        cv::Mat h = cv::findHomography(s, d, 0);
        if (h.empty()) return 0;
        cv::Mat h64;
        h.convertTo(h64, CV_64F);
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) H[r * 3 + c] = h64.at<double>(r, c);
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_perspective_transform(const double *pts, int n, const double *H, double *out) {
    try {
        cv::Mat p(n, 1, CV_64FC2, const_cast<double *>(pts));
        cv::Mat h(3, 3, CV_64F, const_cast<double *>(H));
        cv::Mat o;
        cv::perspectiveTransform(p, o, h);
        std::memcpy(out, o.ptr<double>(), sizeof(double) * 2 * n);
        return 1;
    } catch (...) {
        return -1;
    }
}

int ps_solve_pnp_ippe_iterative(const double *obj, const double *img, int n, const double *K4, const double *dist5,
                                double *rvec, double *tvec, double *R, double *proj) {
    try {
        cv::Mat O(n, 3, CV_64F, const_cast<double *>(obj)), I(n, 2, CV_64F, const_cast<double *>(img));
        cv::Mat K = (cv::Mat_<double>(3, 3) << K4[0], 0, K4[2], 0, K4[1], K4[3], 0, 0, 1);
        // 无畸变时与 cv2 传 None 相同，用 noArray()
        cv::Mat Dm;
        if (dist5) Dm = cv::Mat(1, 5, CV_64F, const_cast<double *>(dist5)).clone();
        cv::_InputArray D = dist5 ? cv::_InputArray(Dm) : cv::_InputArray(cv::noArray());
        cv::Mat rv, tv;
        bool ok = cv::solvePnP(O, I, K, D, rv, tv, false, cv::SOLVEPNP_IPPE);
        if (!ok) return 0;
        // board.py 不看第二次的返回值（第二次的 ok 直接被覆盖后没有检查），这里也不看
        cv::solvePnP(O, I, K, D, rv, tv, true, cv::SOLVEPNP_ITERATIVE);
        cv::Mat P;
        cv::projectPoints(O, rv, tv, K, D, P);
        cv::Mat Rm;
        cv::Rodrigues(rv, Rm);
        cv::Mat rv64, tv64, P64, R64;
        rv.convertTo(rv64, CV_64F);
        tv.convertTo(tv64, CV_64F);
        P.convertTo(P64, CV_64F);
        Rm.convertTo(R64, CV_64F);
        for (int k = 0; k < 3; k++) {
            rvec[k] = rv64.ptr<double>()[k];
            tvec[k] = tv64.ptr<double>()[k];
        }
        for (int r = 0; r < 3; r++)
            for (int c = 0; c < 3; c++) R[r * 3 + c] = R64.at<double>(r, c);
        std::memcpy(proj, P64.ptr<double>(), sizeof(double) * 2 * n);
        return 1;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
