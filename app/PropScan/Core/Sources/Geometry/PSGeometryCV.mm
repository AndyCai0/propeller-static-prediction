// 全局几何的 OpenCV 与 LAPACK 外壳（2026-09-25，第二阶段第三批 C）。接口见 PSGeometryCV.h。
// 传给 OpenCV 的数组类型与 cv2 从 numpy 转成的 cv::Mat 相同，走同一条代码路径（OpenCV 4.11.0，与 pipeline 的 cv2 同版本）。
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdocumentation"
#pragma clang diagnostic ignored "-Wdocumentation-unknown-command"
#pragma clang diagnostic ignored "-Wquoted-include-in-framework-header"
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#pragma clang diagnostic pop
#include <cmath>
#include <vector>
#include "PSGeometryCV.h"

// Accelerate 的旧 LAPACK 接口（与 OpenCV、numpy 的 dgesdd 同一例程；整数为 32 位）
extern "C" int dgesdd_(char *jobz, int *m, int *n, double *a, int *lda, double *s, double *u, int *ldu, double *vt, int *ldvt,
                       double *work, int *lwork, int *iwork, int *info);

extern "C" int ps_prop_pick_select(const uint8_t *mask, int32_t w, int32_t h, int32_t stride, PSPropPick *out) {
    if (!mask || !out || w <= 0 || h <= 0 || stride < w) return 0;
    *out = PSPropPick{};
    cv::Mat m(h, w, CV_8U, const_cast<uint8_t *>(mask), (size_t)stride);
    cv::Mat lab, stats, cent;
    int ncomp = cv::connectedComponentsWithStats(m, lab, stats, cent, 8, CV_32S);
    out->n_components = ncomp;
    const int ws = w, hs = h;
    bool have = false;
    int bestArea = 0;
    for (int c = 1; c < ncomp; c++) {
        const int *st = stats.ptr<int>(c);
        int x = st[cv::CC_STAT_LEFT], y = st[cv::CC_STAT_TOP], bw = st[cv::CC_STAT_WIDTH], bh = st[cv::CC_STAT_HEIGHT];
        int area = st[cv::CC_STAT_AREA];
        if (area < 400 || x <= 1 || y <= 1 || x + bw >= ws - 1 || y + bh >= hs - 1) continue;
        // (lab == c) 的外轮廓：只在这一块的外接矩形四周各加 1 像素里找（这块不碰画面边，所以矩形加 1 像素仍在画面内），
        // 轮廓点与在整幅图上找相同（按行扫描先遇到的点相同，逐点跟踪只看邻近像素），offset 换回整幅坐标
        cv::Rect r(x - 1, y - 1, bw + 2, bh + 2);
        cv::Mat sub = (lab(r) == c);
        sub.convertTo(sub, CV_8U, 1.0 / 255.0);
        std::vector<std::vector<cv::Point>> cnts;
        cv::findContours(sub, cnts, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE, cv::Point(x - 1, y - 1));
        if (cnts.empty()) continue;
        size_t bi = 0;
        double ba = cv::contourArea(cnts[0]);
        for (size_t i = 1; i < cnts.size(); i++) {           // Python 的 max(cnt, key=contourArea)：取第一个最大的
            double a = cv::contourArea(cnts[i]);
            if (a > ba) { ba = a; bi = i; }
        }
        const std::vector<cv::Point> &cnt = cnts[bi];
        cv::RotatedRect rr = cv::minAreaRect(cnt);
        double rw = rr.size.width, rh = rr.size.height;
        double long_ = std::max(rw, rh), short_ = std::max(std::min(rw, rh), 1.0);
        std::vector<cv::Point> hull;
        cv::convexHull(cnt, hull, false, true);
        double solidity = (double)area / std::max(cv::contourArea(hull), 1.0);
        if (long_ / short_ < 3.0 || solidity < 0.45) continue;
        if (!have || area > bestArea) {
            cv::Point2f box[4];
            rr.points(box);                                        // cv2.boxPoints
            auto nrm = [](cv::Point2f a, cv::Point2f b) { float dx = a.x - b.x, dy = a.y - b.y; return std::sqrt(dx * dx + dy * dy); };
            float d01 = nrm(box[0], box[1]), d12 = nrm(box[1], box[2]);
            cv::Point2f e1, e2;
            if (d01 < d12) {
                e1 = cv::Point2f(0.5f * (box[0].x + box[1].x), 0.5f * (box[0].y + box[1].y));
                e2 = cv::Point2f(0.5f * (box[2].x + box[3].x), 0.5f * (box[2].y + box[3].y));
            } else {
                e1 = cv::Point2f(0.5f * (box[1].x + box[2].x), 0.5f * (box[1].y + box[2].y));
                e2 = cv::Point2f(0.5f * (box[3].x + box[0].x), 0.5f * (box[3].y + box[0].y));
            }
            have = true;
            bestArea = area;
            out->area = area;
            out->rx = rr.center.x; out->ry = rr.center.y;
            out->e1x = e1.x; out->e1y = e1.y; out->e2x = e2.x; out->e2y = e2.y;
        }
    }
    out->found = have ? 1 : 0;
    return 1;
}

extern "C" int ps_svd_first_right(const double *rowMajor, int32_t m, double vt0[3]) {
    if (!rowMajor || m < 1) return 0;
    int M = m, N = 3, lda = m, ldu = m, ldvt = 3, info = 0;
    int K = std::min(M, N);
    std::vector<double> a((size_t)M * N);
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) a[(size_t)j * M + i] = rowMajor[(size_t)i * N + j];     // 列主序（numpy 交给 LAPACK 前同样转成 Fortran 序）
    std::vector<double> s(K), u((size_t)ldu * K), vt((size_t)ldvt * N);
    std::vector<int> iwork(8 * K);
    char jobz = 'S';
    int lwork = -1;
    double wq = 0;
    dgesdd_(&jobz, &M, &N, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, &wq, &lwork, iwork.data(), &info);
    if (info != 0) return 0;
    lwork = (int)wq;
    std::vector<double> work(std::max(1, lwork));
    dgesdd_(&jobz, &M, &N, a.data(), &lda, s.data(), u.data(), &ldu, vt.data(), &ldvt, work.data(), &lwork, iwork.data(), &info);
    if (info != 0) return 0;
    for (int j = 0; j < 3; j++) vt0[j] = vt[(size_t)j * ldvt + 0];                        // VT 第 0 行
    return 1;
}

extern "C" void ps_fill_poly_roi(const int32_t *xy, int32_t n, int32_t w, int32_t h, uint8_t *out) {
    cv::Mat roi(h, w, CV_8U, out);
    if (n >= 3) {
        roi.setTo(0);
        std::vector<std::vector<cv::Point>> pp(1);
        for (int i = 0; i < n; i++) pp[0].push_back(cv::Point(xy[2 * i], xy[2 * i + 1]));
        cv::fillPoly(roi, pp, cv::Scalar(1));
    } else {
        roi.setTo(1);
    }
}
