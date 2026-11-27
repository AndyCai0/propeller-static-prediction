import Foundation

/// 板位姿判定 board_gate_v1（2026-11-20，Andy 定：手机采集时“这一帧能不能计入覆盖”与流水线“这一帧位姿合格、可用于重建”用同一套规则）。
///
/// 与流水线 pipeline/propscan/board_gate.py 的 BoardGateV1 逐步相同（各步与常数的来源写在那个文件的开头）：
/// 原图灰度 4×4 块平均缩小 → 缩小图上检测 ArUco（角点细化 SUBPIX、窗口 3）→ 角点换回原图 → 原图上 cornerSubPix（窗口 5、30 次、0.1 px）
/// → 少于 4 个标记不合格 → 物方四角按固定向内偏差 0.22 mm 补偿、IPPE 加迭代 PnP → 原图像素 RMS 超过 4.0 px 不合格 → 相机不在板上方不合格。
/// 常数改动要两边一起改并换规则名；pipeline/tools/check_board_gate_consistency.py 读两份源码核对。
/// 不是线程安全的：一个对象只在一个串行队列上用。
public final class BoardGateV1 {
    /// 常数只在 SessionMeta.swift 的 BoardGateSpec.v1 写一次（也是写进 meta.json 的 board_gate）。
    public static let spec = BoardGateSpec.v1
    public static var name: String { spec.name }
    public static var downscale: Int { spec.downscale }
    public static var smallSubpixWin: Int { spec.small_subpix_win }
    public static var fullSubpixWin: Int { spec.full_subpix_win }
    public static var subpixMaxIter: Int { spec.subpix_max_iter }
    public static var subpixEps: Double { spec.subpix_eps }
    public static var insetMM: Double { spec.inset_mm }
    public static var maxRmsPx: Double { spec.max_rms_px }
    public static var minMarkers: Int { spec.min_markers }

    public let estimator: BoardPoseEstimator
    private let detector: OpaquePointer

    public init?(board: ArucoGridBoard) {
        guard let e = BoardPoseEstimator(board: board, minMarkers: Self.minMarkers), let dict = board.dictionaryID,
              let d = ps_aruco_create(dict, 1 /* CORNER_REFINE_SUBPIX */, Int32(Self.smallSubpixWin)) else { return nil }
        e.setInset(Self.insetMM)
        estimator = e
        detector = d
    }

    public convenience init?(board: BoardSpec) {
        guard board.type == "aruco_grid" else { return nil }
        self.init(board: ArucoGridBoard(cols: board.cols, rows: board.rows, markerMM: board.marker_mm, gapMM: board.gap_mm, dictName: board.dict))
    }

    deinit { ps_aruco_destroy(detector) }

    /// 第 1 到 4 步：原图灰度 → 属于这块板的标记（角点为原图像素）。
    public func detect(gray: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int) -> BoardDetection {
        let maxN = 1024
        var ids = [Int32](repeating: 0, count: maxN)
        var cs = [Float](repeating: 0, count: maxN * 8)
        let n = Int(ps_board_gate_v1_corners(detector, gray, Int32(width), Int32(height), rowBytes, Int32(Self.downscale),
                                             Int32(Self.fullSubpixWin), Int32(Self.subpixMaxIter), Self.subpixEps, &ids, &cs, Int32(maxN)))
        var out = BoardDetection()
        if n <= 0 { return out }
        for k in 0..<min(n, maxN) where estimator.nominal[Int(ids[k])] != nil {
            out.ids.append(Int(ids[k]))
            for j in 0..<8 { out.corners.append(Double(cs[k * 8 + j])) }
        }
        return out
    }

    /// 第 1 到 9 步。K：原图尺寸的内参 fx fy cx cy。
    public func evaluate(gray: UnsafePointer<UInt8>, width: Int, height: Int, rowBytes: Int,
                         K: (Double, Double, Double, Double)) -> (outcome: BoardGateOutcome, T: Mat4?, detection: BoardDetection) {
        let det = detect(gray: gray, width: width, height: height, rowBytes: rowBytes)
        guard det.count >= Self.minMarkers else {
            return (BoardGateOutcome(reason: .fewMarkers, markers: det.count, rmsPx: nil), nil, det)
        }
        guard let pnp = estimator.solve(det, K: K), pnp.rms.isFinite, (0..<16).allSatisfy({ pnp.T.m[$0].isFinite }) else {
            return (BoardGateOutcome(reason: .pnpFailed, markers: det.count, rmsPx: nil), nil, det)
        }
        if pnp.rms > Self.maxRmsPx {
            return (BoardGateOutcome(reason: .rmsExceeded, markers: det.count, rmsPx: pnp.rms), pnp.T, det)
        }
        // 板坐标里的相机中心 z = -(R 第 3 列 · t)（与流水线相同）
        let cz = -(pnp.T[0, 2] * pnp.T[0, 3] + pnp.T[1, 2] * pnp.T[1, 3] + pnp.T[2, 2] * pnp.T[2, 3])
        if !(cz > 0) {
            return (BoardGateOutcome(reason: .cameraBelowBoard, markers: det.count, rmsPx: pnp.rms), pnp.T, det)
        }
        return (BoardGateOutcome(reason: nil, markers: det.count, rmsPx: pnp.rms), pnp.T, det)
    }

    /// 引擎用：灰度数组（原图尺寸、行宽等于宽）与这一帧的相机。
    public func evaluate(luma: [UInt8], width w: Int, height h: Int, camera: GuideCamera) -> BoardGateOutcome {
        guard luma.count >= w * h, w > 0, h > 0 else { return BoardGateOutcome(reason: .fewMarkers, markers: 0, rmsPx: nil) }
        let cam = camera.width == w ? camera : camera.scaled(toWidth: w, height: h)
        return luma.withUnsafeBufferPointer { buf in
            evaluate(gray: buf.baseAddress!, width: w, height: h, rowBytes: w,
                     K: (Double(cam.fx), Double(cam.fy), Double(cam.cx), Double(cam.cy))).outcome
        }
    }
}
