import Foundation
import simd

/// 实时角度提示的重新锚定用的板位姿（2026-10-04 加，DESIGN.md §13.37）。
///
/// 10-04 18:09 的真机会话里 ARKit 世界系相对实物漂了 20 到 77 mm，框固定在世界系里就离开了桨。手机与 Mac 端每 0.25 秒在缩小的灰度图
/// （原图的 1/4，3840×2160 → 960×540）上解一次 ArUco 板位姿（BoardPoseEstimator，与流水线 propscan/board.py 同一做法：
/// 检测标记、IPPE 加迭代 PnP、无畸变针孔模型，不补偿标记向内偏差），按这一帧的 ARKit 相机位姿换到当时的世界系，
/// 交给 BoardPropLocator.addAnchor。同一份数据上 1/4 灰度图与 4K 原图解出的板中心相差中位 0.08 mm、九成 0.43 mm，解出率 358/392 对 360/392，
/// Mac 上每帧约 3 ms（scratchpad 的 aruco_scale.py）。
///
/// 不是线程安全的：只在 GuideEngine 的 work 队列上用。
public final class BoardAnchorSolver {
    public let estimator: BoardPoseEstimator
    public let minMarkers: Int

    /// board：会话 meta.json 的 board（type 为 aruco_grid）。
    public init?(board: BoardSpec, minMarkers: Int = 4) {
        guard board.type == "aruco_grid" else { return nil }
        let g = ArucoGridBoard(cols: board.cols, rows: board.rows, markerMM: board.marker_mm, gapMM: board.gap_mm, dictName: board.dict)
        guard let e = BoardPoseEstimator(board: g, minMarkers: minMarkers) else { return nil }
        estimator = e
        self.minMarkers = minMarkers
    }

    /// luma：缩小后的灰度图（行主序，一个像素一个字节）；camera：这一帧的相机（原图尺寸的内参、ARKit 相机到世界的变换）。
    /// 解不出（标记不够、PnP 失败）时为 nil。门槛（RMS、标记数、法向）在 BoardPropLocator.addAnchor 里判。
    public func solve(luma: [UInt8], width w: Int, height h: Int, camera: GuideCamera, time: Double) -> BoardAnchorSighting? {
        guard luma.count >= w * h, w > 0, h > 0, camera.width > 0 else { return nil }
        let det = luma.withUnsafeBufferPointer { buf -> BoardDetection in
            estimator.detect(gray: buf.baseAddress!, width: w, height: h, rowBytes: w)
        }
        guard det.count >= minMarkers else { return nil }
        let cam = camera.scaled(toWidth: w, height: h)
        guard let pnp = estimator.solve(det, K: (Double(cam.fx), Double(cam.fy), Double(cam.cx), Double(cam.cy))) else { return nil }
        return Self.sighting(pnp.T, rmsPx: Float(pnp.rms) * Float(camera.width) / Float(w), markers: det.count, camera: camera, time: time)
    }

    /// T_cam_from_board（OpenCV 相机轴，毫米）→ 板原点、x 轴、法向在世界系里（米）。
    /// ARKit 相机轴：x 向右、y 向上、z 向后；OpenCV：x 向右、y 向下、z 向前，所以相机系里先把 y、z 取反。
    public static func sighting(_ T: Mat4, rmsPx: Float, markers: Int, camera: GuideCamera, time: Double) -> BoardAnchorSighting {
        let c = camera.transform.columns
        let cx = simd_make_float3(c.0), cy = simd_make_float3(c.1), cz = simd_make_float3(c.2), p = simd_make_float3(c.3)
        func toWorldDir(_ v: SIMD3<Float>) -> SIMD3<Float> { v.x * cx - v.y * cy - v.z * cz }
        let t = SIMD3<Float>(Float(T[0, 3]), Float(T[1, 3]), Float(T[2, 3])) / 1000
        let rx = SIMD3<Float>(Float(T[0, 0]), Float(T[1, 0]), Float(T[2, 0]))
        let rz = SIMD3<Float>(Float(T[0, 2]), Float(T[1, 2]), Float(T[2, 2]))
        return BoardAnchorSighting(time: time, origin: p + toWorldDir(t), xAxis: simd_normalize(toWorldDir(rx)),
                                   normal: simd_normalize(toWorldDir(rz)), markers: markers, rmsPx: rmsPx)
    }
}
