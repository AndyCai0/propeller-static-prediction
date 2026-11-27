import Foundation
import PropScanCore
import ARKit

/// 桌面模式的实时角度提示。算法与调度都在 PropScanCore（CaptureGuide.swift 的 GuideEngine），Mac 端实时接收时用的是同一份；
/// 这里只负责从 ARFrame 取数据。会话的 pose_source 为 board（桌面上有 iPad 显示的标记板）时引擎用板模式找桨，不用颜色判据。
/// 真机情况：找桨与定位 2026-09-21 在真机上工作过；之后加的色度判据只在 Mac 上用真机数据回放检验过，见 README §3.7。
final class CaptureGuide {
    typealias State = GuideStatus

    struct Box {
        var location: PropLocation
        var radius: Float
        var qualifies: Bool
    }

    var onState: ((State) -> Void)? {
        didSet { engine.onStatus = onState }
    }
    var onLocated: ((PropLocation) -> Void)? {
        didSet { engine.onLocated = onLocated }
    }
    /// 测厚度的格子里一段刚够数时调用（在 ARKit 送帧的线程上）。
    var onThicknessPass: (([String: Any]) -> Void)? {
        didSet { engine.onThicknessPass = onThicknessPass }
    }
    /// 板模式重新锚定后板相对参照平移变了 5 mm 以上时调用（ARKit 时刻、平移，米），写进 events.jsonl 的 board_reanchor（2026-10-04）。
    var onReanchor: ((Double, SIMD3<Float>) -> Void)? {
        didSet { engine.onReanchor = onReanchor }
    }
    /// 重新锚定用的 ArUco 板位姿求解（OpenCV），板模式才有；只在引擎的 work 队列上用
    private var anchorSolver: BoardAnchorSolver?
    /// 覆盖图的板位姿判定 board_gate_v1（OpenCV，2026-11-20）；只在引擎的 gate 队列上用
    private var gateSolver: BoardGateV1?

    private let engine: GuideEngine
    var nominalRadius: Float? { engine.nominalRadius }

    /// 按会话的 meta.json 建：平放桌面且 pose_source 为 board 时是板模式（GuideEngine(meta:)）。
    init(meta: SessionMeta) {
        engine = GuideEngine(meta: meta)
        // 板模式：每 0.25 秒在 1/4 大小的灰度图上解 ArUco 板位姿，框跟着板走，不跟着 ARKit 世界系漂（2026-10-04，DESIGN.md §13.37）
        if engine.boardMode, let solver = BoardAnchorSolver(board: meta.board) {
            anchorSolver = solver
            engine.boardAnchorSolver = { luma, w, h, cam, t in solver.solve(luma: luma, width: w, height: h, camera: cam, time: t) }
        }
        // 覆盖图只认本身按 board_gate_v1 判定合格的帧（2026-11-20，Andy 定：与流水线标准完全一样）；规则写进 meta.json 的 board_gate
        if engine.boardMode, let gate = BoardGateV1(board: meta.board) {
            gateSolver = gate
            engine.boardGateSolver = { luma, w, h, cam in gate.evaluate(luma: luma, width: w, height: h, camera: cam) }
        }
    }

    var boardMode: Bool { engine.boardMode }

    /// 明暗格的记到情况（2026-10-10）：覆盖图上位置够但闪光灯没记到的格画黄色，提示让停下等开灯。
    func setTorchCells(pairs: [Int], minPairs: Int, ringSectors: [Int]) {
        engine.setTorchCells(pairs: pairs, minPairs: minPairs, ringSectors: ringSectors)
    }

    func distance(from position: SIMD3<Float>) -> Double? { engine.distance(from: position) }

    /// 由相邻两帧的相机位姿估计运动模糊（像素）。内参用当前帧的。
    func motionBlur(previous: simd_float4x4, current frame: ARFrame, dt: Double) -> Double? {
        let cur = Self.camera(frame)
        var prev = cur
        prev.transform = previous
        return engine.motionBlur(previous: prev, current: cur, dt: dt, exposure: frame.camera.exposureDuration)
    }

    static func camera(_ frame: ARFrame) -> GuideCamera {
        GuideCamera(transform: frame.camera.transform,
                    fx: frame.camera.intrinsics.columns.0.x, fy: frame.camera.intrinsics.columns.1.y,
                    cx: frame.camera.intrinsics.columns.2.x, cy: frame.camera.intrinsics.columns.2.y,
                    width: Int(frame.camera.imageResolution.width), height: Int(frame.camera.imageResolution.height))
    }

    func boxSnapshot() -> Box? {
        engine.box().map { Box(location: $0.location, radius: $0.radius, qualifies: $0.qualifies) }
    }

    /// 板模式：画面上要画的标记板外形（世界系）。板已知时是板的四个角；还不知道时只在最近 1.5 秒内认出过板时有。
    func boardOutlineSnapshot() -> [SIMD3<Float>]? { engine.boardOutline() }

    /// 板模式：程序找到的东西（世界系折线），第 1 步是分出的中线，第 2 步是低角度量到的上下沿与中间高度（2026-10-03）。
    func locateMarksSnapshot() -> [[SIMD3<Float>]]? { engine.locateMarks() }

    /// 采集刚开始时界面上显示的状态（板模式是第 1 步的提示）。
    var initialState: State { engine.initialStatus() }

    func summary() -> [String: Any] { engine.summary() }

    func drain(completion: @escaping () -> Void) { engine.drain(completion: completion) }

    /// saved：这一帧是否会被保存（开着原始记录或实时传到 Mac 时每帧都保存，否则只有抽稀后写出的帧）。
    func process(_ frame: ARFrame, blurPx: Double?, saved: Bool, depth: () -> ([Float], [UInt8]?, Int, Int)?) {
        let cam = Self.camera(frame)
        var tracking = false
        if case .normal = frame.camera.trackingState { tracking = true }
        engine.process(camera: cam, timestamp: frame.timestamp, tracking: tracking, blurPx: blurPx, saved: saved, inputsFor: { req in
            // 需要的数据在这里同步取出，不把 ARFrame 留到另一个队列上（ARKit 保留的帧太多会停止送帧）。
            // 2026-10-04：彩色小图只在引擎要时取（板模式定下后只有低角度正前方要）；灰度图（重新锚定用）也只在要时取
            guard let (d, conf, dw, dh) = depth() else { return nil }
            var rgb: [UInt8] = [], gw = 0, gh = 0
            if req.rgb {
                guard let g = Self.rgbGrid(frame.capturedImage, width: 320) else { return nil }
                (rgb, gw, gh) = g
            }
            var inp = GuideInputs(rgb: rgb, gridW: gw, gridH: gh, depth: d, conf: conf, depthW: dw, depthH: dh)  // 深度由调用方每帧转一次后共用（2026-10-03）
            if req.luma, let l = Self.lumaDown(frame.capturedImage, factor: req.lumaFactor) {
                inp.luma = l.0; inp.lumaW = l.1; inp.lumaH = l.2
            }
            return inp
        }, fullLuma: { Self.lumaFull(frame.capturedImage) })
    }

    /// 原图尺寸的亮度平面，复制成行宽等于宽的数组（board_gate_v1 判定用，2026-11-20；约 8 MB，每秒至多约 10 次）。
    static func lumaFull(_ pb: CVPixelBuffer) -> (luma: [UInt8], width: Int, height: Int)? {
        guard CVPixelBufferGetPlaneCount(pb) >= 1 else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let w = CVPixelBufferGetWidthOfPlane(pb, 0), h = CVPixelBufferGetHeightOfPlane(pb, 0)
        let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
        guard w > 0, h > 0 else { return nil }
        var out = [UInt8](repeating: 0, count: w * h)
        out.withUnsafeMutableBytes { dst in
            for y in 0..<h { memcpy(dst.baseAddress! + y * w, yBase + y * stride, w) }
        }
        return (out, w, h)
    }

    /// 亮度平面按 factor 缩小（重新锚定解 ArUco 板位姿用，2026-10-04）。
    static func lumaDown(_ pb: CVPixelBuffer, factor: Int) -> ([UInt8], Int, Int)? {
        guard CVPixelBufferGetPlaneCount(pb) >= 1 else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return nil }
        let r = GuideInputs.lumaDown(y: yBase.assumingMemoryBound(to: UInt8.self), yStride: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                                     width: CVPixelBufferGetWidthOfPlane(pb, 0), height: CVPixelBufferGetHeightOfPlane(pb, 0), factor: factor)
        return r.map { ($0.luma, $0.w, $0.h) }
    }

    // MARK: 从像素缓冲取数据

    static func rgbGrid(_ pb: CVPixelBuffer, width gw: Int) -> ([UInt8], Int, Int)? {
        guard CVPixelBufferGetPlaneCount(pb) >= 2 else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        guard let yBase = CVPixelBufferGetBaseAddressOfPlane(pb, 0), let cBase = CVPixelBufferGetBaseAddressOfPlane(pb, 1) else { return nil }
        let r = GuideColour.rgbGrid(y: yBase.assumingMemoryBound(to: UInt8.self), yStride: CVPixelBufferGetBytesPerRowOfPlane(pb, 0),
                                    cbcr: cBase.assumingMemoryBound(to: UInt8.self), cbcrStride: CVPixelBufferGetBytesPerRowOfPlane(pb, 1),
                                    width: CVPixelBufferGetWidthOfPlane(pb, 0), height: CVPixelBufferGetHeightOfPlane(pb, 0), gridWidth: gw)
        return r.map { ($0.rgb, $0.w, $0.h) }
    }

    static func floats(_ pb: CVPixelBuffer) -> ([Float], Int, Int)? {
        guard CVPixelBufferGetPixelFormatType(pb) == kCVPixelFormatType_DepthFloat32 else { return nil }
        CVPixelBufferLockBaseAddress(pb, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
        let w = CVPixelBufferGetWidth(pb), h = CVPixelBufferGetHeight(pb), rowBytes = CVPixelBufferGetBytesPerRow(pb)
        guard let base = CVPixelBufferGetBaseAddress(pb) else { return nil }
        var out = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
            for x in 0..<w { out[y * w + x] = row[x] }
        }
        return (out, w, h)
    }
}
