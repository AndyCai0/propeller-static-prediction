import SwiftUI
import PropScanCore
import SceneKit
import ARKit

/// 后置路预览：ARSCNView 显示相机画面，叠加采集引导框线。
/// 桌面模式下找到桨之后，再叠加一个包住整支桨的框线：这一帧能计入视角覆盖时是绿色，否则是黄色。
/// 板模式（桌面上有 iPad 标记板）另画一圈橙色细线，是程序认出的标记板：板还没定下时，最近 1.5 秒内认出过板才画
/// （认出的亮块外形投到板面上）；板定下后一直画板的外形。和框线一样按世界坐标画，手机移动时跟着板走。
/// 板模式定位时（2026-10-03）另画青色细线，是程序找到的东西：第 1 步是分出的桨的中线，第 2 步和定下后的修正是低角度量到的
/// 各处上沿、下沿与中间高度（GuideEngine.locateMarks，最近 1.5 秒内有新结果时才有）。
struct CaptureSceneView: UIViewRepresentable {
    let session: ARSession
    var guide: CaptureGuide?

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        view.rendersCameraGrain = false
        view.scene = SCNScene()
        let box = SCNNode()
        box.name = "propbox"
        view.scene.rootNode.addChildNode(box)
        context.coordinator.boxNode = box
        let board = SCNNode()
        board.name = "boardoutline"
        view.scene.rootNode.addChildNode(board)
        context.coordinator.boardNode = board
        let marks = SCNNode()
        marks.name = "locatemarks"
        view.scene.rootNode.addChildNode(marks)
        context.coordinator.marksNode = marks
        context.coordinator.startTimer()
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}

    func makeCoordinator() -> Coordinator { Coordinator(guide: guide) }

    static func dismantleUIView(_ uiView: ARSCNView, coordinator: Coordinator) {
        coordinator.timer?.invalidate()
    }

    final class Coordinator {
        let guide: CaptureGuide?
        var boxNode: SCNNode?
        var boardNode: SCNNode?
        var marksNode: SCNNode?
        var timer: Timer?
        private var lastBox: CaptureGuide.Box?
        private var lastBoard: [SIMD3<Float>]?
        private var lastMarks: [[SIMD3<Float>]]?

        init(guide: CaptureGuide?) {
            self.guide = guide
        }

        func startTimer() {
            timer = Timer.scheduledTimer(withTimeInterval: 0.3, repeats: true) { [weak self] _ in
                self?.refreshBox()
                self?.refreshBoard()
                self?.refreshMarks()
            }
        }

        /// 框线由 12 根细圆柱组成（SceneKit 的线元只有 1 像素宽，在手机屏幕上看不清）。位置变了才重建，只变颜色时改材质。
        private func refreshBox() {
            guard let box = guide?.boxSnapshot(), let parent = boxNode else { return }
            let colour = box.qualifies ? UIColor.systemGreen : UIColor.systemYellow
            if let last = lastBox, last.location == box.location, last.radius == box.radius {
                if last.qualifies != box.qualifies {
                    parent.childNodes.forEach { $0.geometry?.firstMaterial?.diffuse.contents = colour }
                }
                lastBox = box
                return
            }
            lastBox = box
            parent.childNodes.forEach { $0.removeFromParentNode() }
            let c = GuideLogic.boxCorners(box.location, radius: box.radius)
            let edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
            for (a, b) in edges {
                let d = c[b] - c[a]
                let len = simd_length(d)
                guard len > 1e-5 else { continue }
                let cyl = SCNCylinder(radius: 0.0012, height: CGFloat(len))
                let m = SCNMaterial()
                m.diffuse.contents = colour
                m.lightingModel = .constant
                cyl.materials = [m]
                let n = SCNNode(geometry: cyl)
                n.simdPosition = 0.5 * (c[a] + c[b])
                n.simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: d / len)     // 圆柱的轴是本地 +Y
                parent.addChildNode(n)
            }
        }

        /// 板的外形：相邻两点之间一根细圆柱，首尾相连。外形没变时不重建，没有外形时清空。
        private func refreshBoard() {
            guard let parent = boardNode else { return }
            let pts = guide?.boardOutlineSnapshot()
            if pts == lastBoard { return }
            lastBoard = pts
            parent.childNodes.forEach { $0.removeFromParentNode() }
            guard let pts, pts.count >= 3 else { return }
            let m = SCNMaterial()
            m.diffuse.contents = UIColor.systemOrange
            m.lightingModel = .constant
            for i in 0..<pts.count {
                let a = pts[i], b = pts[(i + 1) % pts.count]
                let d = b - a
                let len = simd_length(d)
                guard len > 1e-5 else { continue }
                let cyl = SCNCylinder(radius: 0.0008, height: CGFloat(len))
                cyl.materials = [m]
                let n = SCNNode(geometry: cyl)
                n.simdPosition = 0.5 * (a + b)
                n.simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: d / len)     // 圆柱的轴是本地 +Y
                parent.addChildNode(n)
            }
        }


        /// 程序找到的东西（青色）：每条折线相邻两点之间一根细圆柱。没变时不重建，没有时清空。
        private func refreshMarks() {
            guard let parent = marksNode else { return }
            let lines = guide?.locateMarksSnapshot()
            if lines == lastMarks { return }
            lastMarks = lines
            parent.childNodes.forEach { $0.removeFromParentNode() }
            guard let lines else { return }
            let m = SCNMaterial()
            m.diffuse.contents = UIColor.systemCyan
            m.lightingModel = .constant
            for pts in lines where pts.count >= 2 {
                for i in 0..<(pts.count - 1) {
                    let a = pts[i], b = pts[i + 1]
                    let d = b - a
                    let len = simd_length(d)
                    guard len > 1e-5 else { continue }
                    let cyl = SCNCylinder(radius: 0.0007, height: CGFloat(len))
                    cyl.materials = [m]
                    let n = SCNNode(geometry: cyl)
                    n.simdPosition = 0.5 * (a + b)
                    n.simdOrientation = simd_quatf(from: SIMD3<Float>(0, 1, 0), to: d / len)
                    parent.addChildNode(n)
                }
            }
        }
    }
}
