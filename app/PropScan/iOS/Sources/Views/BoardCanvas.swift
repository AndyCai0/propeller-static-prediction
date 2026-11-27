import SwiftUI
#if canImport(PropScanCore)
import PropScanCore
#endif

/// 按物理尺寸画标记板：白底（含四周白边）加黑格，矢量矩形，不用位图缩放。
/// 黑格的位置由 PropScanCore 的 BoardDrawing.blackRects 给出，全部放进同一条路径一次填充，相邻黑格之间没有抗锯齿白缝。
/// 这个文件只依赖 SwiftUI：pipeline/tools/render_board_check.swift 在 Mac 上把它和 BoardDrawing.swift 一起编译，
/// 用 ImageRenderer 渲染同一个视图，再用 OpenCV 检测标记做核对（所以上面的 import 写成可选）。
struct BoardCanvas: View {
    let board: DisplayBoardSpec
    /// 每 pt 多少毫米。
    let mmPerPoint: Double

    var body: some View {
        let size = BoardDrawing.boardSize(board, mmPerUnit: mmPerPoint)
        let rects = BoardDrawing.blackRects(board, mmPerUnit: mmPerPoint)
        Canvas { ctx, _ in
            ctx.fill(Path(CGRect(origin: .zero, size: size)), with: .color(.white))
            var path = Path()
            for r in rects { path.addRect(r) }
            ctx.fill(path, with: .color(.black))
        }
        .frame(width: size.width, height: size.height)
    }
}
