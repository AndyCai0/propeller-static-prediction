// 标记板画法核对：用 App 里同一套画法把 iPad 标记板画成 PNG，交给 check_app_board.py 用 OpenCV 检测。
// 由 check_app_board.py 编译并运行，编译时带上 App 的三个源文件：
//   Core/Sources/BoardDrawing.swift（黑格矩形的纯函数）、Core/Sources/SessionMeta.swift（BoardSpec.ipad13）、
//   iOS/Sources/Views/BoardCanvas.swift（iPad 上画板的 SwiftUI 视图，只依赖 SwiftUI）。
// 用法：render_board_check <board_ipad.json> <输出目录>
// 板外的颜色按 JSON 的 display.background_rgb（与 BoardDisplayView 相同；缺省中灰 128）。
// 输出三张图和 render_params.json：
//   board_app_10pxmm.png        CoreGraphics 按 BoardDrawing.blackPath 一次填充，10 像素/毫米，四周加 20 mm 板外颜色
//   board_app_ipad13_native.png SwiftUI ImageRenderer 渲染 BoardCanvas，1376×1032 pt、每 pt 0.19242 mm、2 倍，即 13 英寸 iPad 横屏的像素
//   board_app_separate_fills.png 对照：同样的矩形在同样的像素比例下逐个分开填充，用来确认白缝检查能查出分开填充的缝
import Foundation
import CoreGraphics
import ImageIO
import SwiftUI
import UniformTypeIdentifiers

func fail(_ msg: String) -> Never {
    FileHandle.standardError.write((msg + "\n").data(using: .utf8)!)
    exit(1)
}

func writePNG(_ image: CGImage, _ url: URL) {
    guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.png.identifier as CFString, 1, nil) else {
        fail("无法写 \(url.path)")
    }
    CGImageDestinationAddImage(dest, image, nil)
    if !CGImageDestinationFinalize(dest) { fail("无法写 \(url.path)") }
}

/// 板外颜色换成灰度（BT.601 亮度，与 OpenCV 读灰度图的换算相同），0 到 1。
func backgroundGrey(_ board: DisplayBoardSpec) -> Double {
    let c = board.display.backgroundRGB
    return 0.299 * c.r + 0.587 * c.g + 0.114 * c.b
}

/// 灰度位图：板外颜色（换成灰度）、白板、黑格。separate = true 时每个矩形单独填充（对照用）。
func renderCG(_ board: DisplayBoardSpec, mmPerPx: Double, canvas: CGSize, origin: CGPoint, separate: Bool) -> CGImage {
    let w = Int(canvas.width.rounded()), h = Int(canvas.height.rounded())
    guard let ctx = CGContext(data: nil, width: w, height: h, bitsPerComponent: 8, bytesPerRow: 0,
                              space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else {
        fail("无法建位图")
    }
    // CoreGraphics 原点在左下，翻成左上，与屏幕坐标一致。
    ctx.translateBy(x: 0, y: CGFloat(h))
    ctx.scaleBy(x: 1, y: -1)
    ctx.setShouldAntialias(true)
    ctx.setFillColor(gray: backgroundGrey(board), alpha: 1)
    ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
    let size = BoardDrawing.boardSize(board, mmPerUnit: mmPerPx)
    ctx.setFillColor(gray: 1, alpha: 1)
    ctx.fill(CGRect(origin: origin, size: size))
    ctx.setFillColor(gray: 0, alpha: 1)
    if separate {
        for r in BoardDrawing.blackRects(board, mmPerUnit: mmPerPx) {
            ctx.fill(r.offsetBy(dx: origin.x, dy: origin.y))
        }
    } else {
        ctx.addPath(BoardDrawing.blackPath(board, mmPerUnit: mmPerPx, origin: origin))
        ctx.fillPath()
    }
    guard let img = ctx.makeImage() else { fail("无法生成图像") }
    return img
}

@MainActor
func renderSwiftUI(_ board: DisplayBoardSpec, mmPerPoint: Double, screen: CGSize, scale: Double) -> CGImage {
    // 与 BoardDisplayView 相同：全屏为板外颜色，BoardCanvas 居中。
    let bg = board.display.backgroundRGB
    let view = ZStack {
        Color(red: bg.r, green: bg.g, blue: bg.b)
        BoardCanvas(board: board, mmPerPoint: mmPerPoint)
    }
    .frame(width: screen.width, height: screen.height)
    let renderer = ImageRenderer(content: view)
    renderer.scale = scale
    guard let img = renderer.cgImage else { fail("ImageRenderer 没有输出图像") }
    return img
}

@main
struct RenderBoardCheck {
    @MainActor
    static func main() {
        let args = CommandLine.arguments
        guard args.count == 3 else { fail("用法：render_board_check <board_ipad.json> <输出目录>") }
        let jsonURL = URL(fileURLWithPath: args[1])
        let outDir = URL(fileURLWithPath: args[2], isDirectory: true)
        try? FileManager.default.createDirectory(at: outDir, withIntermediateDirectories: true)
        let board: DisplayBoardSpec
        do { board = try DisplayBoardSpec.load(from: jsonURL) } catch { fail("读不了 \(jsonURL.path)：\(error)") }

        var report: [String: Any] = [:]
        report["problems"] = board.problems()
        // App 写进 meta.json 的 BoardSpec.ipad13 要与这份 JSON 一致（名字只在 meta 里有）。
        let spec = BoardSpec.ipad13
        report["meta_board_matches_json"] = spec.type == board.type && spec.dict == board.dict
            && spec.cols == board.cols && spec.rows == board.rows && spec.marker_mm == board.marker_mm
            && spec.gap_mm == board.gap_mm && spec.margin_mm == board.display.margin_mm
        report["n_black_rects"] = BoardDrawing.blackRects(board, mmPerUnit: 1).count
        let bg = board.display.backgroundRGB
        report["background_rgb_used"] = [bg.r * 255, bg.g * 255, bg.b * 255].map { $0.rounded() }
        report["background_grey_expected"] = (backgroundGrey(board) * 255).rounded()

        var images: [[String: Any]] = []

        // A：10 像素/毫米，四周 20 mm 板外颜色。
        let mmA = 0.1
        let borderA = 20.0 / mmA
        let sizeA = BoardDrawing.boardSize(board, mmPerUnit: mmA)
        let originA = CGPoint(x: borderA, y: borderA)
        let imgA = renderCG(board, mmPerPx: mmA, canvas: CGSize(width: sizeA.width + 2 * borderA, height: sizeA.height + 2 * borderA),
                            origin: originA, separate: false)
        writePNG(imgA, outDir.appendingPathComponent("board_app_10pxmm.png"))
        images.append(["file": "board_app_10pxmm.png", "renderer": "CoreGraphics, one path", "mm_per_px": mmA,
                       "origin_px": [originA.x, originA.y], "expect_seams": false])

        // B：SwiftUI BoardCanvas，13 英寸 iPad 横屏 1376×1032 pt，2 倍。
        let mmPerPoint = 25.4 / 264 * 2      // 0.19242，与 BoardDisplayView 的机型默认值相同
        let screen = CGSize(width: 1376, height: 1032)
        let scale = 2.0
        let sizePt = BoardDrawing.boardSize(board, mmPerUnit: mmPerPoint)
        let originB = CGPoint(x: (screen.width - sizePt.width) / 2 * scale, y: (screen.height - sizePt.height) / 2 * scale)
        let imgB = renderSwiftUI(board, mmPerPoint: mmPerPoint, screen: screen, scale: scale)
        writePNG(imgB, outDir.appendingPathComponent("board_app_ipad13_native.png"))
        images.append(["file": "board_app_ipad13_native.png", "renderer": "SwiftUI ImageRenderer, BoardCanvas",
                       "mm_per_px": mmPerPoint / scale, "origin_px": [originB.x, originB.y],
                       "image_px": [imgB.width, imgB.height], "board_pt": [sizePt.width, sizePt.height], "expect_seams": false])

        // C：对照，逐个矩形分开填充，其余与 B 相同的像素比例和位置。
        let imgC = renderCG(board, mmPerPx: mmPerPoint / scale, canvas: CGSize(width: screen.width * scale, height: screen.height * scale),
                            origin: originB, separate: true)
        writePNG(imgC, outDir.appendingPathComponent("board_app_separate_fills.png"))
        images.append(["file": "board_app_separate_fills.png", "renderer": "CoreGraphics, separate fills (control)",
                       "mm_per_px": mmPerPoint / scale, "origin_px": [originB.x, originB.y], "expect_seams": true])

        report["images"] = images
        let data = try! JSONSerialization.data(withJSONObject: report, options: [.prettyPrinted, .sortedKeys])
        try! data.write(to: outDir.appendingPathComponent("render_params.json"))
        print(String(data: data, encoding: .utf8)!)
    }
}
