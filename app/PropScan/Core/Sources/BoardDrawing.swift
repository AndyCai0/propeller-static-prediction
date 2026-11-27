import Foundation
import CoreGraphics

/// fixture/ipad13/board_ipad.json 里画板要用的部分（由 fixture/make_board.py 生成，流水线按同一份文件解位姿）。
/// 板坐标系原点在板中心，+X 向右、+Y 向上，单位毫米；每个标记的 corners_mm 四角顺序为左上、右上、右下、左下。
/// bits 是 6×6 的黑白格（1 白、0 黑，含最外一圈黑边），行从上到下、列从左到右。
public struct DisplayBoardSpec: Decodable, Equatable {
    public struct Marker: Decodable, Equatable {
        public let id: Int
        public let row: Int
        public let col: Int
        public let corners_mm: [[Double]]
        public let bits: [[Int]]
    }
    public struct Display: Decodable, Equatable {
        public let margin_mm: Double
        public let width_mm: Double      // 含白边
        public let height_mm: Double
        /// 板外屏幕区域的颜色，0 到 255 的三个整数（R、G、B）。旧文件没有这个键，为 nil，按中灰 128 显示。
        /// 2026-09-23 起文件里写的是黑：第一次带 iPad 板的真机试采里，灰色的桨在中灰底上分不出来。
        public let background_rgb: [Int]?

        public init(margin_mm: Double, width_mm: Double, height_mm: Double, background_rgb: [Int]? = nil) {
            self.margin_mm = margin_mm
            self.width_mm = width_mm
            self.height_mm = height_mm
            self.background_rgb = background_rgb
        }

        /// 缺省的板外颜色：中灰 128（加 background_rgb 之前的显示）。
        public static let defaultBackground: [Int] = [128, 128, 128]

        /// 实际用的板外颜色，三个 0 到 1 的数。background_rgb 缺失或写错（不是三个 0 到 255 的整数）时用缺省中灰。
        public var backgroundRGB: (r: Double, g: Double, b: Double) {
            let v = (background_rgb.map { $0.count == 3 && $0.allSatisfy { (0...255).contains($0) } } ?? false)
                ? background_rgb! : Self.defaultBackground
            return (Double(v[0]) / 255, Double(v[1]) / 255, Double(v[2]) / 255)
        }
    }

    public let type: String
    public let dict: String
    public let marker_mm: Double
    public let gap_mm: Double
    public let cols: Int
    public let rows: Int
    public let width_mm: Double          // 标记区域，不含白边
    public let height_mm: Double
    public let markers: [Marker]
    public let display: Display

    public static func load(from url: URL) throws -> DisplayBoardSpec {
        try JSONDecoder().decode(DisplayBoardSpec.self, from: Data(contentsOf: url))
    }

    /// 与 meta.json 里 board 字段对应的规格（NewSessionView 写入会话的就是这一份，检查程序核对两者一致）。
    public var boardSpec: BoardSpec {
        BoardSpec(type: type, dict: dict, marker_mm: marker_mm, gap_mm: gap_mm, cols: cols, rows: rows,
                  margin_mm: display.margin_mm)
    }

    /// 文件内容是否能画：标记数等于行×列，编号按行优先（id = row × cols + col），每个标记的位图是方阵，四角齐全。
    /// 返回发现的问题，空数组表示没有问题。
    public func problems() -> [String] {
        var out: [String] = []
        if markers.count != cols * rows { out.append("标记数 \(markers.count) 不等于 \(cols)×\(rows)") }
        for m in markers {
            if m.id != m.row * cols + m.col { out.append("标记 \(m.id) 的编号与行列 (\(m.row), \(m.col)) 不符") }
            let n = m.bits.count
            if n < 3 || m.bits.contains(where: { $0.count != n }) { out.append("标记 \(m.id) 的 bits 不是方阵") }
            if m.corners_mm.count != 4 || m.corners_mm.contains(where: { $0.count < 2 }) {
                out.append("标记 \(m.id) 的 corners_mm 不是四个角")
            }
        }
        if let bg = display.background_rgb, bg.count != 3 || bg.contains(where: { !(0...255).contains($0) }) {
            out.append("display.background_rgb 不是 0 到 255 的三个整数：\(bg)")
        }
        return out
    }
}

/// 把板画成黑色矩形的纯函数。iPad 上的 BoardCanvas 与 pipeline/tools/render_board_check.swift 调用同一个函数。
public enum BoardDrawing {
    /// 含白边的整块板的尺寸。单位 = 毫米 / mmPerUnit（屏幕上 mmPerUnit 是每 pt 多少毫米，检查程序里是每像素多少毫米）。
    public static func boardSize(_ board: DisplayBoardSpec, mmPerUnit: Double) -> CGSize {
        CGSize(width: board.display.width_mm / mmPerUnit, height: board.display.height_mm / mmPerUnit)
    }

    /// 全部黑格的矩形。原点在含白边的板左上角，x 向右、y 向下，单位同 boardSize。
    /// 标记的左上角取 corners_mm[0]（板坐标系，+Y 向上），换成从左上角量起、y 向下的坐标：
    ///   x = 白边 + 标记区域宽/2 + X，y = 白边 + 标记区域高/2 − Y。
    /// 每格边长 = marker_mm / 位图边长。同一行里相连的黑格合成一个矩形。
    /// 调用方要把全部矩形放进同一条路径一次填充：同一次填充里相邻矩形的共边按合起来的面积计算覆盖率，
    /// 不会出现分开填充时抗锯齿留下的浅色缝。
    public static func blackRects(_ board: DisplayBoardSpec, mmPerUnit: Double) -> [CGRect] {
        let margin = board.display.margin_mm
        var rects: [CGRect] = []
        for m in board.markers {
            let n = m.bits.count
            guard n > 0, m.corners_mm.count == 4, m.corners_mm[0].count >= 2 else { continue }
            let cell = board.marker_mm / Double(n)
            let x0 = margin + board.width_mm / 2 + m.corners_mm[0][0]
            let y0 = margin + board.height_mm / 2 - m.corners_mm[0][1]
            for r in 0..<n {
                let row = m.bits[r]
                var c = 0
                while c < row.count {
                    guard row[c] == 0 else { c += 1; continue }
                    let start = c
                    while c < row.count, row[c] == 0 { c += 1 }
                    let xmm = x0 + Double(start) * cell
                    let ymm = y0 + Double(r) * cell
                    rects.append(CGRect(x: xmm / mmPerUnit, y: ymm / mmPerUnit,
                                        width: Double(c - start) * cell / mmPerUnit, height: cell / mmPerUnit))
                }
            }
        }
        return rects
    }

    /// 一条路径里放全部黑格，供 CoreGraphics 一次填充（检查程序用；SwiftUI 那边在 BoardCanvas 里用 Path 做同样的事）。
    public static func blackPath(_ board: DisplayBoardSpec, mmPerUnit: Double, origin: CGPoint = .zero) -> CGPath {
        let path = CGMutablePath()
        for r in blackRects(board, mmPerUnit: mmPerUnit) {
            path.addRect(r.offsetBy(dx: origin.x, dy: origin.y))
        }
        return path
    }
}
