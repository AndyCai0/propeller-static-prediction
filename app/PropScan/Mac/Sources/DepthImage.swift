import AppKit
import Foundation
import PropScanCore

/// 深度图 → NSImage。伪彩与统计在 PropScanCore.DepthMap（蓝近红远，0.10–0.80 m，黑为无效）。
enum DepthImage {
    struct Result {
        let image: NSImage?
        let stats: DepthMap.Stats
    }

    static func render(depth data: Data, width: Int, height: Int, rangeM: ClosedRange<Float> = 0.10...0.80) -> Result {
        let r = DepthMap.render(depth: data, width: width, height: height, range: rangeM)
        let image = r.image.map { NSImage(cgImage: $0, size: NSSize(width: width, height: height)) }
        return Result(image: image, stats: r.stats)
    }
}
