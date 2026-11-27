import Foundation
import CoreGraphics

/// 深度图字节（float32 小端，米，0 = 无效）的转换、统计与伪彩。两端共用。
public enum DepthMap {
    /// 有效像素统计。median 为 nil 表示没有有效像素。
    public struct Stats: Equatable {
        public var validRatio: Double
        public var minM: Float
        public var maxM: Float
        public var median: Float?
        public init(validRatio: Double, minM: Float, maxM: Float, median: Float?) {
            self.validRatio = validRatio
            self.minM = minM
            self.maxM = maxM
            self.median = median
        }
        public static let empty = Stats(validRatio: 0, minM: 0, maxM: 0, median: nil)
    }

    // MARK: 字节转换

    /// 小端 float32 字节 → [Float]（主机字节序）。count 为像素数；字节不足时按实际长度截断。
    public static func floats(from data: Data, count: Int? = nil) -> [Float] {
        let n = min(count ?? (data.count / 4), data.count / 4)
        var out = [Float](repeating: 0, count: n)
        data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: UInt32.self)
            for i in 0..<n { out[i] = Float(bitPattern: UInt32(littleEndian: p[i])) }
        }
        return out
    }

    /// [Float] → 小端 float32 字节。NaN、Inf、负数、0 一律写 0（无效）。
    public static func data(from floats: [Float]) -> Data {
        var out = [UInt32](repeating: 0, count: floats.count)
        for (i, v) in floats.enumerated() where v.isFinite && v > 0 {
            out[i] = v.bitPattern.littleEndian
        }
        return out.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    // MARK: 统计

    /// 有效比例、最近、最远、中位数。stride > 1 时抽样以省时间。
    public static func stats(_ data: Data, stride: Int = 1) -> Stats {
        let step = max(1, stride)
        var values: [Float] = []
        var total = 0
        var mn = Float.greatestFiniteMagnitude
        var mx: Float = 0
        data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: UInt32.self)
            var i = 0
            while i < p.count {
                total += 1
                let v = Float(bitPattern: UInt32(littleEndian: p[i]))
                if v > 0 && v.isFinite {
                    values.append(v)
                    if v < mn { mn = v }
                    if v > mx { mx = v }
                }
                i += step
            }
        }
        guard total > 0 else { return .empty }
        let ratio = Double(values.count) / Double(total)
        guard !values.isEmpty else { return Stats(validRatio: ratio, minM: 0, maxM: 0, median: nil) }
        values.sort()
        return Stats(validRatio: ratio, minM: mn, maxM: mx, median: values[values.count / 2])
    }

    // MARK: 伪彩

    public struct Rendered {
        public let image: CGImage?
        public let stats: Stats
    }

    /// 近 → 远：蓝 → 青 → 绿 → 黄 → 红；无效像素黑。统计基于全部像素（中位数每 16 个抽一个）。
    public static func render(depth data: Data, width: Int, height: Int,
                              range: ClosedRange<Float> = 0.10...0.80) -> Rendered {
        let n = width * height
        guard width > 0, height > 0, data.count >= n * 4 else { return Rendered(image: nil, stats: .empty) }
        var rgba = [UInt8](repeating: 0, count: n * 4)
        var valid = 0
        var mn = Float.greatestFiniteMagnitude
        var mx: Float = 0
        var sample: [Float] = []
        sample.reserveCapacity(n / 16 + 1)
        let lo = range.lowerBound, hi = max(range.upperBound, range.lowerBound + 0.001)
        data.withUnsafeBytes { raw in
            let p = raw.bindMemory(to: UInt32.self)
            for i in 0..<n {
                let d = Float(bitPattern: UInt32(littleEndian: p[i]))
                let o = i * 4
                if d > 0 && d.isFinite {
                    valid += 1
                    if d < mn { mn = d }
                    if d > mx { mx = d }
                    if i % 16 == 0 { sample.append(d) }
                    let t = min(max((d - lo) / (hi - lo), 0), 1)
                    let (r, g, b) = colormap(t)
                    rgba[o] = r; rgba[o + 1] = g; rgba[o + 2] = b; rgba[o + 3] = 255
                } else {
                    rgba[o + 3] = 255
                }
            }
        }
        let median: Float? = sample.isEmpty ? nil : sample.sorted()[sample.count / 2]
        let stats = Stats(validRatio: Double(valid) / Double(n), minM: valid > 0 ? mn : 0, maxM: mx, median: median)
        return Rendered(image: makeImage(rgba: rgba, width: width, height: height), stats: stats)
    }

    static func colormap(_ t: Float) -> (UInt8, UInt8, UInt8) {
        // 五段线性：蓝(0,0,1) 青(0,1,1) 绿(0,1,0) 黄(1,1,0) 红(1,0,0)
        let stops: [(Float, Float, Float)] = [(0, 0, 1), (0, 1, 1), (0, 1, 0), (1, 1, 0), (1, 0, 0)]
        let x = t * Float(stops.count - 1)
        let i = min(Int(x), stops.count - 2)
        let f = x - Float(i)
        let a = stops[i], b = stops[i + 1]
        let r = a.0 + (b.0 - a.0) * f, g = a.1 + (b.1 - a.1) * f, bl = a.2 + (b.2 - a.2) * f
        return (UInt8(r * 255), UInt8(g * 255), UInt8(bl * 255))
    }

    static func makeImage(rgba: [UInt8], width: Int, height: Int) -> CGImage? {
        let cs = CGColorSpaceCreateDeviceRGB()
        let info = CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue)
        guard let provider = CGDataProvider(data: Data(rgba) as CFData) else { return nil }
        return CGImage(width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
                       bytesPerRow: width * 4, space: cs, bitmapInfo: info, provider: provider,
                       decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    }
}
