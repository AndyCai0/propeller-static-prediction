import CoreGraphics
import CoreImage
import Foundation
import ImageIO

// 增量重建器读画面（2026-09-25，第二阶段第三批 D）。
//
// 求桨高、找桨、Vision 与逐帧掩码要的是"被全局规则选中"的帧，选中时这一帧早已到达、画面缓冲早已放掉。
// 原型每次从 frames/NNNNNN.jpg 重读（cv2.imread）；实时接收时 LiveCapture 也把同一张 JPEG 写进 frames/（Core Image 按 sRGB 编码），
// 所以这里同样按需读回这张 JPEG：
//   - 板判据要的彩色图：ImageIO 解码，画进同一色彩空间的 BGRA 位图（不做颜色换算，只换通道顺序）。
//     这就是 9-25 定的"与写 frames/ 的 JPEG 走同一条 Core Image 路径换成 BGRA"：颜色就是 JPEG 里的颜色。
//     与 cv2.imread（libjpeg-turbo）解出的像素不逐位相同（色度上采样与 IDCT 的舍入不同），按截面结果的容差验收。
//   - Vision 要的是 CIImage（同一张解码图），VisionSegmenter 按设置编成内存 JPEG 或直接交像素。
//   - 灰度图只在实时接收拿不到画面缓冲的 Y 平面时用（例如积压时），解码后画进灰度位图。
// 最近用过的几帧留在内存里（LRU），同一次输出里找桨、求桨高、Vision、逐帧掩码常常用到同一帧。
// 不是线程安全的，只在重建的串行队列上用。

/// 一帧 8 位彩色图（BGRA，回放核对时也可以是 BGR）与它的 CIImage（给 Vision）。
public final class ReconColourImage {
    public let width: Int, height: Int, rowBytes: Int, channels: Int
    public let bgra: UnsafeMutablePointer<UInt8>
    public let ci: CIImage
    /// bgra：自己持有（deinit 时释放），用 UnsafeMutablePointer.allocate 分配
    public init(width: Int, height: Int, rowBytes: Int, channels: Int = 4, bgra: UnsafeMutablePointer<UInt8>, ci: CIImage) {
        self.width = width; self.height = height; self.rowBytes = rowBytes; self.channels = channels; self.bgra = bgra; self.ci = ci
    }
    deinit { bgra.deallocate() }
    public var boardImage: BoardMaskImage {
        BoardMaskImage(base: UnsafePointer(bgra), width: width, height: height, rowBytes: rowBytes, channels: channels)
    }
}

/// 8 位灰度图（自己持有内存）。
public final class ReconGrayImage {
    public let width: Int, height: Int, rowBytes: Int
    public let data: UnsafeMutablePointer<UInt8>
    /// 复制一份（例如画面缓冲的 Y 平面）
    public init(copying src: UnsafeRawPointer, width: Int, height: Int, rowBytes srb: Int) {
        self.width = width; self.height = height; rowBytes = width
        data = .allocate(capacity: width * height)
        for r in 0..<height { memcpy(data + r * width, src + r * srb, width) }
    }
    init(owning p: UnsafeMutablePointer<UInt8>, width: Int, height: Int, rowBytes: Int) {
        data = p; self.width = width; self.height = height; self.rowBytes = rowBytes
    }
    deinit { data.deallocate() }
}

public enum ReconImageDecode {
    /// 创建时立即解码（kCGImageSourceShouldCacheImmediately）。2026-09-25 核对（SP/stage2c/D/decodecheck）：同一张 4K JPEG，
    /// 这样解出的像素与 cv2.imread 不同的通道值约 7.5% 到 8.7%（平均差 0.11 到 0.13）；改成不缓存、画时才解码，走的是另一条解码路径，
    /// 不同的约 28%（平均差 0.36），截面结果随之明显变化。两种各自重复解码都逐位相同。所以固定用前一种。
    /// CGImage 画进自己的位图后就放掉，解码图不另外留着。
    static func cgImage(_ url: URL) -> CGImage? {
        guard let src = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(src, 0, [kCGImageSourceShouldCacheImmediately: true] as CFDictionary)
    }

    /// JPEG → BGRA（与 JPEG 同一色彩空间，不做颜色换算）。
    public static func colour(url: URL) -> ReconColourImage? {
        guard let cg = cgImage(url) else { return nil }
        let w = cg.width, h = cg.height, rb = w * 4
        let cs = cg.colorSpace ?? CGColorSpace(name: CGColorSpace.sRGB)!
        let p = UnsafeMutablePointer<UInt8>.allocate(capacity: rb * h)
        // 内存里 B G R A；JPEG 不透明，A 全是 255，预乘不改变颜色（CIImage 的 BGRA8 按预乘解释）
        let info = CGImageAlphaInfo.premultipliedFirst.rawValue | CGBitmapInfo.byteOrder32Little.rawValue
        guard let ctx = CGContext(data: p, width: w, height: h, bitsPerComponent: 8, bytesPerRow: rb, space: cs, bitmapInfo: info) else {
            p.deallocate(); return nil
        }
        ctx.interpolationQuality = .none
        ctx.setBlendMode(.copy)
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        // Vision 用的 CIImage 直接包这份 BGRA 位图（同一色彩空间、同样的像素），不另存解码图
        let data = Data(bytesNoCopy: p, count: rb * h, deallocator: .none)
        let ci = CIImage(bitmapData: data, bytesPerRow: rb, size: CGSize(width: w, height: h), format: .BGRA8, colorSpace: cs)
        return ReconColourImage(width: w, height: h, rowBytes: rb, bgra: p, ci: ci)
    }

    /// JPEG → 8 位灰度（CoreGraphics 按亮度换算；只在拿不到画面缓冲的 Y 平面时用）。
    public static func gray(url: URL) -> ReconGrayImage? {
        guard let cg = cgImage(url) else { return nil }
        let w = cg.width, h = cg.height
        let p = UnsafeMutablePointer<UInt8>.allocate(capacity: w * h)
        guard let ctx = CGContext(data: p, width: w, height: h, bitsPerComponent: 8, bytesPerRow: w, space: CGColorSpaceCreateDeviceGray(),
                                  bitmapInfo: CGImageAlphaInfo.none.rawValue) else { p.deallocate(); return nil }
        ctx.interpolationQuality = .none
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        return ReconGrayImage(owning: p, width: w, height: h, rowBytes: w)
    }
}

/// 按帧号取彩色图，最近用过的 capacity 帧留在内存里。
/// prefetch 在后台队列上先解码接下来要用的几帧（ImageIO 解码可以并发），与当前帧的计算重叠；colour 取到时不再等解码。
public final class ReconImageCache {
    public var capacity: Int
    /// 帧号 → JPEG 路径
    public var url: (Int) -> URL?
    /// 自定义解码（回放核对时可以换成别的解码器；要能在后台线程上调用）；nil 时用 ReconImageDecode.colour
    public var decoder: ((URL) -> ReconColourImage?)?
    /// 预取最多留几帧没取走的（多了丢掉最早的）
    public var maxReady = 4
    private var items = [(k: Int, img: ReconColourImage)]()
    private let pq = DispatchQueue(label: "propscan.recon.decode", qos: .utility, attributes: .concurrent)
    private let plock = NSLock()
    private var inflight = [Int: DispatchGroup]()
    private var ready = [(k: Int, img: ReconColourImage?)]()
    private var _decodeSeconds = 0.0, _nDecoded = 0
    public private(set) var waitSeconds = 0.0
    public private(set) var nPrefetchHits = 0
    public var nDecoded: Int { plock.lock(); defer { plock.unlock() }; return _nDecoded }
    /// 解码本身的用时合计（含后台预取的，与计算重叠的部分也算在内）
    public var decodeSeconds: Double { plock.lock(); defer { plock.unlock() }; return _decodeSeconds }

    public init(capacity: Int = 3, url: @escaping (Int) -> URL?) { self.capacity = capacity; self.url = url }

    private func decode(_ u: URL) -> ReconColourImage? {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let img = autoreleasepool { decoder?(u) ?? ReconImageDecode.colour(url: u) }
        let dt = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        plock.lock(); _decodeSeconds += dt; _nDecoded += 1; plock.unlock()
        return img
    }

    /// 在后台先解码这些帧（已在内存里或正在解码的跳过）。
    public func prefetch(_ ks: [Int]) {
        for k in ks {
            if items.contains(where: { $0.k == k }) { continue }
            plock.lock()
            let busy = inflight[k] != nil || ready.contains(where: { $0.k == k })
            plock.unlock()
            if busy { continue }
            guard let u = url(k) else { continue }
            let g = DispatchGroup()
            g.enter()
            plock.lock(); inflight[k] = g; plock.unlock()
            pq.async { [self] in
                let img = decode(u)
                plock.lock()
                ready.append((k, img))
                if ready.count > maxReady { ready.removeFirst(ready.count - maxReady) }
                inflight[k] = nil
                plock.unlock()
                g.leave()
            }
        }
    }

    public func colour(_ k: Int) -> ReconColourImage? {
        if let i = items.firstIndex(where: { $0.k == k }) {
            let e = items.remove(at: i)
            items.append(e)
            return e.img
        }
        plock.lock()
        let g = inflight[k]
        plock.unlock()
        if let g {
            let t0 = DispatchTime.now().uptimeNanoseconds
            g.wait()
            waitSeconds += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        }
        plock.lock()
        var got: ReconColourImage?? = nil
        if let i = ready.firstIndex(where: { $0.k == k }) { got = ready.remove(at: i).img }
        plock.unlock()
        let img: ReconColourImage?
        if let g = got {
            nPrefetchHits += 1
            img = g
        } else {
            guard let u = url(k) else { return nil }
            let t0 = DispatchTime.now().uptimeNanoseconds
            img = decode(u)
            waitSeconds += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        }
        guard let img else { return nil }
        items.append((k, img))
        if items.count > capacity { items.removeFirst(items.count - capacity) }
        return img
    }

    public func clear() {
        items.removeAll()
        plock.lock(); ready.removeAll(); plock.unlock()
    }
}
