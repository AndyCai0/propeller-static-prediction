import CoreImage
import CoreVideo
import Foundation
import ImageIO
import Vision

// Vision 前景分割（清单第 9 项，2026-09-25 第二阶段第三批 A）。
//
// 与 pipeline/tools/vision_mask.swift（流水线经 propscan/visionmask.py 调用）和 tools/incremental_vision_server.swift 做同一件事：
// VNGenerateForegroundInstanceMaskRequest 分出前景里的各个物体，在低分辨率标号图上以毂为中心 7×7 投票取物体，
// generateScaledMaskForImage 得到与输入同尺寸的软掩码，经 Core Image 按 L8、线性灰度色彩空间转成 0 到 255
// （与小程序写 PNG 的转换相同；流水线读回 PNG 后按 > 127 取物体）。
// 区别：
// - 在进程内调用，不经文件；Vision 的模型在第一次调用时载入，之后常驻；
// - 实时接收时直接交解码后的像素缓冲与裁剪框（segment(pixelBuffer:crop:)），不经 JPEG；
// - 投票平手时取编号小的物体（小程序用 Swift 字典取最大值，平手时随进程而变），并记下是否平手。
// 回放核对时用 segment(url:...) 读流水线写的同一张 JPEG 裁剪图，走与小程序相同的输入路径。
//
// 线程：一个对象只在一个串行队列上用（CIContext 与 Vision 的请求本身可以跨线程，但这里不做并发）。

/// 一帧交给 Vision 的裁剪框（画面像素，左上角为原点，[x0, x1) × [y0, y1)）与毂在裁剪图里的位置。
public struct VisionCrop: Equatable {
    public var x0: Int, y0: Int, x1: Int, y1: Int
    public var hubX: Double, hubY: Double
    public var width: Int { x1 - x0 }
    public var height: Int { y1 - y0 }
    public init(x0: Int, y0: Int, x1: Int, y1: Int, hubX: Double, hubY: Double) {
        self.x0 = x0; self.y0 = y0; self.x1 = x1; self.y1 = y1; self.hubX = hubX; self.hubY = hubY
    }
}

public struct VisionMaskResult {
    public var ok: Bool
    public var instances: Int
    /// 没分出来的原因，与小程序相同："request_failed: …"、"no_foreground"、"no_instance_at_hub"、"mask_failed: …"
    public var reason: String
    public var width: Int
    public var height: Int
    /// 软掩码，width × height（行宽 width），0 到 255
    public var soft: [UInt8]
    /// 选中的物体编号；投票平手时为 true（取了编号小的）
    public var label: Int
    public var voteTie: Bool
    /// 分项用时（秒）：input（建输入图）、request（Vision 分割）、pick（投票）、mask（生成与转换软掩码）
    public var seconds: [(String, Double)]

    /// _vision_masks 的缓存条目：软掩码 > 127 的像素按位压缩（np.packbits 的顺序：每字节高位在前）
    public func entry(at crop: VisionCrop) -> VisionEntry? {
        guard ok else { return nil }
        return VisionEntry(x0: crop.x0, y0: crop.y0, width: width, height: height, bits: MaskBits.pack(soft, above: 127))
    }
}

/// tabletop._vision_masks 返回的一项：(x0, y0, 按位压缩的 0/1 掩码, 形状)。
public struct VisionEntry: Equatable {
    public var x0: Int, y0: Int, width: Int, height: Int
    public var bits: [UInt8]
    public init(x0: Int, y0: Int, width: Int, height: Int, bits: [UInt8]) {
        self.x0 = x0; self.y0 = y0; self.width = width; self.height = height; self.bits = bits
    }
}

public final class VisionSegmenter {
    let ci: CIContext
    let grey: CGColorSpace

    public init() {
        ci = CIContext(options: [.cacheIntermediates: false])
        grey = CGColorSpace(name: CGColorSpace.linearGray)!
    }

    @inline(__always) static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    /// 实时接收用：解码后的整帧像素缓冲（任何 Core Image 能读的格式，例如 420f、BGRA）与裁剪框。
    /// 裁剪在 Core Image 里做（不复制整帧）；颜色按缓冲上的色彩标注换算，与 LiveCapture 写 frames/ 的 JPEG 相同。
    /// viaJPEG：裁剪图先在内存里编成 JPEG（质量 0.97）再交 Vision 自己解码。流水线是把裁剪图写成 JPEG 交给 Vision 的；
    /// 2026-09-25 回放核对：同一张 JPEG 交文件或内存数据，软掩码与流水线逐位相同；解码成像素再交（CGImage、CIImage、像素缓冲）
    /// 都与之不同（多在 iPad 屏幕上，那里由板判据决定）。所以要与流水线的做法一致时用 viaJPEG = true，代价是编码用时。
    public func segment(pixelBuffer: CVPixelBuffer, crop: VisionCrop, viaJPEG: Bool = false) -> VisionMaskResult {
        segment(ciImage: CIImage(cvPixelBuffer: pixelBuffer), crop: crop, viaJPEG: viaJPEG)
    }

    /// 同上，整帧是一张 CIImage（范围从 (0, 0) 起）。
    public func segment(ciImage full: CIImage, crop: VisionCrop, viaJPEG: Bool = false) -> VisionMaskResult {
        let t0 = VisionSegmenter.now()
        let H = Int(full.extent.height)
        // Core Image 的坐标原点在左下角：画面行 y 对应 CI 的 H - 1 - y
        let r = CGRect(x: crop.x0, y: H - crop.y1, width: crop.width, height: crop.height)
        let img = full.cropped(to: r)
            .transformed(by: CGAffineTransform(translationX: -r.origin.x, y: -r.origin.y))
        let handler: VNImageRequestHandler
        if viaJPEG {
            let q = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
            guard let jpg = ci.jpegRepresentation(of: img, colorSpace: CGColorSpace(name: CGColorSpace.sRGB)!, options: [q: 0.97]) else {
                return VisionMaskResult(ok: false, instances: 0, reason: "request_failed: jpeg_encode", width: crop.width, height: crop.height,
                                        soft: [], label: 0, voteTie: false, seconds: [("input", Double(VisionSegmenter.now() - t0) / 1e9)])
            }
            handler = VNImageRequestHandler(data: jpg)
        } else {
            handler = VNImageRequestHandler(ciImage: img, options: [.ciContext: ci])
        }
        let tIn = Double(VisionSegmenter.now() - t0) / 1e9
        var res = run(handler, width: crop.width, height: crop.height, hub: (crop.hubX, crop.hubY))
        res.seconds.insert(("input", tIn), at: 0)
        return res
    }

    /// 回放核对用：与流水线的小程序相同，Vision 自己读图片文件（JPEG 裁剪图）。width、height 是裁剪图尺寸，hub 是毂在图里的位置。
    public func segment(url: URL, width: Int, height: Int, hubX: Double, hubY: Double) -> VisionMaskResult {
        let handler = VNImageRequestHandler(url: url)
        var res = run(handler, width: width, height: height, hub: (hubX, hubY))
        res.seconds.insert(("input", 0), at: 0)
        return res
    }

    /// 编码好的图片数据（例如内存里的 JPEG），由 Vision 自己解码（与读文件相同的路径）。
    public func segment(imageData: Data, width: Int, height: Int, hubX: Double, hubY: Double) -> VisionMaskResult {
        let handler = VNImageRequestHandler(data: imageData)
        var res = run(handler, width: width, height: height, hub: (hubX, hubY))
        res.seconds.insert(("input", 0), at: 0)
        return res
    }

    /// 已裁好的 CGImage（诊断用：与 segment(url:) 相同的 ImageIO 解码结果，经 CGImage 交给 Vision）。
    public func segment(cgImage: CGImage, hubX: Double, hubY: Double) -> VisionMaskResult {
        let handler = VNImageRequestHandler(cgImage: cgImage)
        var res = run(handler, width: cgImage.width, height: cgImage.height, hub: (hubX, hubY))
        res.seconds.insert(("input", 0), at: 0)
        return res
    }

    func run(_ handler: VNImageRequestHandler, width w: Int, height h: Int, hub: (Double, Double)) -> VisionMaskResult {
        var T = [(String, Double)]()
        var t = VisionSegmenter.now()
        func lap(_ name: String) { let n = VisionSegmenter.now(); T.append((name, Double(n - t) / 1e9)); t = n }
        func fail(_ reason: String, _ n: Int) -> VisionMaskResult {
            VisionMaskResult(ok: false, instances: n, reason: reason, width: w, height: h, soft: [], label: 0, voteTie: false, seconds: T)
        }
        return autoreleasepool {
            let req = VNGenerateForegroundInstanceMaskRequest()
            do { try handler.perform([req]) } catch {
                lap("request")
                return fail("request_failed: \(error.localizedDescription)", 0)
            }
            lap("request")
            guard let obs = req.results?.first, !obs.allInstances.isEmpty else { return fail("no_foreground", 0) }
            let nInst = obs.allInstances.count
            // 标号图（低分辨率，每个像素是物体编号，0 是背景）里，毂周围 7×7 个像素投票
            let lab = obs.instanceMask
            CVPixelBufferLockBaseAddress(lab, .readOnly)
            let lw = CVPixelBufferGetWidth(lab), lh = CVPixelBufferGetHeight(lab), bpr = CVPixelBufferGetBytesPerRow(lab)
            let base = CVPixelBufferGetBaseAddress(lab)!.assumingMemoryBound(to: UInt8.self)
            let cx = Int(hub.0 / Double(w) * Double(lw)), cy = Int(hub.1 / Double(h) * Double(lh))
            var votes = [Int](repeating: 0, count: 256)
            for dy in -3...3 {
                for dx in -3...3 {
                    let x = min(max(cx + dx, 0), lw - 1), y = min(max(cy + dy, 0), lh - 1)
                    votes[Int(base[y * bpr + x])] += 1
                }
            }
            CVPixelBufferUnlockBaseAddress(lab, .readOnly)
            var pick = 0, best = 0, tie = false
            for l in 1..<256 where votes[l] > 0 {
                if votes[l] > best { pick = l; best = votes[l]; tie = false } else if votes[l] == best { tie = true }
            }
            lap("pick")
            guard pick != 0 else { return fail("no_instance_at_hub", nInst) }
            do {
                let buf = try obs.generateScaledMaskForImage(forInstances: IndexSet(integer: pick), from: handler)
                let mw = CVPixelBufferGetWidth(buf), mh = CVPixelBufferGetHeight(buf)
                var soft = [UInt8](repeating: 0, count: mw * mh)
                soft.withUnsafeMutableBytes { p in
                    ci.render(CIImage(cvPixelBuffer: buf), toBitmap: p.baseAddress!, rowBytes: mw,
                              bounds: CGRect(x: 0, y: 0, width: mw, height: mh), format: .L8, colorSpace: grey)
                }
                if mw != w || mh != h {
                    // visionmask.segment：尺寸不同时 cv2.resize(INTER_LINEAR) 到裁剪图尺寸
                    var out = [UInt8](repeating: 0, count: w * h)
                    let rc = soft.withUnsafeBufferPointer { s in
                        out.withUnsafeMutableBufferPointer { d in
                            ps_mask_resize_linear(s.baseAddress!, Int32(mw), Int32(mh), mw, d.baseAddress!, Int32(w), Int32(h))
                        }
                    }
                    if rc != 1 { lap("mask"); return fail("mask_failed: resize", nInst) }
                    soft = out
                }
                lap("mask")
                return VisionMaskResult(ok: true, instances: nInst, reason: "", width: w, height: h, soft: soft, label: pick,
                                        voteTie: tie, seconds: T)
            } catch {
                lap("mask")
                return fail("mask_failed: \(error.localizedDescription)", nInst)
            }
        }
    }
}

/// 按位压缩与解压（与 numpy 的 packbits / unpackbits 相同：每字节高位在前，末尾不足 8 位补 0）。
public enum MaskBits {
    /// 值大于 above 的像素记 1（默认 0：非零即 1）。
    public static func pack(_ a: [UInt8], above: UInt8 = 0) -> [UInt8] {
        let n = a.count
        var out = [UInt8](repeating: 0, count: (n + 7) / 8)
        a.withUnsafeBufferPointer { p in
            out.withUnsafeMutableBufferPointer { o in
                var i = 0, byte = 0
                while i + 8 <= n {
                    var v: UInt8 = 0
                    for j in 0..<8 where p[i + j] > above { v |= UInt8(0x80) >> UInt8(j) }
                    o[byte] = v
                    i += 8; byte += 1
                }
                while i < n { if p[i] > above { o[i >> 3] |= UInt8(0x80) >> UInt8(i & 7) }; i += 1 }
            }
        }
        return out
    }

    public static func unpack(_ bits: [UInt8], count n: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: n)
        bits.withUnsafeBufferPointer { b in
            out.withUnsafeMutableBufferPointer { o in
                for i in 0..<n where b[i >> 3] & (UInt8(0x80) >> UInt8(i & 7)) != 0 { o[i] = 1 }
            }
        }
        return out
    }
}
