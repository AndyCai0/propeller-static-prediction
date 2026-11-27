import Foundation
import PropScanCore
import CoreImage
import CoreVideo
import AVFoundation
import UIKit

/// 像素缓冲 → 文件字节。所有转换都在采集线程同步完成，不保留 ARKit 的缓冲。
final class PixelConversion {
    private let ciContext = CIContext(options: [.useSoftwareRenderer: false, .cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!

    /// 彩色帧（YCbCr 或 BGRA）→ JPEG。保持传感器原始朝向，不旋转、不镜像。
    func jpeg(from pixelBuffer: CVPixelBuffer, quality: Double) -> Data? {
        let image = CIImage(cvPixelBuffer: pixelBuffer)
        let key = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        return ciContext.jpegRepresentation(of: image, colorSpace: colorSpace, options: [key: quality])
    }

    /// Float32 深度图 → 小端 float32 字节；NaN、Inf、负数、0 一律写 0（无效）。
    /// 返回 (bytes, width, height)。
    static func depthBytes(from pixelBuffer: CVPixelBuffer) -> (Data, Int, Int)? {
        let format = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard format == kCVPixelFormatType_DepthFloat32 || format == kCVPixelFormatType_DisparityFloat32 else {
            return nil
        }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        var out = [Float](repeating: 0, count: w * h)
        out.withUnsafeMutableBufferPointer { dst in
            for y in 0..<h {
                let row = base.advanced(by: y * rowBytes).assumingMemoryBound(to: Float.self)
                for x in 0..<w {
                    let v = row[x]
                    dst[y * w + x] = (v.isFinite && v > 0) ? v : 0
                }
            }
        }
        // iOS 设备均为小端，Float 内存布局即 float32_le。
        let data = out.withUnsafeBufferPointer { Data(buffer: $0) }
        return (data, w, h)
    }

    /// 置信度图（OneComponent8）→ uint8 字节，值 0/1/2。
    static func confidenceBytes(from pixelBuffer: CVPixelBuffer) -> (Data, Int, Int)? {
        guard CVPixelBufferGetPixelFormatType(pixelBuffer) == kCVPixelFormatType_OneComponent8 else { return nil }
        CVPixelBufferLockBaseAddress(pixelBuffer, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, .readOnly) }
        let w = CVPixelBufferGetWidth(pixelBuffer)
        let h = CVPixelBufferGetHeight(pixelBuffer)
        let rowBytes = CVPixelBufferGetBytesPerRow(pixelBuffer)
        guard let base = CVPixelBufferGetBaseAddress(pixelBuffer) else { return nil }
        var data = Data(count: w * h)
        data.withUnsafeMutableBytes { (dst: UnsafeMutableRawBufferPointer) in
            for y in 0..<h {
                memcpy(dst.baseAddress!.advanced(by: y * w), base.advanced(by: y * rowBytes), w)
            }
        }
        return (data, w, h)
    }

    /// AVDepthData（视差或深度、16/32 位）→ 统一成 DepthFloat32 后取字节。
    static func depthBytes(from depthData: AVDepthData) -> (Data, Int, Int)? {
        let converted: AVDepthData
        if depthData.depthDataType == kCVPixelFormatType_DepthFloat32 {
            converted = depthData
        } else {
            converted = depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat32)
        }
        return depthBytes(from: converted.depthDataMap)
    }
}
