import CoreVideo
import Foundation

// 逐帧掩码回放（MaskReplay、MaskVisionServer）共用的小函数（2026-09-25，第三批 A）。

struct MaskFail: Error, CustomStringConvertible { let description: String }

func mhexD(_ s: Any?) -> Double? {
    guard let s = s as? String, let u = UInt64(s, radix: 16) else { return nil }
    return Double(bitPattern: u)
}
func mhexArr(_ a: Any?) -> [Double] { (a as? [Any] ?? []).map { mhexD($0)! } }
func mhexP3(_ a: Any?) -> [P3] {
    let v = mhexArr(a)
    return stride(from: 0, to: v.count, by: 3).map { (v[$0], v[$0 + 1], v[$0 + 2]) }
}
func mhexP2(_ a: Any?) -> [(Double, Double)] {
    let v = mhexArr(a)
    return stride(from: 0, to: v.count, by: 2).map { (v[$0], v[$0 + 1]) }
}
func mhx(_ x: Double) -> String { String(format: "%016llx", x.bitPattern) }

@inline(__always) func nowNS() -> UInt64 { DispatchTime.now().uptimeNanoseconds }
func secs(_ t0: UInt64) -> Double { Double(nowNS() - t0) / 1e9 }

/// 整帧读成 BGRA 像素缓冲（cv::imread 解码，与流水线 read_bgr 的像素相同），标 sRGB（与没有色彩描述的 JPEG 相同的假定）。
func loadFrameBGRA(_ path: String) throws -> CVPixelBuffer {
    var w: Int32 = 0, h: Int32 = 0
    guard ps_imread_bgra(path, nil, 0, &w, &h) == 1 else { throw MaskFail(description: "读不了 \(path)") }
    var pb: CVPixelBuffer?
    let attrs: [CFString: Any] = [kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary]
    guard CVPixelBufferCreate(nil, Int(w), Int(h), kCVPixelFormatType_32BGRA, attrs as CFDictionary, &pb) == kCVReturnSuccess,
          let buf = pb else { throw MaskFail(description: "建像素缓冲失败") }
    CVPixelBufferLockBaseAddress(buf, [])
    let rc = ps_imread_bgra(path, CVPixelBufferGetBaseAddress(buf)!.assumingMemoryBound(to: UInt8.self), CVPixelBufferGetBytesPerRow(buf), &w, &h)
    CVPixelBufferUnlockBaseAddress(buf, [])
    guard rc == 1 else { throw MaskFail(description: "读不了 \(path)") }
    CVBufferSetAttachment(buf, kCVImageBufferCGColorSpaceKey, CGColorSpace(name: CGColorSpace.sRGB)!, .shouldPropagate)
    return buf
}

/// 两张同尺寸 0 到 255 软掩码的比较：相同像素比例、最大差、按 > 127 取物体后不同的像素数与它们的外接框。
struct SoftDiff {
    var n = 0, same = 0, maxAbs = 0, binDiff = 0
    var bx0 = Int.max, by0 = Int.max, bx1 = -1, by1 = -1
    var sameFrac: Double { n > 0 ? Double(same) / Double(n) : 1 }
    static func compare(_ a: [UInt8], _ b: [UInt8], width w: Int) -> SoftDiff {
        var d = SoftDiff()
        d.n = a.count
        for i in 0..<a.count {
            let x = Int(a[i]), y = Int(b[i])
            if x == y { d.same += 1; continue }
            d.maxAbs = max(d.maxAbs, abs(x - y))
            if (x > 127) != (y > 127) {
                d.binDiff += 1
                let px = i % w, py = i / w
                d.bx0 = min(d.bx0, px); d.by0 = min(d.by0, py); d.bx1 = max(d.bx1, px); d.by1 = max(d.by1, py)
            }
        }
        return d
    }
    var json: [String: Any] {
        ["n": n, "same_frac": sameFrac, "max_abs": maxAbs, "bin_diff_px": binDiff,
         "bin_diff_box": binDiff > 0 ? [bx0, by0, bx1, by1] : NSNull()]
    }
}
