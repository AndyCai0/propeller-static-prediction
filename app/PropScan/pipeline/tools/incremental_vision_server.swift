import Foundation
import Vision
import CoreImage

// 常驻的 Vision 前景分割小程序：只供 incremental_bench.py 量"每帧调用一次"的开销，不接进流水线。
// 与 tools/vision_mask.swift 做同一件事（VNGenerateForegroundInstanceMaskRequest，毂周围 7×7 投票取物体，存软掩码 PNG），
// 区别只在于进程只启动一次：从标准输入逐行读请求，每处理完一张就在标准输出写一行结果。
//
// 请求（一行 JSON）：{"name": 名字, "jpg": 裁剪图路径, "png": 掩码输出路径, "w": 宽, "h": 高, "hub": [x, y]}
// 结果（一行 JSON）：{"name":…, "ok":true/false, "instances":物体个数, "reason":…, "ms": 这张图在程序里的用时}
// 空行或 EOF 结束。

struct Req: Decodable { let name: String; let jpg: String; let png: String; let w: Double; let h: Double; let hub: [Double] }
struct Out: Encodable { let name: String; let ok: Bool; let instances: Int; let reason: String; let ms: Double }

func emit(_ o: Out) {
    if let d = try? JSONEncoder().encode(o), let s = String(data: d, encoding: .utf8) { print(s) }
    fflush(stdout)
}

let ctx = CIContext()
let grey = CGColorSpace(name: CGColorSpace.linearGray)!

while let line = readLine(strippingNewline: true), !line.isEmpty {
    autoreleasepool {
        let t0 = DispatchTime.now().uptimeNanoseconds
        func ms() -> Double { Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6 }
        guard let data = line.data(using: .utf8), let r = try? JSONDecoder().decode(Req.self, from: data), r.hub.count == 2 else {
            emit(Out(name: "?", ok: false, instances: 0, reason: "bad_request", ms: 0))
            return
        }
        let handler = VNImageRequestHandler(url: URL(fileURLWithPath: r.jpg))
        let req = VNGenerateForegroundInstanceMaskRequest()
        do { try handler.perform([req]) } catch {
            emit(Out(name: r.name, ok: false, instances: 0, reason: "request_failed: \(error.localizedDescription)", ms: ms()))
            return
        }
        guard let obs = req.results?.first, !obs.allInstances.isEmpty else {
            emit(Out(name: r.name, ok: false, instances: 0, reason: "no_foreground", ms: ms()))
            return
        }
        let lab = obs.instanceMask
        CVPixelBufferLockBaseAddress(lab, .readOnly)
        let lw = CVPixelBufferGetWidth(lab), lh = CVPixelBufferGetHeight(lab), bpr = CVPixelBufferGetBytesPerRow(lab)
        let base = CVPixelBufferGetBaseAddress(lab)!.assumingMemoryBound(to: UInt8.self)
        let cx = Int(r.hub[0] / r.w * Double(lw)), cy = Int(r.hub[1] / r.h * Double(lh))
        var votes = [Int: Int]()
        for dy in -3...3 {
            for dx in -3...3 {
                let x = min(max(cx + dx, 0), lw - 1), y = min(max(cy + dy, 0), lh - 1)
                votes[Int(base[y * bpr + x]), default: 0] += 1
            }
        }
        CVPixelBufferUnlockBaseAddress(lab, .readOnly)
        guard let pick = votes.filter({ $0.key != 0 }).max(by: { $0.value < $1.value })?.key else {
            emit(Out(name: r.name, ok: false, instances: obs.allInstances.count, reason: "no_instance_at_hub", ms: ms()))
            return
        }
        do {
            let buf = try obs.generateScaledMaskForImage(forInstances: IndexSet(integer: pick), from: handler)
            try ctx.writePNGRepresentation(of: CIImage(cvPixelBuffer: buf), to: URL(fileURLWithPath: r.png), format: .L8, colorSpace: grey)
            emit(Out(name: r.name, ok: true, instances: obs.allInstances.count, reason: "", ms: ms()))
        } catch {
            emit(Out(name: r.name, ok: false, instances: obs.allInstances.count, reason: "mask_failed: \(error.localizedDescription)", ms: ms()))
        }
    }
}
