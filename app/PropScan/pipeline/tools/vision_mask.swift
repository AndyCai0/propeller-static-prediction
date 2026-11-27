import Foundation
import Vision
import CoreImage

// 用 macOS 自带的前景物体分割（Vision 的 VNGenerateForegroundInstanceMaskRequest）给每张裁剪图分出桨。
// 由 propscan/visionmask.py 编译并调用，不单独使用。
//
// 用法：vision_mask <输入目录> <输出目录>
// 输入目录里有若干 <名字>.jpg 和一个 crops.json：{"<名字>": {"w": 宽, "h": 高, "hub": [毂在图里的 x, y]}, ...}。
// 对每张图：分出前景里的各个物体，取毂所在的那一个，把它的软掩码（0 到 255）存成 <输出目录>/<名字>.png。
// 每张图在标准输出写一行 JSON：{"name":…, "ok":true/false, "instances":物体个数, "reason":…}。
//
// 为什么用它：按颜色分割在每种新的光照下都出过错（桌面反光饱和度接近桨、桨叶反射桌面的颜色、灯下的阴影偏蓝）。
// 2026-09-21 23:17 那次采集里按颜色分割的 120 帧只有少数完整，这个分割在最难的 8 帧上都分得完整。

struct Out: Encodable { let name: String; let ok: Bool; let instances: Int; let reason: String }

func emit(_ o: Out) {
    if let d = try? JSONEncoder().encode(o), let s = String(data: d, encoding: .utf8) { print(s) }
    fflush(stdout)
}

let args = CommandLine.arguments
guard args.count == 3 else {
    FileHandle.standardError.write("用法：vision_mask <输入目录> <输出目录>\n".data(using: .utf8)!)
    exit(2)
}
let inDir = URL(fileURLWithPath: args[1]), outDir = URL(fileURLWithPath: args[2])
guard let metaData = try? Data(contentsOf: inDir.appendingPathComponent("crops.json")),
      let meta = try? JSONSerialization.jsonObject(with: metaData) as? [String: [String: Any]] else {
    FileHandle.standardError.write("读不了 crops.json\n".data(using: .utf8)!)
    exit(2)
}
let ctx = CIContext()
let grey = CGColorSpace(name: CGColorSpace.linearGray)!

for (name, m) in meta.sorted(by: { $0.key < $1.key }) {
    autoreleasepool {
        let handler = VNImageRequestHandler(url: inDir.appendingPathComponent(name + ".jpg"))
        let req = VNGenerateForegroundInstanceMaskRequest()
        do { try handler.perform([req]) } catch {
            emit(Out(name: name, ok: false, instances: 0, reason: "request_failed: \(error.localizedDescription)"))
            return
        }
        guard let obs = req.results?.first, !obs.allInstances.isEmpty else {
            emit(Out(name: name, ok: false, instances: 0, reason: "no_foreground"))
            return
        }
        guard let hub = m["hub"] as? [Double], let w = m["w"] as? Double, let h = m["h"] as? Double, hub.count == 2 else {
            emit(Out(name: name, ok: false, instances: obs.allInstances.count, reason: "bad_meta"))
            return
        }
        // 标号图（低分辨率，每个像素是物体编号，0 是背景）里，毂周围 7×7 个像素投票
        let lab = obs.instanceMask
        CVPixelBufferLockBaseAddress(lab, .readOnly)
        let lw = CVPixelBufferGetWidth(lab), lh = CVPixelBufferGetHeight(lab), bpr = CVPixelBufferGetBytesPerRow(lab)
        let base = CVPixelBufferGetBaseAddress(lab)!.assumingMemoryBound(to: UInt8.self)
        let cx = Int(hub[0] / w * Double(lw)), cy = Int(hub[1] / h * Double(lh))
        var votes = [Int: Int]()
        for dy in -3...3 {
            for dx in -3...3 {
                let x = min(max(cx + dx, 0), lw - 1), y = min(max(cy + dy, 0), lh - 1)
                votes[Int(base[y * bpr + x]), default: 0] += 1
            }
        }
        CVPixelBufferUnlockBaseAddress(lab, .readOnly)
        guard let pick = votes.filter({ $0.key != 0 }).max(by: { $0.value < $1.value })?.key else {
            emit(Out(name: name, ok: false, instances: obs.allInstances.count, reason: "no_instance_at_hub"))
            return
        }
        do {
            let buf = try obs.generateScaledMaskForImage(forInstances: IndexSet(integer: pick), from: handler)
            try ctx.writePNGRepresentation(of: CIImage(cvPixelBuffer: buf), to: outDir.appendingPathComponent(name + ".png"),
                                           format: .L8, colorSpace: grey)
            emit(Out(name: name, ok: true, instances: obs.allInstances.count, reason: ""))
        } catch {
            emit(Out(name: name, ok: false, instances: obs.allInstances.count, reason: "mask_failed: \(error.localizedDescription)"))
        }
    }
}
