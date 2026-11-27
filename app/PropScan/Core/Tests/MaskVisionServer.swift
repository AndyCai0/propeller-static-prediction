import CoreVideo
import Foundation

// Swift 版 Vision（Core/Sources/Mask/VisionSegmenter）的常驻服务端（2026-09-25，第三批 A）：只给 pipeline/tools/export_masks.py
// --swift-vision 用。从标准输入逐行读请求，按实时接收的做法算：整帧像素缓冲（cv::imread 解码成 BGRA）、Swift 算的裁剪框、
// Core Image 里裁剪后交 Vision。每处理完一帧在标准输出写一行结果。
//
// 请求：{"id", "jpg": 整帧 JPEG, "ring_hex": 裁剪带世界坐标 3n 个, "hub_hex": 毂 3 个, "T_hex": T_cam_from_world 16 个,
//        "K_hex": fx fy cx cy, "size": [w, h], "margin": 边距, "out": 软掩码原始字节写到这里,
//        "via_jpeg": 可选，true 时裁剪图先编成内存 JPEG 再交 Vision}
// 结果：{"id", "ok", "reason", "instances", "label", "tie", "crop": [x0, y0, x1, y1] 或 null, "hub_hex": [x, y], "sec": {分项}}

func emitLine(_ o: [String: Any]) {
    if let d = try? JSONSerialization.data(withJSONObject: o), let s = String(data: d, encoding: .utf8) { print(s) }
    fflush(stdout)
}

@main
struct MaskVisionServer {
    static func main() {
        let seg = VisionSegmenter()
        var lastPath = "", lastBuf: CVPixelBuffer? = nil
        while let line = readLine(strippingNewline: true), !line.isEmpty {
            autoreleasepool {
                guard let data = line.data(using: .utf8), let r = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                      let id = r["id"] as? String, let jpg = r["jpg"] as? String, let out = r["out"] as? String,
                      let size = r["size"] as? [Int], let margin = r["margin"] as? Int else {
                    emitLine(["id": "?", "ok": false, "reason": "bad_request"])
                    return
                }
                let t0 = nowNS()
                let f = ViewFrame(key: 0, K: mhexArr(r["K_hex"]), Tcw: Mat4(mhexArr(r["T_hex"])), width: size[0], height: size[1])
                let hub = mhexArr(r["hub_hex"])
                guard let crop = ViewMaskGeometry.visionCrop(ring: mhexP3(r["ring_hex"]), hub: (hub[0], hub[1], hub[2]), frame: f, margin: margin) else {
                    emitLine(["id": id, "ok": false, "reason": "no_crop", "crop": NSNull()])
                    return
                }
                let tCrop = secs(t0)
                let t1 = nowNS()
                do {
                    if jpg != lastPath || lastBuf == nil { lastBuf = try loadFrameBGRA(jpg); lastPath = jpg }
                } catch {
                    emitLine(["id": id, "ok": false, "reason": "read_failed", "crop": [crop.x0, crop.y0, crop.x1, crop.y1]])
                    return
                }
                let tRead = secs(t1)
                let res = seg.segment(pixelBuffer: lastBuf!, crop: crop, viaJPEG: r["via_jpeg"] as? Bool ?? false)
                var sec: [String: Any] = ["crop": tCrop, "read_frame": tRead]
                for (k, v) in res.seconds { sec[k] = v }
                if res.ok {
                    res.soft.withUnsafeBytes { _ = FileManager.default.createFile(atPath: out, contents: Data($0)) }
                }
                emitLine(["id": id, "ok": res.ok, "reason": res.reason, "instances": res.instances, "label": res.label, "tie": res.voteTie,
                          "crop": [crop.x0, crop.y0, crop.x1, crop.y1], "hub_hex": [mhx(crop.hubX), mhx(crop.hubY)], "sec": sec])
            }
        }
    }
}
