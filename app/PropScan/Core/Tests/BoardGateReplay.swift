import Foundation

// board_gate_v1 的逐帧回放（2026-11-20）：读会话里保存的帧（只读，cv::imread 灰度，与流水线 cv2.imread 同一段代码），
// 用手机与 Mac 端的 Swift 实现（Core/Sources/Board/BoardGate.swift）逐帧判定，写出 JSON，
// 再由 pipeline/tools/compare_board_gate.py 与流水线 propscan/board_gate.py 的逐帧结果比较。
// 用法：见 run_board_gate_replay.sh。

@main
struct BoardGateReplay {
    static func main() throws {
        setvbuf(stdout, nil, _IOLBF, 0)
        var args = Array(CommandLine.arguments.dropFirst())
        func opt(_ name: String) -> String? {
            guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
            let v = args[i + 1]; args.removeSubrange(i...(i + 1)); return v
        }
        let framesPath = opt("--frames"), outPath = opt("--out")
        let threads = opt("--threads").flatMap { Int32($0) }
        let limit = opt("--limit").flatMap { Int($0) }
        guard let sessionPath = args.first, let outPath else {
            print("用法：BoardGateReplay <会话目录> --out <输出.json> [--frames <帧号清单 JSON：frames[].frame_index>] [--threads N] [--limit 帧数]")
            exit(2)
        }
        if let t = threads { ps_opencv_set_num_threads(t) }
        let session = URL(fileURLWithPath: sessionPath)
        let meta = try JSONSerialization.jsonObject(with: Data(contentsOf: session.appendingPathComponent("meta.json"))) as! [String: Any]
        guard let bj = meta["board"] as? [String: Any], let board = ArucoGridBoard(json: bj), let gate = BoardGateV1(board: board) else {
            print("meta.json 里没有 aruco_grid 板"); exit(2)
        }
        let framesDir = session.appendingPathComponent("frames")
        var indices: [Int]
        if let fp = framesPath {
            let j = try JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: fp))) as! [String: Any]
            indices = (j["frames"] as! [[String: Any]]).map { ($0["frame_index"] as! NSNumber).intValue }
        } else {
            indices = try FileManager.default.contentsOfDirectory(atPath: framesDir.path).filter { $0.hasSuffix(".jpg") }
                .compactMap { Int($0.dropLast(4)) }.sorted()
        }
        if let l = limit { indices = Array(indices.prefix(l)) }
        var rows: [[String: Any]] = []
        var times: [Double] = []
        let t0 = CFAbsoluteTimeGetCurrent()
        for (n, fi) in indices.enumerated() {
            let stem = framesDir.appendingPathComponent(String(format: "%06d", fi))
            let fj = try JSONSerialization.jsonObject(with: Data(contentsOf: stem.appendingPathExtension("json"))) as! [String: Any]
            let K = (fj["intrinsics"] as! [NSNumber]).map { $0.doubleValue }
            var buf: UnsafeMutablePointer<UInt8>?
            var w: Int32 = 0, h: Int32 = 0
            guard ps_imread_gray(stem.appendingPathExtension("jpg").path, &buf, &w, &h) == 1, let b = buf else {
                rows.append(["frame_index": fi, "error": "imread"]); continue
            }
            let s = CFAbsoluteTimeGetCurrent()
            let r = gate.evaluate(gray: b, width: Int(w), height: Int(h), rowBytes: Int(w), K: (K[0], K[1], K[2], K[3]))
            times.append(CFAbsoluteTimeGetCurrent() - s)
            free(b)
            var row: [String: Any] = ["frame_index": fi, "ok": r.outcome.ok, "reason": r.outcome.reason?.rawValue ?? NSNull(),
                                      "n_markers": r.outcome.markers, "rms_px": r.outcome.rmsPx ?? NSNull()]
            if let T = r.T { row["T"] = T.m }
            rows.append(row)
            if (n + 1) % 500 == 0 { print("  \(n + 1)/\(indices.count)") }
        }
        let sorted = times.sorted()
        let out: [String: Any] = ["session": session.path, "constants": [
                                    "name": BoardGateV1.name, "downscale": BoardGateV1.downscale, "small_subpix_win": BoardGateV1.smallSubpixWin,
                                    "full_subpix_win": BoardGateV1.fullSubpixWin, "subpix_max_iter": BoardGateV1.subpixMaxIter,
                                    "subpix_eps": BoardGateV1.subpixEps, "inset_mm": BoardGateV1.insetMM, "max_rms_px": BoardGateV1.maxRmsPx,
                                    "min_markers": BoardGateV1.minMarkers],
                                  "opencv": String(cString: ps_opencv_version()), "threads": Int(ps_opencv_get_num_threads()),
                                  "evaluate_ms": ["median": 1000 * (sorted.isEmpty ? 0 : sorted[sorted.count / 2]),
                                                  "p95": 1000 * (sorted.isEmpty ? 0 : sorted[Int(Double(sorted.count - 1) * 0.95)])],
                                  "elapsed_s": CFAbsoluteTimeGetCurrent() - t0, "frames": rows]
        try JSONSerialization.data(withJSONObject: out, options: [.sortedKeys]).write(to: URL(fileURLWithPath: outPath))
        let ok = rows.filter { ($0["ok"] as? Bool) == true }.count
        print("\(rows.count) 帧，合格 \(ok)；判定用时中位 \(String(format: "%.1f", 1000 * (sorted.isEmpty ? 0 : sorted[sorted.count / 2]))) ms")
    }
}
