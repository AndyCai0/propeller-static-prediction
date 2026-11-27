import Foundation

// 毂顶高度：LiDAR 深度（移植清单第 15 项之 hub_height_from_depth；2026-09-25，第二阶段第三批 C）。
//
// 原型每次输出从磁盘重读约 200 张深度图。这里改成帧到达时存一小块：
// - 帧到达时（HubDepthStore.arrive），只留"桨可能在的地方"附近的深度：以最近一次找桨给的桨心为轴、半径 12 mm 加余量 marginMM
//   的竖直圆柱（桌面以上 zLoMM 到 zHiMM）投到深度图上的外接矩形，按原始 float32 存（置信度 < 1 的已置 0，与原函数相同）。
//   从这个范围里任何一点看，仰角都到不了 45° 的帧不存（原函数也不会用它）。
// - 还没有桨心时（第一次找桨之前），整张深度图先存着；第一次给桨心时裁成小块。
// - 每次输出（HubDepthStore.hubHeight）按原函数逐帧计算，用这一次的位姿与桨心。要读的像素都在存下的小块里时，结果与读整张图相同；
//   不在时这一帧记为"缺"（计数写进结果），不参与。
// 余量要盖住：输出之间桨心的漂移（height_freeze 报告：沿展向 4 到 14 mm）、帧位姿的变化（向内偏差重解、补帧换锚点，毫米以下）。

public struct DepthIntrinsics {
    /// session.py depth_intrinsics：彩色内参按同视场缩放到深度图尺寸，主点先移到以图像角为原点的坐标再缩放
    public static func from(rgbK K: (Double, Double, Double, Double), rgbSize: (Int, Int), depthSize: (Int, Int)) -> (Double, Double, Double, Double) {
        let sx = Double(depthSize.0) / Double(rgbSize.0)
        let sy = Double(depthSize.1) / Double(rgbSize.1)
        return (K.0 * sx, K.1 * sy, (K.2 + 0.5) * sx - 0.5, (K.3 + 0.5) * sy - 0.5)
    }
}

/// 深度图的一块（原始 float32，米；置信度 < 1 的已置 0）
public struct DepthPatch {
    public var x0: Int, y0: Int, w: Int, h: Int
    public var fullW: Int, fullH: Int
    public var depth: [Float]
    public var bytes: Int { depth.count * 4 }
    @inline(__always) func contains(_ u: Int, _ v: Int) -> Bool { u >= x0 && v >= y0 && u < x0 + w && v < y0 + h }
    @inline(__always) func at(_ u: Int, _ v: Int) -> Float { depth[(v - y0) * w + (u - x0)] }
}

public enum HubDepth {
    public enum FrameResult: Equatable {
        case noPose, lowElevation(Double), behind, few(Int), missing, value(Double, Int)
        public var value: Double? { if case .value(let v, _) = self { return v }; return nil }
    }

    /// hub_height_from_depth 循环体（tabletop.py 第 690–723 行）的一帧。W：相机到世界（米）；Kd：深度内参。
    public static func frameValue(W: Mat4?, Kd: (Double, Double, Double, Double), patch: DepthPatch?, centre: V3, n: V3, p0: V3,
                                  radiusMM: Double = 12.0, minElDeg: Double = 45.0) -> FrameResult {
        guard let W0 = W else { return .noPose }
        let Wm = GMath.mm(W0)
        let cam = V3(Wm[0, 3], Wm[1, 3], Wm[2, 3])
        let d = centre - cam
        let s = min(max(-GMath.dot(d, n) / max(GMath.norm(d), 1e-6), -1.0), 1.0)
        let el = PY.degrees(asin(s))
        if el < minElDeg { return .lowElevation(el) }
        let Tcw = Wm.inverse()
        let (u0, v0, z) = GMath.project(centre, Tcw, Kd)
        if z <= 10 { return .behind }
        guard let pt = patch else { return .missing }
        let (fx, fy, cx, cy) = Kd
        let r = max(1.5, radiusMM * fx / z)
        let ua = GMath.truncInt(u0 - r), ub = GMath.truncInt(u0 + r)
        let va = GMath.truncInt(v0 - r), vb = GMath.truncInt(v0 + r)
        var vals = [Double]()
        var nGood = 0
        if ub < ua || vb < va { return .few(0) }
        let w = pt.fullW, h = pt.fullH
        for vi in va...vb {
            for ui in ua...ub {
                let du = Double(ui) - u0, dv = Double(vi) - v0
                if !(du * du + dv * dv <= r * r) || ui < 0 || ui >= w || vi < 0 || vi >= h { continue }
                if !pt.contains(ui, vi) { return .missing }
                let zz = Double(pt.at(ui, vi)) * 1000.0
                if !(zz > 50 && zz < 1500) { continue }
                nGood += 1
                let P = V3((Double(ui) - cx) / fx * zz, (Double(vi) - cy) / fy * zz, zz)
                let Pw = GMath.apply(Wm, P)
                vals.append(GMath.dot(Pw - p0, n))
            }
        }
        if nGood < 5 { return .few(nGood) }
        return .value(NP.median(vals), nGood)
    }
}

/// 帧到达时存的深度小块，与每次输出的毂顶高度。只在一个串行队列上用（不是线程安全的）。
public final class HubDepthStore {
    public struct Params {
        public var marginMM = 30.0           // 桨心水平位置的余量（mm）
        public var zLoMM = -20.0             // 圆柱在桌面以上的高度范围（mm）：盖住找桨给的桨心高度（固定高度、按一致性搜索的 0–300 mm）
        public var zHiMM = 220.0
        public var radiusMM = 12.0           // 原函数取点的半径
        public var minElDeg = 45.0
        public var edgePx = 2                // 投影外接矩形四周另加的像素
        public var settleMM = 10.0           // 连续两次找桨的桨心相差不超过这么多才定锚点
        public var maxPending = 600          // 定锚点之前最多整张存这么多帧（约 88 MB），超过就按当时的桨心裁
        public init() {}
    }

    public struct Stats {
        public var nArrived = 0, nStoredPatch = 0, nStoredFull = 0, nSkippedLowEl = 0, nNoDepth = 0
        public var bytes = 0
        public var arriveSeconds = 0.0
    }

    public var params: Params
    public private(set) var patches: [Int: DepthPatch] = [:]
    private var pending: [Int: (W: Mat4, Kd: (Double, Double, Double, Double))] = [:]
    public private(set) var anchor: V3?          // 桌面上的桨心（世界 mm），已投到平面上
    private var candidate: V3?
    public let n: V3, p0: V3
    public private(set) var stats = Stats()

    public init(n: V3 = V3(0, 0, 1), p0: V3 = V3(0, 0, 0), params: Params = Params()) {
        self.n = n; self.p0 = p0; self.params = params
    }

    /// 帧到达。W：这一帧此刻的（板）世界位姿（相机到世界，米），没有时传 nil（只有位姿可知时才能裁小块，否则整张存着）；
    /// depth：depthSize.0 × depthSize.1 个 float32（米）；conf：同尺寸的置信度，没有时 nil。
    public func arrive(k: Int, W: Mat4?, rgbK: (Double, Double, Double, Double), rgbSize: (Int, Int), depthSize: (Int, Int),
                       depth: UnsafeBufferPointer<Float>, conf: UnsafeBufferPointer<UInt8>?) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        defer { stats.arriveSeconds += Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9 }
        stats.nArrived += 1
        let (dw, dh) = depthSize
        if min(dw, dh) == 0 || depth.count != dw * dh { stats.nNoDepth += 1; return }
        let Kd = DepthIntrinsics.from(rgbK: rgbK, rgbSize: rgbSize, depthSize: depthSize)
        var rect: (Int, Int, Int, Int)? = (0, 0, dw, dh)
        if let a = anchor, let W0 = W {
            guard let r = region(W: W0, Kd: Kd, depthSize: depthSize, anchor: a) else { stats.nSkippedLowEl += 1; return }
            rect = r
        } else if let W0 = W {
            pending[k] = (W0, Kd)
        }
        guard let (x0, y0, w, h) = rect else { return }
        var buf = [Float](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                let i = (y0 + y) * dw + (x0 + x)
                var v = depth[i]
                if let c = conf, c[i] < 1 { v = 0 }
                buf[y * w + x] = v
            }
        }
        let p = DepthPatch(x0: x0, y0: y0, w: w, h: h, fullW: dw, fullH: dh, depth: buf)
        if let old = patches[k] { stats.bytes -= old.bytes }
        patches[k] = p
        stats.bytes += p.bytes
        if w == dw && h == dh { stats.nStoredFull += 1 } else { stats.nStoredPatch += 1 }
    }

    /// 最近一次按掩码求桨高时定的桨心（世界 mm；GlobalGeometry.run 自动给）。连续两次给的桨心在桌面上相差不超过 settleMM 时才当作锚点（此后到达的帧按它裁小块），
    /// 并把此前整张存着的深度图裁成小块。不用找桨的桨心：桨高还没定时，找桨按错的高度把两端投到平面上，桌面位置沿视线偏几十毫米
    /// （正面会话 t=10 s 按 0 mm 找到的桨心、反面 t=10–40 s 按 170、179、32 mm 找到的桨心，都与之后的差出余量以外）。
    /// 整张存着的帧超过 maxPending 时不再等，按这次的桨心裁。
    public func setAnchor(_ centre: V3) {
        let a = centre - (GMath.dot(centre - p0, n)) * n
        let prev = candidate
        candidate = a
        if anchor == nil {
            let settled = prev.map { GMath.norm($0 - a) <= params.settleMM } ?? false
            if !settled && pending.count <= params.maxPending { return }
        }
        anchor = a
        if pending.isEmpty { return }
        for (k, e) in pending {
            guard let p = patches[k] else { continue }
            stats.bytes -= p.bytes
            stats.nStoredFull -= 1
            guard let (x0, y0, w, h) = region(W: e.W, Kd: e.Kd, depthSize: (p.fullW, p.fullH), anchor: a) else {
                patches[k] = nil
                stats.nSkippedLowEl += 1
                continue
            }
            var buf = [Float](repeating: 0, count: w * h)
            for y in 0..<h { for x in 0..<w { buf[y * w + x] = p.depth[(y0 + y) * p.fullW + (x0 + x)] } }
            let q = DepthPatch(x0: x0, y0: y0, w: w, h: h, fullW: p.fullW, fullH: p.fullH, depth: buf)
            patches[k] = q
            stats.bytes += q.bytes
            stats.nStoredPatch += 1
        }
        pending.removeAll()
    }

    /// 竖直圆柱投到深度图上的外接矩形；从范围里任一点看仰角都不到 minElDeg 时 nil；有点在相机后面时整张。
    func region(W: Mat4, Kd: (Double, Double, Double, Double), depthSize: (Int, Int), anchor a: V3) -> (Int, Int, Int, Int)? {
        let P = params
        let Wm = GMath.mm(W)
        let cam = V3(Wm[0, 3], Wm[1, 3], Wm[2, 3])
        let rel = cam - a
        let up = GMath.dot(rel, n)
        let hor = GMath.norm(rel - up * n)
        let elMax = PY.degrees(atan2(up - P.zLoMM, max(hor - P.marginMM, 0)))
        if elMax < P.minElDeg { return nil }
        // 桌面上两个正交方向
        var ex = abs(n.x) < 0.9 ? V3(1, 0, 0) : V3(0, 1, 0)
        ex = ex - GMath.dot(ex, n) * n
        ex = ex / GMath.norm(ex)
        let ey = V3(n.y * ex.z - n.z * ex.y, n.z * ex.x - n.x * ex.z, n.x * ex.y - n.y * ex.x)
        let rho = P.radiusMM + P.marginMM
        let Tcw = Wm.inverse()
        var umin = Double.infinity, umax = -Double.infinity, vmin = Double.infinity, vmax = -Double.infinity
        var zmin = Double.infinity
        for zc in [P.zLoMM, P.zHiMM] {
            for i in 0..<32 {
                let t = 2 * Double.pi * Double(i) / 32
                let pw = a + zc * n + rho * (cos(t) * ex + sin(t) * ey)
                let (u, v, z) = GMath.project(pw, Tcw, Kd)
                if z <= 10 { return (0, 0, depthSize.0, depthSize.1) }
                umin = min(umin, u); umax = max(umax, u); vmin = min(vmin, v); vmax = max(vmax, v); zmin = min(zmin, z)
            }
        }
        // 32 点多边形在圆内，外接矩形最多小 rho*(1-cos(π/32)) ≈ 0.2 mm；另加 edgePx 与 1 像素的取整
        let pad = Double(P.edgePx) + 1.0 + rho * (1 - cos(Double.pi / 32)) * Kd.0 / zmin
        let x0 = max(0, Int((umin - pad).rounded(.down))), y0 = max(0, Int((vmin - pad).rounded(.down)))
        let x1 = min(depthSize.0, Int((umax + pad).rounded(.up)) + 1), y1 = min(depthSize.1, Int((vmax + pad).rounded(.up)) + 1)
        if x1 <= x0 || y1 <= y0 { return nil }
        return (x0, y0, x1 - x0, y1 - y0)
    }

    public struct Result {
        public var hTopMM: Double?
        public var nDepth: Int
        public var nMissing: Int
        public var frames: [(k: Int, r: HubDepth.FrameResult)]
        public var seconds: Double
    }

    /// hub_height_from_depth(session, idx, n, p0, centre)：poses[k] 为这次输出时帧 k 的位姿，Kd(k) 给深度内参。
    public func hubHeight(idx: [Int], poses: [Mat4?], Kd: (Int) -> (Double, Double, Double, Double), centre: V3) -> Result {
        let t0 = DispatchTime.now().uptimeNanoseconds
        var vals = [Double]()
        var frames = [(k: Int, r: HubDepth.FrameResult)]()
        var nMiss = 0
        for k in idx {
            let r = HubDepth.frameValue(W: poses[k], Kd: Kd(k), patch: patches[k], centre: centre, n: n, p0: p0,
                                        radiusMM: params.radiusMM, minElDeg: params.minElDeg)
            if case .missing = r { nMiss += 1 }
            if let v = r.value { vals.append(v) }
            frames.append((k, r))
        }
        let h: Double? = vals.count < 5 ? nil : NP.median(vals)
        return Result(hTopMM: h, nDepth: vals.count, nMissing: nMiss, frames: frames,
                      seconds: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9)
    }
}
