import Foundation

// 逐帧掩码的其余部分（清单第 11、12 项，2026-09-25 第二阶段第三批 A）。
//
// 对应 propscan/tabletop.py colour_views 在板模式加 Vision（mask_source="vision"、BOARD_MASKER 已设）时每帧做的事，
// 除板判据本身（BOARD_MASKER，B 做）以外：
//   1. roi(frame:)：范围（长圆形加高 roi_height_mm 的一块板）投到画面、取凸包填充、外接矩形；
//      visionOutside(_:roi:)：Vision 缓存条目在外接矩形里的部分与范围相与（交给板判据的 outside_mask）；
//   2. （调用方用板判据得到掩码 m 与"不知道"区域 unk）
//   3. finish(...)：不知道的区域从范围里去掉；与毂处核心盘相连的最大一块（不知道的区域当作连通）；填洞；
//      切掉支撑物圆柱；是否碰到范围边；再按 incremental_reconstruct.entry_from_view 压缩成重解要的缓存条目
//      （范围外接矩形加 4 像素里的掩码与"不知道"区域，np.packbits 的格式，与 Recon/ReconViewInput 相同）。
// 另有 _vision_masks 的裁剪框（visionCrop(frame:margin:)）与 capsule_polygon。
// OpenCV 的调用（凸包与填充、连通块、填洞、膨胀）经 PSMaskCV.h，与 cv2 走同一段代码；支撑物区域用 Recon/SupportRegion
// （与 support_silhouette 逐像素相同，第一批已核对），只在外接矩形里画出来。
// 没有共享状态；同一个 ViewMaskGeometry 可以在多个线程上用。

public typealias P3 = (Double, Double, Double)

/// 一帧的相机：内参 fx, fy, cx, cy；T_cam_from_world（平移 mm）；画面尺寸。
public struct ViewFrame {
    public var key: Int
    public var K: [Double]
    public var Tcw: Mat4
    public var width: Int
    public var height: Int
    public init(key: Int, K: [Double], Tcw: Mat4, width: Int, height: Int) {
        self.key = key; self.K = K; self.Tcw = Tcw; self.width = width; self.height = height
    }
}

/// 外接矩形里的范围：roiS 是 bw × bh 的 0/1 图（行宽 bw）。
public struct ViewROI {
    public var x0: Int, y0: Int, bw: Int, bh: Int
    public var roiS: [UInt8]
}

/// 重解要的缓存条目（incremental_reconstruct.entry_from_view）与 colour_views 这一帧的记录。
public struct ViewMaskEntry {
    public var key: Int
    public var rect: (x0: Int, y0: Int, w: Int, h: Int)
    public var maskBits: [UInt8]
    public var unkBits: [UInt8]
    public var hadSupport: Bool
    public var areaPx: Int
    public var touchesROI: Bool
    public var unknownPx: Int?
    public var supportMasked: Bool?
    public func reconInput(K: [Double], Tcw: Mat4, revision: Int = 0) -> ReconViewInput {
        ReconViewInput(key: key, rect: rect, maskBits: maskBits, unkBits: unkBits, K: K, Tcw: Tcw, hadSupport: hadSupport,
                       entryAreaPx: areaPx, revision: revision)
    }
}

public enum ViewMaskOutcome {
    case entry(ViewMaskEntry)
    case skipped(String)
}

/// colour_views 一次调用的几何（桌面坐标系里的范围、核心盘、支撑物、Vision 裁剪带），换成世界坐标一次算好。
public struct ViewMaskGeometry {
    public let Twt: Mat4                 // T_world_from_table = inv(T_tw)
    public let ringW: [P3]               // 范围：多边形在 z = 0 与 z = roiHeight 两层
    public let coreW: [P3]               // 毂处核心盘（24 点）
    public let support: SupportCylinder?
    public let visionRingW: [P3]         // Vision 裁剪带：多边形在 zLo 与 zHi 两层
    public let hubW: P3                  // 毂：(0, 0, (zLo + zHi) / 2)

    /// Twt 由调用方给（实时时用 Ttw.inverse()；回放时用 Python 的 np.linalg.inv 结果，末位才相同）。
    /// roiPoly：范围多边形（capsule_polygon(R_est + 45, 0.18 R_est + 55)）；roiHeightMM：h_hull；
    /// visionPoly、visionZLo、visionZHi：vision_crop 的多边形与高度（capsule_polygon(R_cov + 20, 0.16 R_cov + 20)，z_mid ∓ 20）。
    public init(Twt: Mat4, roiPoly: [(Double, Double)], roiHeightMM: Double, coreRadiusMM: Double = 10.0, support: SupportCylinder?,
                visionPoly: [(Double, Double)], visionZLo: Double, visionZHi: Double) {
        self.Twt = Twt
        self.support = support
        func ring(_ poly: [(Double, Double)], _ zs: [Double]) -> [P3] {
            var out = [P3]()
            for z in zs { for p in poly { out.append(ViewMaskGeometry.applyNP(Twt, p.0, p.1, z)) } }
            return out
        }
        ringW = ring(roiPoly, [0.0, roiHeightMM])
        let th = NP.linspace(0, 2 * Double.pi, 24, endpoint: false)
        let coreZ = support == nil ? 4.0 : support!.zTopMM + 6.0
        coreW = th.map { ViewMaskGeometry.applyNP(Twt, coreRadiusMM * cos($0), coreRadiusMM * sin($0), coreZ) }
        visionRingW = ring(visionPoly, [visionZLo, visionZHi])
        hubW = ViewMaskGeometry.applyNP(Twt, 0.0, 0.0, 0.5 * (visionZLo + visionZHi))
    }

    /// tabletop.capsule_polygon：桌面坐标系里沿 x 轴的长圆形（右半圆 n_arc 点，再取负得左半圆）。
    public static func capsulePolygon(halfLength: Double, halfWidth: Double, nArc: Int = 24) -> [(Double, Double)] {
        let a = NP.linspace(-Double.pi / 2, Double.pi / 2, nArc)
        let right = a.map { (halfLength - halfWidth + halfWidth * cos($0), halfWidth * sin($0)) }
        return right + right.map { (-$0.0, -$0.1) }
    }

    /// numpy 的 P @ T[:3,:3].T + T[:3,3]（每行）：matmul 在这台机器上按 a·x、再依次乘加 b·y、c·z（融合乘加），最后加平移。
    /// 2026-09-25 用正面试运行的 20 个裁剪框核对：这样写毂的位置 20/20 与 Python 逐位相同；Recon 的 Mat4.apply（不融合）只有 16/20。
    @inline(__always) public static func applyNP(_ T: Mat4, _ x: Double, _ y: Double, _ z: Double) -> P3 {
        let m = T.m
        let r0 = fma(m[2], z, fma(m[1], y, m[0] * x)) + m[3]
        let r1 = fma(m[6], z, fma(m[5], y, m[4] * x)) + m[7]
        let r2 = fma(m[10], z, fma(m[9], y, m[8] * x)) + m[11]
        return (r0, r1, r2)
    }

    /// tabletop._project：Pc = P @ T_cw[:3,:3].T + T_cw[:3,3]；u = fx·x / z + cx。
    @inline(__always) public static func project(_ P: [P3], _ f: ViewFrame) -> (uv: [(Double, Double)], z: [Double]) {
        var uv = [(Double, Double)](), zs = [Double]()
        uv.reserveCapacity(P.count); zs.reserveCapacity(P.count)
        for p in P {
            let c = ViewMaskGeometry.applyNP(f.Tcw, p.0, p.1, p.2)
            uv.append((f.K[0] * c.0 / c.2 + f.K[2], f.K[1] * c.1 / c.2 + f.K[3]))
            zs.append(c.2)
        }
        return (uv, zs)
    }

    static func roundPts(_ uv: [(Double, Double)]) -> [Int32] {
        var out = [Int32]()
        out.reserveCapacity(2 * uv.count)
        for p in uv {
            out.append(Int32(p.0.rounded(.toNearestOrEven)))
            out.append(Int32(p.1.rounded(.toNearestOrEven)))
        }
        return out
    }

    // ------------------------------------------------------------ 第 9 项：Vision 的裁剪框
    /// tabletop._vision_masks 里每帧的裁剪框：Vision 裁剪带投到画面，外接矩形四周加 margin 像素，裁到画面内。
    /// 有点 z <= 10 mm 或裁剪框不到 64 像素时返回 nil（与原函数跳过的条件相同）。
    public func visionCrop(frame f: ViewFrame, margin: Int) -> VisionCrop? {
        ViewMaskGeometry.visionCrop(ring: visionRingW, hub: hubW, frame: f, margin: margin)
    }

    /// 同上，裁剪带与毂由调用方给（量支撑物用的高带子，或回放时用 Python 算好的世界坐标）。
    public static func visionCrop(ring: [P3], hub: P3, frame f: ViewFrame, margin: Int) -> VisionCrop? {
        let (uv, z) = ViewMaskGeometry.project(ring, f)
        if z.contains(where: { $0 <= 10 }) { return nil }
        var umin = Double.infinity, umax = -Double.infinity, vmin = Double.infinity, vmax = -Double.infinity
        for p in uv { umin = min(umin, p.0); umax = max(umax, p.0); vmin = min(vmin, p.1); vmax = max(vmax, p.1) }
        // Python 的 int() 向零取整，与 Swift 的 Int(Double) 相同
        let x0 = max(0, Int(umin) - margin), y0 = max(0, Int(vmin) - margin)
        let x1 = min(f.width, Int(umax) + margin), y1 = min(f.height, Int(vmax) + margin)
        if x1 - x0 < 64 || y1 - y0 < 64 { return nil }
        let (huv, _) = ViewMaskGeometry.project([hub], f)
        return VisionCrop(x0: x0, y0: y0, x1: x1, y1: y1, hubX: huv[0].0 - Double(x0), hubY: huv[0].1 - Double(y0))
    }

    // ------------------------------------------------------------ 第 11 项：范围
    /// colour_views：范围投到画面、凸包填充（整幅画布，与 Python 相同）、面积不到 5000 像素跳过、外接矩形。
    /// 返回 nil 时 colour_views 直接跳过这一帧（不写记录，原型里记为 not_returned）。
    public func roi(frame f: ViewFrame) -> ViewROI? {
        let (uv, z) = ViewMaskGeometry.project(ringW, f)
        if z.contains(where: { $0 <= 10 }) { return nil }
        let pts = ViewMaskGeometry.roundPts(uv)
        let W = f.width, H = f.height
        var full = [UInt8](repeating: 0, count: W * H)
        var rect = [Int32](repeating: 0, count: 4)
        let ok = full.withUnsafeMutableBufferPointer { p -> Bool in
            guard ps_mask_fill_convex_hull(p.baseAddress!, Int32(W), Int32(H), W, pts, Int32(uv.count), 1) == 1 else { return false }
            return ps_mask_bounding_rect(p.baseAddress!, Int32(W), Int32(H), W, &rect) == 1
        }
        guard ok else { return nil }
        let x0 = Int(rect[0]), y0 = Int(rect[1]), bw = Int(rect[2]), bh = Int(rect[3])
        var roiS = [UInt8](repeating: 0, count: bw * bh)
        var area = 0
        full.withUnsafeBufferPointer { src in
            roiS.withUnsafeMutableBufferPointer { dst in
                for r in 0..<bh {
                    let s = src.baseAddress! + (y0 + r) * W + x0, d = dst.baseAddress! + r * bw
                    for c in 0..<bw { let v = s[c]; d[c] = v; area += Int(v) }
                }
            }
        }
        if area < 5000 { return nil }
        return ViewROI(x0: x0, y0: y0, bw: bw, bh: bh, roiS: roiS)
    }

    /// colour_views：_unpack_vision(vision[k], w, h)[y0:y0+bh, x0:x0+bw] & roi_s（交给板判据的 outside_mask）。
    public func visionOutside(_ e: VisionEntry, roi r: ViewROI) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: r.bw * r.bh)
        let ex1 = e.x0 + e.width, ey1 = e.y0 + e.height
        let ys = max(r.y0, e.y0), ye = min(r.y0 + r.bh, ey1)
        let xs = max(r.x0, e.x0), xe = min(r.x0 + r.bw, ex1)
        if ys >= ye || xs >= xe { return out }
        e.bits.withUnsafeBufferPointer { b in
            for y in ys..<ye {
                let rowBase = (y - e.y0) * e.width - e.x0
                for x in xs..<xe {
                    let i = rowBase + x
                    let o = (y - r.y0) * r.bw + (x - r.x0)
                    if b[i >> 3] & (UInt8(0x80) >> UInt8(i & 7)) != 0 && r.roiS[o] != 0 { out[o] = 1 }
                }
            }
        }
        return out
    }

    // ------------------------------------------------------------ 第 11、12 项：板判据之后
    /// colour_views 在板判据之后的部分，加 entry_from_view。
    /// m：板判据的掩码（bw × bh，0/1；板判据跳过这一帧时为 nil，skipReason 是它给的原因）；unk：板判据的"不知道"区域（没有时 nil）。
    /// timings 非 nil 时追加分项用时（秒）。
    public func finish(frame f: ViewFrame, roi r0: ViewROI, m m0: [UInt8]?, unk: [UInt8]?, skipReason: String = "board_mask_failed",
                       timings: UnsafeMutablePointer<[(String, Double)]>? = nil) -> ViewMaskOutcome {
        var t = DispatchTime.now().uptimeNanoseconds
        func lap(_ name: String) {
            guard let tp = timings else { return }
            let n = DispatchTime.now().uptimeNanoseconds; tp.pointee.append((name, Double(n - t) / 1e9)); t = n
        }
        var r = r0
        let bw = r.bw, bh = r.bh, n = bw * bh
        var unknownPx: Int? = nil
        if let u = unk {
            var c = 0
            for i in 0..<n where u[i] != 0 { r.roiS[i] = 0; c += Int(u[i]) }
            unknownPx = c
        }
        guard var m = m0 else { return .skipped(skipReason) }
        // 只留与毂处相连的那一块（毂与两叶连成一体）
        let (uvc, _) = ViewMaskGeometry.project(coreW, f)
        let cpts = ViewMaskGeometry.roundPts(uvc)
        var coreS = [UInt8](repeating: 0, count: n)
        _ = coreS.withUnsafeMutableBufferPointer { p in
            ps_mask_fill_poly(p.baseAddress!, Int32(bw), Int32(bh), bw, cpts, Int32(uvc.count), 1, Int32(-r.x0), Int32(-r.y0))
        }
        if let u = unk {
            for i in 0..<n { m[i] = (m[i] > 0 || u[i] > 0) ? 1 : 0 }       // 判断不了的一圈当作连通的
        }
        lap("core_poly")
        var labels = [Int32](repeating: 0, count: n)
        var stats = [Int32](repeating: 0, count: 5 * 4096)
        var ncomp = m.withUnsafeBufferPointer { mp in
            labels.withUnsafeMutableBufferPointer { lp in
                ps_mask_connected_components(mp.baseAddress!, Int32(bw), Int32(bh), bw, lp.baseAddress!, &stats, 4096)
            }
        }
        if ncomp > 4096 {
            stats = [Int32](repeating: 0, count: 5 * Int(ncomp))
            ncomp = m.withUnsafeBufferPointer { mp in
                labels.withUnsafeMutableBufferPointer { lp in
                    ps_mask_connected_components(mp.baseAddress!, Int32(bw), Int32(bh), bw, lp.baseAddress!, &stats, ncomp)
                }
            }
        }
        if ncomp < 0 { return .skipped("connected_components_failed") }
        var atCore = [Bool](repeating: false, count: Int(ncomp))
        for i in 0..<n where coreS[i] != 0 { atCore[Int(labels[i])] = true }
        var best = 0, bestArea = 0
        for c in 1..<max(1, Int(ncomp)) {
            let a = Int(stats[5 * c + 4])
            if a > bestArea && atCore[c] { best = c; bestArea = a }
        }
        lap("components")
        if best == 0 { return .skipped("no_component_at_hub") }
        var maskS = [UInt8](repeating: 0, count: n)
        for i in 0..<n where Int(labels[i]) == best { maskS[i] = 1 }
        if let u = unk {
            var a = 0
            for i in 0..<n { if u[i] > 0 { maskS[i] = 0 }; a += Int(maskS[i]) }
            bestArea = a
        }
        // 填洞：毂孔里露出的桌面不算洞，外形只要外轮廓
        var filled = [UInt8](repeating: 0, count: n)
        _ = maskS.withUnsafeBufferPointer { s in
            filled.withUnsafeMutableBufferPointer { d in ps_mask_fill_holes(s.baseAddress!, Int32(bw), Int32(bh), bw, d.baseAddress!, bw) }
        }
        maskS = filled
        lap("fill_holes")
        // 支撑物圆柱：画面里占的区域当作"不是物体"；切掉之前的掩码留给重解（recentre_support 挪圆柱后重算）
        var restoreS: [UInt8]? = nil
        var supportMasked: Bool? = nil
        if let sup = support {
            let reg = SupportRegion.compute(Tcw: f.Tcw, K: f.K, size: (f.width, f.height), Twt: Twt, support: sup)
            supportMasked = reg != nil
            if let reg = reg {
                restoreS = maskS
                let supS = reg.rasterize(x0: r.x0, y0: r.y0, w: bw, h: bh)
                var a = 0
                for i in 0..<n { if supS[i] != 0 { maskS[i] = 0 }; a += Int(maskS[i]) }
                bestArea = a
            }
        }
        lap("support")
        // 物体伸到范围边上：别的东西连进来了，或桨的一部分在画面外（只作记录）
        var dil = [UInt8](repeating: 0, count: n)
        _ = maskS.withUnsafeBufferPointer { s in
            dil.withUnsafeMutableBufferPointer { d in ps_mask_dilate_square(s.baseAddress!, Int32(bw), Int32(bh), bw, 3, d.baseAddress!, bw) }
        }
        var touches = false
        for i in 0..<n where dil[i] != 0 && r.roiS[i] == 0 { touches = true; break }
        if restoreS != nil { touches = false }        // 瓶身伸出范围是正常的
        lap("touches")
        // entry_from_view：范围（去掉不知道的区域之后）的外接矩形加 4 像素
        var xmin = Int.max, xmax = Int.min, ymin = Int.max, ymax = Int.min
        r.roiS.withUnsafeBufferPointer { rp in
            for yy in 0..<bh {
                let row = rp.baseAddress! + yy * bw
                var first = -1, last = -1
                for xx in 0..<bw where row[xx] != 0 { if first < 0 { first = xx }; last = xx }
                if first >= 0 { xmin = min(xmin, first); xmax = max(xmax, last); ymin = min(ymin, yy); ymax = max(ymax, yy) }
            }
        }
        if xmin == Int.max { return .skipped("empty_roi_after_unknown") }
        let pad = 4
        let X0 = max(0, r.x0 + xmin - pad), Y0 = max(0, r.y0 + ymin - pad)
        let X1 = min(f.width, r.x0 + xmax + 1 + pad), Y1 = min(f.height, r.y0 + ymax + 1 + pad)
        let W = X1 - X0, H = Y1 - Y0
        // 直接按位写：rect 里在外接矩形 bbox 以外的像素，掩码 0、"不知道" 1
        var mb = [UInt8](repeating: 0, count: (W * H + 7) / 8)
        var ub = [UInt8](repeating: 0, count: (W * H + 7) / 8)
        let src = restoreS ?? maskS
        let andRoi = restoreS == nil               // 没有支撑物时 sdf > 0：范围外是 NaN；有时 support_restore["mask"] 不与范围相与
        r.roiS.withUnsafeBufferPointer { rp in
            src.withUnsafeBufferPointer { sp in
                mb.withUnsafeMutableBufferPointer { mo in
                    ub.withUnsafeMutableBufferPointer { uo in
                        for yy in 0..<H {
                            let sy = Y0 + yy - r.y0
                            let rowIn = sy >= 0 && sy < bh
                            for xx in 0..<W {
                                let o = yy * W + xx
                                let sx = X0 + xx - r.x0
                                var inRoi = false, on = false
                                if rowIn && sx >= 0 && sx < bw {
                                    let i = sy * bw + sx
                                    inRoi = rp[i] != 0
                                    on = sp[i] != 0 && (inRoi || !andRoi)
                                }
                                let bit = UInt8(0x80) >> UInt8(o & 7)
                                if on { mo[o >> 3] |= bit }
                                if !inRoi { uo[o >> 3] |= bit }
                            }
                        }
                    }
                }
            }
        }
        let e = ViewMaskEntry(key: f.key, rect: (X0, Y0, W, H), maskBits: mb, unkBits: ub,
                              hadSupport: restoreS != nil, areaPx: bestArea, touchesROI: touches, unknownPx: unknownPx,
                              supportMasked: supportMasked)
        lap("pack")
        return .entry(e)
    }
}

extension SupportRegion {
    /// 膨胀后的区域在子矩形 [x0, x0+w) × [y0, y0+h) 里的 0/1 图（行宽 w）。与 toMask 同一规则：
    /// 基础区域的一段 [xl, xr]（第 yy 行）使第 yy+d 行的 [xl − hw[d], xr + hw[d]] 置 1（|d| ≤ k，hw 对称）。
    public func rasterize(x0: Int, y0 oy: Int, w: Int, h: Int) -> [UInt8] {
        var out = [UInt8](repeating: 0, count: w * h)
        if nrows == 0 { return out }
        // 每个目标行收集区间，再合并填充
        var spans = [[(Int, Int)]](repeating: [], count: h)
        for rr in 0..<nrows {
            let yy = y0 + rr
            let a = Int(rowstart[rr]), b = Int(rowstart[rr + 1])
            if a == b { continue }
            for d in -k...k {
                let ty = yy + d - oy
                if ty < 0 || ty >= h { continue }
                let hwd = Int(hw[d + k])
                for q in a..<b {
                    let xl = Int(runs[2 * q]) - hwd - x0, xr = Int(runs[2 * q + 1]) + hwd - x0
                    let l = max(0, xl), r = min(w - 1, xr)
                    if l <= r { spans[ty].append((l, r)) }
                }
            }
        }
        out.withUnsafeMutableBufferPointer { o in
            for ty in 0..<h where !spans[ty].isEmpty {
                let s = spans[ty].sorted { $0.0 < $1.0 }
                var cl = s[0].0, cr = s[0].1
                func fill(_ l: Int, _ r: Int) { let base = ty * w; for x in l...r { o[base + x] = 1 } }
                for (l, r) in s.dropFirst() {
                    if l <= cr + 1 { cr = max(cr, r) } else { fill(cl, cr); cl = l; cr = r }
                }
                fill(cl, cr)
            }
        }
        return out
    }
}
