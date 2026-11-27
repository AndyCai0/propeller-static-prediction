import Foundation

// 支撑物圆柱在一帧画面里占的区域（2026-09-25，第二阶段第一批）。
//
// 与 Python 的 propscan/gpu.py support_region（即 tabletop.support_silhouette 的同一计算）逐像素相同：
// 上下两个圆各 48 点投到画面、坐标四舍六入五成双取整、取凸包、在"从画面左上角起、只到多边形右下角"的画布上
// 按 OpenCV 4.11 的 fillConvexPoly（8 连通边线 + 定点扫描线）填充，再按每行存成若干段；膨胀用 (2k+1) 的椭圆结构元，
// 在 GPU 内核里按行段判断（kernels_sampling.metal 的 in_region）。
// OpenCV 的凸包、fillConvexPoly、clipLine、LineIterator、getStructuringElement 在这里照原算法写；
// 与 cv2 的逐像素核对见 notes/workflow_lab/2026-09-25_stage2_resolve/REPORT.md。

public struct SupportCylinder: Equatable {
    public var radiusMM: Double
    public var zTopMM: Double
    public var zBottomMM: Double
    public init(radiusMM: Double, zTopMM: Double, zBottomMM: Double) {
        self.radiusMM = radiusMM; self.zTopMM = zTopMM; self.zBottomMM = zBottomMM
    }
}

/// 一个凸多边形填出的像素（已裁到画面内），按行存成若干段 [xl, xr]；再用半径 k 的椭圆结构元膨胀（hw 是结构元每行的半宽）。
/// pack() 的格式与 gpu.py Region.pack 相同：y0, nrows, xmin, xmax, k, hw[2k+1], rowstart[nrows+1], 各段 (xl, xr)。
public struct SupportRegion: Equatable {
    public var y0: Int
    public var nrows: Int
    public var k: Int
    public var hw: [Int32]
    public var rowstart: [Int32]
    public var runs: [Int32]          // 2 个一组

    public func pack() -> [Int32] {
        var xmin: Int32 = 0, xmax: Int32 = -1
        if !runs.isEmpty {
            xmin = Int32.max; xmax = Int32.min
            for i in stride(from: 0, to: runs.count, by: 2) { xmin = min(xmin, runs[i]); xmax = max(xmax, runs[i + 1]) }
        }
        return [Int32(y0), Int32(nrows), xmin, xmax, Int32(k)] + hw + rowstart + runs
    }

    /// 画成整幅 0/1 图（含膨胀；只供核对）。
    public func toMask(width w: Int, height h: Int) -> [UInt8] {
        var base = [UInt8](repeating: 0, count: w * h)
        for r in 0..<nrows {
            for q in Int(rowstart[r])..<Int(rowstart[r + 1]) {
                let xl = Int(runs[2 * q]), xr = Int(runs[2 * q + 1])
                for x in xl...xr { base[(y0 + r) * w + x] = 1 }
            }
        }
        var out = [UInt8](repeating: 0, count: w * h)
        for y in 0..<h {
            for x in 0..<w {
                var on = false
                for dy in -k...k where !on {
                    let yy = y + dy
                    if yy < 0 || yy >= h { continue }
                    let hwd = Int(hw[dy + k])
                    let lo = max(0, x - hwd), hi = min(w - 1, x + hwd)
                    if lo > hi { continue }
                    for xx in lo...hi where base[yy * w + xx] != 0 { on = true; break }
                }
                if on { out[y * w + x] = 1 }
            }
        }
        return out
    }

    /// cv2.getStructuringElement(MORPH_ELLIPSE, (2k+1, 2k+1)) 每行的半宽：saturate_cast<int>(k·sqrt((k²-dy²)/k²))。
    public static func ellipseHalfWidths(_ k: Int) -> [Int32] {
        let r = k, c = k
        let invR2 = r != 0 ? 1.0 / Double(r * r) : 0
        var out = [Int32]()
        for i in 0..<(2 * k + 1) {
            let dy = i - r
            let dx = (Double(c) * (Double(r * r - dy * dy) * invR2).squareRoot()).rounded(.toNearestOrEven)
            out.append(Int32(dx))
        }
        return out
    }

    /// tabletop.support_silhouette / gpu.support_region 的同一计算。有点 z <= 10 mm（在相机后面或太近）时返回 nil。
    /// Tcw：T_cam_from_world；K：fx, fy, cx, cy；size：逻辑画面尺寸；Twt：T_world_from_table（圆柱轴在桌面坐标系的 z 轴上）。
    public static func compute(Tcw: Mat4, K: [Double], size: (w: Int, h: Int), Twt: Mat4, support: SupportCylinder) -> SupportRegion? {
        let n = 48
        let th = NP.linspace(0, 2 * Double.pi, n, endpoint: false)
        let r = support.radiusMM
        var uv = [(Double, Double)]()
        var zs = [Double]()
        uv.reserveCapacity(2 * n)
        for z in [support.zTopMM, support.zBottomMM] {
            for t in th {
                let p = (r * cos(t), r * sin(t), z)
                let w = Twt.apply(p.0, p.1, p.2)
                let c = Tcw.apply(w.0, w.1, w.2)
                let zc = c.2
                uv.append((K[0] * c.0 / zc + K[2], K[1] * c.1 / zc + K[3]))
                zs.append(zc)
            }
        }
        if zs.contains(where: { $0 <= 10 }) { return nil }
        let ipts = uv.map { (Int($0.0.rounded(.toNearestOrEven)), Int($0.1.rounded(.toNearestOrEven))) }
        let hull = convexHullCV(ipts)
        let kk = min(25, max(3, PY.round(2.0 * K[0] / NP.median(zs))))
        let hw = ellipseHalfWidths(kk)
        var x0 = Int.max, y0 = Int.max, x1 = Int.min, y1 = Int.min
        for p in hull { x0 = min(x0, p.0); y0 = min(y0, p.1); x1 = max(x1, p.0); y1 = max(y1, p.1) }
        let cx0 = max(0, x0), cy0 = max(0, y0), cx1 = min(size.w - 1, x1), cy1 = min(size.h - 1, y1)
        if cx0 > cx1 || cy0 > cy1 {
            return SupportRegion(y0: 0, nrows: 0, k: kk, hw: hw, rowstart: [0], runs: [])
        }
        // 画布从 (0, 0) 起、宽 cx1+1、高 cy1+1（与 Python 相同，fillConvexPoly 的裁剪按这块画布算），只存 [cx0, cx1] × [cy0, cy1]
        var ras = Raster(ox: cx0, oy: cy0, w: cx1 - cx0 + 1, h: cy1 - cy0 + 1)
        fillConvexPolyCV(hull, canvasW: cx1 + 1, canvasH: cy1 + 1, raster: &ras)
        var rowstart: [Int32] = [0]
        var runs = [Int32]()
        for rr in 0..<ras.h {
            var x = 0
            let base = rr * ras.w
            while x < ras.w {
                if ras.data[base + x] != 0 {
                    let s = x
                    while x < ras.w && ras.data[base + x] != 0 { x += 1 }
                    runs.append(Int32(s + cx0)); runs.append(Int32(x - 1 + cx0))
                } else { x += 1 }
            }
            rowstart.append(Int32(runs.count / 2))
        }
        return SupportRegion(y0: cy0, nrows: ras.h, k: kk, hw: hw, rowstart: rowstart, runs: runs)
    }
}

/// 只存一个子矩形的 0/1 画布（逻辑坐标 [ox, ox+w) × [oy, oy+h)）。
struct Raster {
    let ox: Int, oy: Int, w: Int, h: Int
    var data: [UInt8]
    init(ox: Int, oy: Int, w: Int, h: Int) {
        self.ox = ox; self.oy = oy; self.w = w; self.h = h
        data = [UInt8](repeating: 0, count: max(0, w * h))
    }
    @inline(__always) mutating func set(_ x: Int, _ y: Int) {
        let xx = x - ox, yy = y - oy
        if xx >= 0 && yy >= 0 && xx < w && yy < h { data[yy * w + xx] = 1 }
    }
    @inline(__always) mutating func hline(_ y: Int, _ xa: Int, _ xb: Int) {
        if xa > xb { return }
        for x in xa...xb { set(x, y) }
    }
}

// ------------------------------------------------------------------ OpenCV 4.11 的凸包（整数点，clockwise = false）
/// cv2.convexHull(points)（returnPoints，clockwise=False）的顶点：Sklansky 算法，共线点不留。
/// 顶点的集合与环绕方向与 OpenCV 相同（方向影响 fillConvexPoly 里边线裁剪的端点顺序）；起点可能不同，不影响填充。
func convexHullCV(_ pts: [(Int, Int)]) -> [(Int, Int)] {
    // 按 x、再按 y 排序
    let sorted = pts.sorted { $0.0 < $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
    let total = sorted.count
    if total == 0 { return [] }
    if total == 1 { return [sorted[0]] }
    var miny = 0, maxy = 0
    for i in 1..<total {
        let y = sorted[i].1
        if sorted[miny].1 > y { miny = i }
        if sorted[maxy].1 < y { maxy = i }
    }
    if sorted[0] == sorted[total - 1] { return [sorted[0]] }
    func sklansky(_ start: Int, _ end0: Int, _ nsign: Int, _ sign2: Int) -> [Int] {
        let incr = end0 > start ? 1 : -1
        var pprev = start, pcur = pprev + incr, pnext = pcur + incr
        if start == end0 || sorted[start] == sorted[end0] { return [start] }
        var stack = [Int](repeating: 0, count: total + 2)
        var stacksize = 3
        stack[0] = pprev; stack[1] = pcur; stack[2] = pnext
        let end = end0 + incr
        while pnext != end {
            let cury = sorted[pcur].1
            let nexty = sorted[pnext].1
            let by = nexty - cury
            if by.signum() != nsign {
                let ax = sorted[pcur].0 - sorted[pprev].0
                let bx = sorted[pnext].0 - sorted[pcur].0
                let ay = cury - sorted[pprev].1
                let convexity = ay * bx - ax * by
                if convexity.signum() == sign2 && (ax != 0 || ay != 0) {
                    pprev = pcur
                    pcur = pnext
                    pnext += incr
                    stack[stacksize] = pnext
                    stacksize += 1
                } else {
                    if pprev == start {
                        pcur = pnext
                        stack[1] = pcur
                        pnext += incr
                        stack[2] = pnext
                    } else {
                        stack[stacksize - 2] = pnext
                        pcur = pprev
                        pprev = stack[stacksize - 4]
                        stacksize -= 1
                    }
                }
            } else {
                pnext += incr
                stack[stacksize - 1] = pnext
            }
        }
        stacksize -= 1
        return Array(stack[0..<stacksize])
    }
    var out = [(Int, Int)]()
    // 上半（按 OpenCV 的命名；y 向下时是画面的下半）
    var tl = sklansky(0, maxy, -1, 1)
    var tr = sklansky(total - 1, maxy, -1, -1)
    swap(&tl, &tr)                          // clockwise == false
    for i in 0..<max(0, tl.count - 1) { out.append(sorted[tl[i]]) }
    if tr.count > 1 { for i in stride(from: tr.count - 1, to: 0, by: -1) { out.append(sorted[tr[i]]) } }
    let stopIdx = tr.count > 2 ? tr[1] : (tl.count > 2 ? tl[tl.count - 2] : -1)
    // 下半
    var bl = sklansky(0, miny, 1, -1)
    var br = sklansky(total - 1, miny, 1, 1)
    if stopIdx >= 0 {
        let checkIdx = bl.count > 2 ? bl[1] : (bl.count + br.count > 2 ? br[2 - bl.count] : -1)
        if checkIdx == stopIdx || (checkIdx >= 0 && sorted[checkIdx] == sorted[stopIdx]) {
            bl = Array(bl.prefix(2)); br = Array(br.prefix(2))
        }
    }
    for i in 0..<max(0, bl.count - 1) { out.append(sorted[bl[i]]) }
    if br.count > 1 { for i in stride(from: br.count - 1, to: 0, by: -1) { out.append(sorted[br[i]]) } }
    return out
}

// ------------------------------------------------------------------ OpenCV 4.11 的 fillConvexPoly（shift = 0，LINE_8）
private let XY_SHIFT = 16
private let XY_ONE: Int64 = 1 << 16

/// cv::clipLine(Size, Point&, Point&)：把线段裁到 [0, w-1] × [0, h-1]；整段在外面时返回 false。
func clipLineCV(_ w: Int, _ h: Int, _ p1: inout (Int, Int), _ p2: inout (Int, Int)) -> Bool {
    if w <= 0 || h <= 0 { return false }
    let right = Int64(w - 1), bottom = Int64(h - 1)
    var x1 = Int64(p1.0), y1 = Int64(p1.1), x2 = Int64(p2.0), y2 = Int64(p2.1)
    func code(_ x: Int64, _ y: Int64) -> Int {
        (x < 0 ? 1 : 0) + (x > right ? 2 : 0) + (y < 0 ? 4 : 0) + (y > bottom ? 8 : 0)
    }
    var c1 = code(x1, y1), c2 = code(x2, y2)
    if (c1 & c2) == 0 && (c1 | c2) != 0 {
        var a: Int64
        if c1 & 12 != 0 {
            a = c1 < 8 ? 0 : bottom
            x1 += Int64((Double(a - y1) * Double(x2 - x1) / Double(y2 - y1)).rounded(.towardZero))
            y1 = a
            c1 = (x1 < 0 ? 1 : 0) + (x1 > right ? 2 : 0)
        }
        if c2 & 12 != 0 {
            a = c2 < 8 ? 0 : bottom
            x2 += Int64((Double(a - y2) * Double(x2 - x1) / Double(y2 - y1)).rounded(.towardZero))
            y2 = a
            c2 = (x2 < 0 ? 1 : 0) + (x2 > right ? 2 : 0)
        }
        if (c1 & c2) == 0 && (c1 | c2) != 0 {
            if c1 != 0 {
                a = c1 == 1 ? 0 : right
                y1 += Int64((Double(a - x1) * Double(y2 - y1) / Double(x2 - x1)).rounded(.towardZero))
                x1 = a
                c1 = 0
            }
            if c2 != 0 {
                a = c2 == 1 ? 0 : right
                y2 += Int64((Double(a - x2) * Double(y2 - y1) / Double(x2 - x1)).rounded(.towardZero))
                x2 = a
                c2 = 0
            }
        }
    }
    p1 = (Int(x1), Int(y1)); p2 = (Int(x2), Int(y2))
    return (c1 | c2) == 0
}

/// cv::Line（LineIterator，8 连通，leftToRight = true）
func lineCV(_ a: (Int, Int), _ b: (Int, Int), canvasW: Int, canvasH: Int, raster: inout Raster) {
    var p1 = a, p2 = b
    if p1.0 < 0 || p1.0 >= canvasW || p2.0 < 0 || p2.0 >= canvasW || p1.1 < 0 || p1.1 >= canvasH || p2.1 < 0 || p2.1 >= canvasH {
        if !clipLineCV(canvasW, canvasH, &p1, &p2) { return }
    }
    var dx = p2.0 - p1.0
    var dy = p2.1 - p1.1
    if dx < 0 { dx = -dx; dy = -dy; swap(&p1, &p2) }
    var stepX = 1, stepY = 1            // 主方向每步的 x、y 增量（minusStep）与副方向（plusStep）
    if dy < 0 { dy = -dy; stepY = -1 }
    let vert = dy > dx
    if vert { swap(&dx, &dy) }
    // 非竖直：每步 x += 1，err < 0 时 y += stepY；竖直：每步 y += stepY，err < 0 时 x += 1
    var err = dx - (dy + dy)
    let plusDelta = dx + dx, minusDelta = -(dy + dy)
    let count = dx + 1
    var x = p1.0, y = p1.1
    for _ in 0..<count {
        raster.set(x, y)
        let minor = err < 0
        err += minusDelta + (minor ? plusDelta : 0)
        if vert {
            y += stepY
            if minor { x += stepX }
        } else {
            x += stepX
            if minor { y += stepY }
        }
    }
}

/// cv::fillConvexPoly(img, pts, color, LINE_8, shift = 0)：先按 8 连通画各条边，再按 16 位定点逐行填充。
func fillConvexPolyCV(_ v: [(Int, Int)], canvasW: Int, canvasH: Int, raster: inout Raster) {
    let npts = v.count
    if npts == 0 { return }
    var imin = 0
    var xmin = Int64(v[0].0), xmax = xmin, ymin = Int64(v[0].1), ymax = ymin
    var p0 = v[npts - 1]
    for i in 0..<npts {
        let p = v[i]
        if Int64(p.1) < ymin { ymin = Int64(p.1); imin = i }
        ymax = max(ymax, Int64(p.1))
        xmax = max(xmax, Int64(p.0))
        xmin = min(xmin, Int64(p.0))
        lineCV(p0, p, canvasW: canvasW, canvasH: canvasH, raster: &raster)
        p0 = p
    }
    if npts < 3 || xmax < 0 || ymax < 0 || xmin >= Int64(canvasW) || ymin >= Int64(canvasH) { return }
    ymax = min(ymax, Int64(canvasH - 1))
    let delta1 = XY_ONE >> 1, delta2 = XY_ONE >> 1
    var eIdx = [imin, imin], eDi = [1, npts - 1]
    var eX: [Int64] = [-XY_ONE, -XY_ONE], eDx: [Int64] = [0, 0]
    var y = Int(ymin)
    var eYe = [y, y]
    var edges = npts
    repeat {
        for i in 0..<2 where y >= eYe[i] {
            var idx0 = eIdx[i]
            let di = eDi[i]
            var idx = idx0 + di
            if idx >= npts { idx -= npts }
            while true {
                let cont = edges > 0
                edges -= 1
                if !cont { break }
                let ty = v[idx].1
                if ty > y {
                    let xs = Int64(v[idx0].0) << Int64(XY_SHIFT)
                    let xe = Int64(v[idx].0) << Int64(XY_SHIFT)
                    eYe[i] = ty
                    eDx[i] = ((xe - xs) * 2 + Int64(ty - y)) / (2 * Int64(ty - y))
                    eX[i] = xs
                    eIdx[i] = idx
                    break
                }
                idx0 = idx
                idx += di
                if idx >= npts { idx -= npts }
            }
        }
        if edges < 0 { break }
        if y >= 0 {
            var left = 0, right = 1
            if eX[0] > eX[1] { left = 1; right = 0 }
            var xx1 = Int((eX[left] + delta1) >> Int64(XY_SHIFT))
            var xx2 = Int((eX[right] + delta2) >> Int64(XY_SHIFT))
            if xx2 >= 0 && xx1 < canvasW {
                if xx1 < 0 { xx1 = 0 }
                if xx2 >= canvasW { xx2 = canvasW - 1 }
                raster.hline(y, xx1, xx2)
            }
        }
        eX[0] += eDx[0]
        eX[1] += eDx[1]
        y += 1
    } while y <= Int(ymax)
}
