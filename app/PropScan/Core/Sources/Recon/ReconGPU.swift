import Foundation
import Metal

// 重解用的 Metal 取样（2026-09-25，第二阶段第一批）：进程内调用版。
//
// 内核是 kernels_sampling.metal（与 pipeline/tools/gpu/kernels_sampling.metal 内容相同，以本目录这份为准，改了要同步过去；
// Core/Tests/run_resolve_replay.sh 运行前用 cmp 核对两份一致）。
// 宿主这一侧的做法与 Python 用的常驻服务 pipeline/tools/gpu/gpu_server.swift 相同（结构体字节布局、双单精度拆分、
// 线程组大小、三遍建图），只是不经标准输入输出，直接在进程里调用。数值约定见 .metal 开头的说明。
//
// 着色器必须关掉快速数学：运行时编译用 mathMode = .safe、mathFloatingPointFunctions = .precise；
// Xcode 离线编译（App 里 PropScanCore 的 default.metallib）在 project.yml 里设 MTL_MATH_MODE = SAFE、
// MTL_MATH_FP32_FUNCTIONS = PRECISE，即 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise。

public struct ReconGPUError: Error, CustomStringConvertible {
    public let message: String
    public init(_ m: String) { message = m }
    public var description: String { message }
}

/// 一个视角在 GPU 上的数据：rect 里的掩码位图、"不知道"位图（np.packbits 格式，行优先、高位在前）与距离图（float32，rect 大小）。
public final class ReconGPUView {
    public let id: Int
    public let X0: Int, Y0: Int, W: Int, H: Int       // rect：逻辑坐标 [X0, X0+W) × [Y0, Y0+H)
    public internal(set) var w = 0, h = 0              // 逻辑数组尺寸（左上角对齐时 X0+W、Y0+H）
    var K = [Double](repeating: 0, count: 4)
    var T = [Double](repeating: 0, count: 16)
    let mask: MTLBuffer
    let unk: MTLBuffer
    let sdf: MTLBuffer
    public internal(set) var built = false
    public internal(set) var area = 0
    public let revision: Int                           // 上传的是缓存条目的第几版（ReconViewInput.revision）

    init(device: MTLDevice, id: Int, rect: (Int, Int, Int, Int), maskBits: UnsafeRawBufferPointer, unkBits: UnsafeRawBufferPointer, revision: Int = 0) throws {
        self.id = id
        self.revision = revision
        (X0, Y0, W, H) = rect
        let nb = (W * H + 7) / 8
        guard maskBits.count == nb, unkBits.count == nb else {
            throw ReconGPUError("视角 \(id) 的位图长度 \(maskBits.count)/\(unkBits.count)，应为 \(nb)")
        }
        guard let m = device.makeBuffer(length: max(nb, 16), options: .storageModeShared),
              let u = device.makeBuffer(length: max(nb, 16), options: .storageModeShared),
              let s = device.makeBuffer(length: max(W * H * 4, 16), options: .storageModeShared) else {
            throw ReconGPUError("显存不够：视角 \(id)")
        }
        memcpy(m.contents(), maskBits.baseAddress!, nb)
        memcpy(u.contents(), unkBits.baseAddress!, nb)
        mask = m; unk = u; sdf = s
    }

    /// 逻辑坐标 (x, y) 处距离图的值；rect 以外为 NaN（与 Python GpuSdf.__getitem__ / lookup 相同）。
    @inline(__always) public func value(x: Int, y: Int) -> Float {
        if x < X0 || y < Y0 || x >= X0 + W || y >= Y0 + H { return .nan }
        return sdf.contents().assumingMemoryBound(to: Float.self)[(y - Y0) * W + (x - X0)]
    }

    /// rect 里的距离图（W*H 个 float32，行优先），只读。
    public var sdfPointer: UnsafePointer<Float> { UnsafePointer(sdf.contents().assumingMemoryBound(to: Float.self)) }
    public var sdfBytes: Int { W * H * 4 }
}

/// 建距离图时一个视角的参数：逻辑尺寸、内参、位姿，要切掉（当作不是物体）的区域与要置 NaN 的区域。
public struct ReconBuildItem {
    public var view: ReconGPUView
    public var size: (w: Int, h: Int)
    public var K: [Double]          // fx, fy, cx, cy
    public var T: [Double]          // T_cam_from_world，4×4 行优先
    public var cut: SupportRegion?
    public var nan: SupportRegion?
    public init(view: ReconGPUView, size: (w: Int, h: Int), K: [Double], T: [Double], cut: SupportRegion?, nan: SupportRegion?) {
        self.view = view; self.size = size; self.K = K; self.T = T; self.cut = cut; self.nan = nan
    }
}

/// 各操作的累计用时（毫秒）与次数，供报告分项。
public struct ReconGPUStats {
    public var calls = [String: Int]()
    public var gpuMs = [String: Double]()
    public var hostMs = [String: Double]()
    mutating func add(_ op: String, gpu: Double, host: Double) {
        calls[op, default: 0] += 1
        gpuMs[op, default: 0] += gpu
        hostMs[op, default: 0] += host
    }
}

/// 不是线程安全的：同一个 ReconGPU 与它的视角只在一个串行队列上用（边拍边算时放在重建专用的队列上，不放在收帧的 workQueue）。
public final class ReconGPU {
    public enum LibrarySource {
        case bundle                 // PropScanCore.framework 里 Xcode 编好的 default.metallib
        case source(String)         // 运行时编译着色器源码（与 gpu_server 相同的编译选项）
        case metallib(URL)          // 离线编好的 .metallib（xcrun metal -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise）
    }

    public let device: MTLDevice
    let queue: MTLCommandQueue
    let psoCarve, psoSample, psoPrep, psoChamfer, psoFinish, psoNan: MTLComputePipelineState
    /// 倒角距离每个线程组的线程数（流水线允许的最大值，不超过 1024，按 32 取整）；rect 宽不能超过它的 8 倍
    public let chamferThreads: Int
    public let libraryCompileSeconds: Double
    public private(set) var stats = ReconGPUStats()
    public private(set) var peakAllocatedBytes = 0

    public init(library src: LibrarySource = .bundle, device dev: MTLDevice? = nil) throws {
        guard let d = dev ?? MTLCreateSystemDefaultDevice() else { throw ReconGPUError("没有可用的 Metal 设备") }
        device = d
        guard let q = d.makeCommandQueue() else { throw ReconGPUError("建不了命令队列") }
        queue = q
        let t0 = DispatchTime.now().uptimeNanoseconds
        let lib: MTLLibrary
        switch src {
        case .bundle:
            lib = try d.makeDefaultLibrary(bundle: Bundle(for: ReconGPU.self))
        case .source(let text):
            let opts = MTLCompileOptions()
            opts.mathMode = .safe
            opts.mathFloatingPointFunctions = .precise
            lib = try d.makeLibrary(source: text, options: opts)
        case .metallib(let url):
            lib = try d.makeLibrary(URL: url)
        }
        libraryCompileSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        func pso(_ name: String) throws -> MTLComputePipelineState {
            guard let f = lib.makeFunction(name: name) else { throw ReconGPUError("着色器库里没有内核 \(name)") }
            return try d.makeComputePipelineState(function: f)
        }
        psoCarve = try pso("carve_kth")
        psoSample = try pso("sample_views")
        psoPrep = try pso("prep_mask")
        psoChamfer = try pso("chamfer5")
        psoFinish = try pso("finish_sdf")
        psoNan = try pso("nan_region")
        let m = min(1024, psoChamfer.maxTotalThreadsPerThreadgroup)
        chamferThreads = max(32, (m / 32) * 32)
    }

    public func resetStats() { stats = ReconGPUStats(); peakAllocatedBytes = device.currentAllocatedSize }

    func notePeak() { peakAllocatedBytes = max(peakAllocatedBytes, device.currentAllocatedSize) }

    /// 上传一个视角的位图。rect 与位图来自缓存条目（entry_from_view）。
    public func makeView(id: Int, rect: (Int, Int, Int, Int), maskBits: UnsafeRawBufferPointer, unkBits: UnsafeRawBufferPointer,
                         revision: Int = 0) throws -> ReconGPUView {
        let v = try ReconGPUView(device: device, id: id, rect: rect, maskBits: maskBits, unkBits: unkBits, revision: revision)
        notePeak()
        return v
    }

    /// 编码、提交并等一个命令缓冲做完。
    /// 自动释放池：命令缓冲与 Metal 内部的延后释放都挂在调用线程当前的自动释放池上，会留住这次用到的缓冲（取样与雕刻的输出、
    /// 点坐标）。命令行程序的主线程与没设 autoreleaseFrequency 的后台队列不会自己清池，实测每次雕刻、取样留下几十 MB。
    /// 所以这里与 build / nanRegions / carve / sample 各包一层 autoreleasepool，调用返回时就释放。
    private func run(_ op: String, _ enc: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
        try autoreleasepool {
            guard let cb = queue.makeCommandBuffer(), let e = cb.makeComputeCommandEncoder() else { throw ReconGPUError("建不了命令缓冲") }
            try enc(e)
            e.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            if let err = cb.error { throw ReconGPUError("GPU 执行出错（\(op)）：\(err)") }
            return (cb.gpuEndTime - cb.gpuStartTime) * 1000.0
        }
    }

    // 双单精度拆分：hi = Float(x)，lo = Float(x - Double(hi))
    @inline(__always) static func splitDF(_ x: Double) -> (Float, Float) {
        let hi = Float(x)
        return (hi, Float(x - Double(hi)))
    }

    // SampleView：168 字节，布局见 kernels_sampling.metal
    static let sampleViewStride = 168
    static func writeSampleView(_ base: UnsafeMutableRawPointer, _ v: ReconGPUView, _ Tpre: [Double]) {
        base.storeBytes(of: v.sdf.gpuAddress, toByteOffset: 0, as: UInt64.self)
        let iv: [Int32] = [Int32(v.w), Int32(v.h), Int32(v.X0), Int32(v.Y0), Int32(v.W), Int32(v.H), 0, 0]
        for (i, x) in iv.enumerated() { base.storeBytes(of: x, toByteOffset: 8 + 4 * i, as: Int32.self) }
        // M = T_v · Tpre 的前三行（与 gpu_server 相同的求和顺序）
        for r in 0..<3 {
            for c in 0..<4 {
                var s = 0.0
                for k in 0..<4 { s += v.T[r * 4 + k] * Tpre[k * 4 + c] }
                let (hi, lo) = splitDF(s)
                base.storeBytes(of: hi, toByteOffset: 40 + 8 * (r * 4 + c), as: Float.self)
                base.storeBytes(of: lo, toByteOffset: 44 + 8 * (r * 4 + c), as: Float.self)
            }
        }
        for i in 0..<4 {
            let (hi, lo) = splitDF(v.K[i])
            base.storeBytes(of: hi, toByteOffset: 136 + 8 * i, as: Float.self)
            base.storeBytes(of: lo, toByteOffset: 140 + 8 * i, as: Float.self)
        }
    }

    // BuildItem：72 字节
    static let buildItemStride = 72
    static func writeBuildItem(_ base: UnsafeMutableRawPointer, _ v: ReconGPUView, m8: MTLBuffer?, area: MTLBuffer?, cut: Int, nanr: Int) {
        base.storeBytes(of: v.mask.gpuAddress, toByteOffset: 0, as: UInt64.self)
        base.storeBytes(of: v.unk.gpuAddress, toByteOffset: 8, as: UInt64.self)
        base.storeBytes(of: m8?.gpuAddress ?? 0, toByteOffset: 16, as: UInt64.self)
        base.storeBytes(of: v.sdf.gpuAddress, toByteOffset: 24, as: UInt64.self)
        base.storeBytes(of: area?.gpuAddress ?? 0, toByteOffset: 32, as: UInt64.self)
        let iv: [Int32] = [Int32(v.W), Int32(v.H), Int32(v.X0), Int32(v.Y0), Int32(v.w), Int32(v.h), Int32(cut), Int32(nanr)]
        for (i, x) in iv.enumerated() { base.storeBytes(of: x, toByteOffset: 40 + 4 * i, as: Int32.self) }
    }

    func dfBuffer(_ xs: UnsafeBufferPointer<Double>) -> MTLBuffer {
        let n = max(2 * xs.count, 2)
        let b = device.makeBuffer(length: n * 4, options: .storageModeShared)!
        let p = b.contents().assumingMemoryBound(to: Float.self)
        p[0] = 0; p[1] = 0
        for i in 0..<xs.count { let (h, l) = ReconGPU.splitDF(xs[i]); p[2 * i] = h; p[2 * i + 1] = l }
        return b
    }

    func dfBuffer(_ xs: [Double]) -> MTLBuffer { xs.withUnsafeBufferPointer { dfBuffer($0) } }

    func specBuffer(_ regions: [[Int32]]) -> MTLBuffer {
        let n = regions.reduce(0) { $0 + $1.count }
        let b = device.makeBuffer(length: max(4 * n, 16), options: .storageModeShared)!
        var o = 0
        let p = b.contents().assumingMemoryBound(to: Int32.self)
        for r in regions { for x in r { p[o] = x; o += 1 } }
        return b
    }

    // ------------------------------------------------------------------ 建距离图（gpu_server 的 build）
    /// 一次重建这些视角的距离图：位图解包、切掉 cut 区域、两遍倒角距离、转成带符号距离并把"不知道"与 nan 区域置 NaN。
    /// 返回各视角掩码像素数（切掉 cut 区域之后）。
    @discardableResult
    public func build(_ items: [ReconBuildItem]) throws -> [Int] { try autoreleasepool { try buildBody(items) } }

    private func buildBody(_ items: [ReconBuildItem]) throws -> [Int] {
        if items.isEmpty { return [] }
        let t0 = DispatchTime.now().uptimeNanoseconds
        var packs = [[Int32]]()
        var offs = 0
        guard let itemBuf = device.makeBuffer(length: ReconGPU.buildItemStride * items.count, options: .storageModeShared) else {
            throw ReconGPUError("显存不够")
        }
        var m8s = [MTLBuffer]()
        var areas = [MTLBuffer]()
        for (n, it) in items.enumerated() {
            let v = it.view
            (v.w, v.h) = (it.size.w, it.size.h)
            v.K = it.K
            v.T = it.T
            if v.W > chamferThreads * 8 { throw ReconGPUError("rect 宽 \(v.W) 超过 \(chamferThreads * 8)") }
            var cut = -1, nanr = -1
            if let r = it.cut { let p = r.pack(); cut = offs; packs.append(p); offs += p.count }
            if let r = it.nan { let p = r.pack(); nanr = offs; packs.append(p); offs += p.count }
            guard let m8 = device.makeBuffer(length: max(v.W * v.H, 16), options: .storageModePrivate),
                  let ar = device.makeBuffer(length: 16, options: .storageModeShared) else { throw ReconGPUError("显存不够") }
            memset(ar.contents(), 0, 16)
            ReconGPU.writeBuildItem(itemBuf.contents() + ReconGPU.buildItemStride * n, v, m8: m8, area: ar, cut: cut, nanr: nanr)
            m8s.append(m8); areas.append(ar)
        }
        let spec = specBuffer(packs)
        notePeak()
        func useAll(_ e: MTLComputeCommandEncoder) {
            for (n, it) in items.enumerated() {
                e.useResource(it.view.mask, usage: .read)
                e.useResource(it.view.unk, usage: .read)
                e.useResource(it.view.sdf, usage: [.read, .write])
                e.useResource(m8s[n], usage: [.read, .write])
                e.useResource(areas[n], usage: [.read, .write])
            }
        }
        let tg2 = MTLSize(width: 32, height: 8, depth: 1)
        let msPrep = try run("build") { e in
            useAll(e)
            e.setComputePipelineState(psoPrep)
            e.setBuffer(itemBuf, offset: 0, index: 0)
            e.setBuffer(spec, offset: 0, index: 1)
            for (n, it) in items.enumerated() {
                var idx = UInt32(n)
                e.setBytes(&idx, length: 4, index: 2)
                e.dispatchThreads(MTLSize(width: it.view.W, height: it.view.H, depth: 1), threadsPerThreadgroup: tg2)
            }
        }
        let msChamfer = try run("build") { e in
            useAll(e)
            e.setComputePipelineState(psoChamfer)
            e.setBuffer(itemBuf, offset: 0, index: 0)
            e.dispatchThreadgroups(MTLSize(width: items.count, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: chamferThreads, height: 1, depth: 1))
        }
        let msFinish = try run("build") { e in
            useAll(e)
            e.setComputePipelineState(psoFinish)
            e.setBuffer(itemBuf, offset: 0, index: 0)
            e.setBuffer(spec, offset: 0, index: 1)
            for (n, it) in items.enumerated() {
                var idx = UInt32(n)
                e.setBytes(&idx, length: 4, index: 2)
                e.dispatchThreads(MTLSize(width: it.view.W, height: it.view.H, depth: 1), threadsPerThreadgroup: tg2)
            }
        }
        var out = [Int]()
        for (n, it) in items.enumerated() {
            it.view.area = Int(areas[n].contents().load(as: UInt32.self))
            it.view.built = true
            out.append(it.view.area)
        }
        let host = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
        stats.add("build", gpu: msPrep + msChamfer + msFinish, host: host)
        stats.add("build:prep", gpu: msPrep, host: 0)
        stats.add("build:chamfer", gpu: msChamfer, host: 0)
        stats.add("build:finish", gpu: msFinish, host: 0)
        return out
    }

    // ------------------------------------------------------------------ 已有距离图里一块区域置 NaN（apply_support_mask）
    public func nanRegions(_ items: [(ReconGPUView, SupportRegion)]) throws { try autoreleasepool { try nanBody(items) } }

    private func nanBody(_ items: [(ReconGPUView, SupportRegion)]) throws {
        if items.isEmpty { return }
        let t0 = DispatchTime.now().uptimeNanoseconds
        guard let itemBuf = device.makeBuffer(length: ReconGPU.buildItemStride * items.count, options: .storageModeShared) else {
            throw ReconGPUError("显存不够")
        }
        var packs = [[Int32]]()
        var offs = 0
        for (n, (v, reg)) in items.enumerated() {
            if !v.built { throw ReconGPUError("视角 \(v.id) 的距离图还没建") }
            let p = reg.pack()
            ReconGPU.writeBuildItem(itemBuf.contents() + ReconGPU.buildItemStride * n, v, m8: nil, area: nil, cut: -1, nanr: offs)
            packs.append(p); offs += p.count
        }
        let spec = specBuffer(packs)
        let ms = try run("nan") { e in
            for (v, _) in items { e.useResource(v.sdf, usage: [.read, .write]) }
            e.setComputePipelineState(psoNan)
            e.setBuffer(itemBuf, offset: 0, index: 0)
            e.setBuffer(spec, offset: 0, index: 1)
            for (n, (v, _)) in items.enumerated() {
                var idx = UInt32(n)
                e.setBytes(&idx, length: 4, index: 2)
                e.dispatchThreads(MTLSize(width: v.W, height: v.H, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
            }
        }
        stats.add("nan", gpu: ms, host: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
    }

    func sampleViewsBuffer(_ views: [ReconGPUView], _ Tpre: [Double]) -> MTLBuffer {
        let b = device.makeBuffer(length: max(ReconGPU.sampleViewStride * views.count, 16), options: .storageModeShared)!
        for (n, v) in views.enumerated() { ReconGPU.writeSampleView(b.contents() + ReconGPU.sampleViewStride * n, v, Tpre) }
        return b
    }

    public static let identity4: [Double] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

    /// 截面雕刻 / 粗外形：每点在所有视角里第 k 小（从 0 数）的取样值与看到的视角数。
    /// 网格方式：点 (xs[ix], ys[iy], zs[iz]) 经 Tpre 变到各视角的世界坐标，输出下标 (iz*nx + ix)*ny + iy；
    /// 看到的视角不超过 k 个时第 k 小为 +inf（与 gpu_server 的 carve 相同）。
    public func carveGrid(_ views: [ReconGPUView], k: Int, em: Int, Tpre: [Double], xs: [Double], ys: [Double], zs: [Double]) throws -> (kth: [Float], seen: [Int32]) {
        try carve(views, k: k, em: em, Tpre: Tpre, grid: (xs, ys, zs), points: nil)
    }

    public func carvePoints(_ views: [ReconGPUView], k: Int, em: Int, points: [Double]) throws -> (kth: [Float], seen: [Int32]) {
        try carve(views, k: k, em: em, Tpre: ReconGPU.identity4, grid: nil, points: points)
    }

    private func carve(_ views: [ReconGPUView], k: Int, em: Int, Tpre: [Double], grid: ([Double], [Double], [Double])?, points: [Double]?) throws -> (kth: [Float], seen: [Int32]) {
        try autoreleasepool { try carveBody(views, k: k, em: em, Tpre: Tpre, grid: grid, points: points) }
    }

    private func carveBody(_ views: [ReconGPUView], k: Int, em: Int, Tpre: [Double], grid: ([Double], [Double], [Double])?, points: [Double]?) throws -> (kth: [Float], seen: [Int32]) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        if k < 0 || k >= 64 { throw ReconGPUError("k = \(k) 超出 0..63") }
        if k >= views.count { throw ReconGPUError("k = \(k) 不小于视角数 \(views.count)") }
        for v in views where !v.built { throw ReconGPUError("视角 \(v.id) 的距离图还没建") }
        var mode: UInt32 = 0
        var nx = 0, ny = 0, nz = 0, n = 0
        let bx, by, bz, bp: MTLBuffer
        if let (xs, ys, zs) = grid {
            (nx, ny, nz) = (xs.count, ys.count, zs.count)
            n = nx * ny * nz
            bx = dfBuffer(xs); by = dfBuffer(ys); bz = dfBuffer(zs); bp = dfBuffer([0])
        } else if let pts = points {
            mode = 1
            n = pts.count / 3
            bp = dfBuffer(pts); bx = dfBuffer([0]); by = bx; bz = bx
        } else { throw ReconGPUError("carve 缺网格或点") }
        let vb = sampleViewsBuffer(views, Tpre)
        guard let ok = device.makeBuffer(length: max(4 * n, 16), options: .storageModeShared),
              let os = device.makeBuffer(length: max(4 * n, 16), options: .storageModeShared) else { throw ReconGPUError("显存不够") }
        notePeak()
        var args: [UInt32] = [UInt32(n), UInt32(nx), UInt32(ny), UInt32(nz), UInt32(views.count), UInt32(k), UInt32(bitPattern: Int32(em)), mode]
        let ms = try run("carve") { e in
            for v in views { e.useResource(v.sdf, usage: .read) }
            e.setComputePipelineState(psoCarve)
            e.setBytes(&args, length: 32, index: 0)
            e.setBuffer(vb, offset: 0, index: 1)
            e.setBuffer(bx, offset: 0, index: 2)
            e.setBuffer(by, offset: 0, index: 3)
            e.setBuffer(bz, offset: 0, index: 4)
            e.setBuffer(bp, offset: 0, index: 5)
            e.setBuffer(ok, offset: 0, index: 6)
            e.setBuffer(os, offset: 0, index: 7)
            if n > 0 { e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)) }
        }
        let kth = Array(UnsafeBufferPointer(start: ok.contents().assumingMemoryBound(to: Float.self), count: n))
        let seen = Array(UnsafeBufferPointer(start: os.contents().assumingMemoryBound(to: Int32.self), count: n))
        stats.add("carve", gpu: ms, host: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
        return (kth, seen)
    }

    /// 逐视角取样：板系点 pts（N×3，行优先）在各视角的带符号距离（看不到为 NaN）与每像素的物方尺寸（mm/像素）。
    /// 返回两个 [V*N] 数组，下标 vi*N + i（与 gpu_server 的 sample 相同）。
    public func sample(_ views: [ReconGPUView], points pts: [Double], em: Int = 3) throws -> (val: [Float], mm: [Float]) {
        try autoreleasepool { try sampleBody(views, points: pts, em: em) }
    }

    private func sampleBody(_ views: [ReconGPUView], points pts: [Double], em: Int) throws -> (val: [Float], mm: [Float]) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        for v in views where !v.built { throw ReconGPUError("视角 \(v.id) 的距离图还没建") }
        let n = pts.count / 3
        let V = views.count
        let bp = dfBuffer(pts)
        let vb = sampleViewsBuffer(views, ReconGPU.identity4)
        guard let ov = device.makeBuffer(length: max(4 * n * V, 16), options: .storageModeShared),
              let om = device.makeBuffer(length: max(4 * n * V, 16), options: .storageModeShared) else { throw ReconGPUError("显存不够") }
        notePeak()
        var args: [UInt32] = [UInt32(n), UInt32(V), UInt32(bitPattern: Int32(em)), 0]
        let ms = try run("sample") { e in
            for v in views { e.useResource(v.sdf, usage: .read) }
            e.setComputePipelineState(psoSample)
            e.setBytes(&args, length: 16, index: 0)
            e.setBuffer(vb, offset: 0, index: 1)
            e.setBuffer(bp, offset: 0, index: 2)
            e.setBuffer(ov, offset: 0, index: 3)
            e.setBuffer(om, offset: 0, index: 4)
            if n > 0 && V > 0 {
                e.dispatchThreads(MTLSize(width: n, height: V, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }
        let val = Array(UnsafeBufferPointer(start: ov.contents().assumingMemoryBound(to: Float.self), count: n * V))
        let mm = Array(UnsafeBufferPointer(start: om.contents().assumingMemoryBound(to: Float.self), count: n * V))
        stats.add("sample", gpu: ms, host: Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6)
        return (val, mm)
    }
}
