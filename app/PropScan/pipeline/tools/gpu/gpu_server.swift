import Foundation
import Metal

// PropScan 桌面板模式重解的 GPU 常驻服务（2026-09-24，试验）。由 propscan/gpu.py 启动并通过标准输入 / 输出通信。
//
// 用法：gpu_server <kernels_sampling.metal 的路径>
// 着色器源码运行时读入、用 makeLibrary(source:) 编译（关掉快速数学），以后可直接放进 Xcode 工程。
//
// 消息格式（两个方向相同）：4 字节小端 uint32 = 头部长度；头部是 UTF-8 JSON；随后是 nbytes 字节的数据区。
// 头部的 "blobs": {名字: [偏移, 长度]} 指明数据区里各段二进制（小端 float64 / float32 / int32 / 字节）。
// 回复头部含 "ok"，出错时 "error"；另有 "server_ms"（服务端处理用时）、"gpu_ms"（GPU 命令缓冲的执行时间）。
//
// 视角在服务端按 vid 存：rect 里的掩码位图、"不知道"位图（np.packbits，行优先，高位在前）、距离图（float32，rect 大小）。
// 操作：hello、put（上传位图）、build（按给定的 K、T、逻辑尺寸、切掉 / 置 NaN 的区域重建距离图，一次多个视角）、
// nan（已有距离图里一块区域置 NaN）、carve（第 k 小与看到的视角数）、sample（逐视角取样）、lookup、get、remove、clear、stats、quit。

// ------------------------------------------------------------------ 输入输出
func readFully(_ ptr: UnsafeMutableRawPointer, _ n: Int) -> Bool {
    var got = 0
    while got < n {
        let r = read(0, ptr + got, n - got)
        if r <= 0 { return false }
        got += r
    }
    return true
}

func writeFully(_ ptr: UnsafeRawPointer, _ n: Int) {
    var off = 0
    while off < n {
        let r = write(1, ptr + off, n - off)
        if r <= 0 { exit(1) }
        off += r
    }
}

struct OutBlob { let name: String; let ptr: UnsafeRawPointer; let count: Int }

func send(_ header0: [String: Any], _ blobs: [OutBlob]) {
    var header = header0
    var table = [String: [Int]]()
    var off = 0
    for b in blobs { table[b.name] = [off, b.count]; off += b.count }
    header["blobs"] = table
    header["nbytes"] = off
    let h = try! JSONSerialization.data(withJSONObject: header, options: [])
    var len = UInt32(h.count).littleEndian
    writeFully(&len, 4)
    h.withUnsafeBytes { writeFully($0.baseAddress!, h.count) }
    for b in blobs where b.count > 0 { writeFully(b.ptr, b.count) }
}

struct Request {
    let header: [String: Any]
    let payload: UnsafeMutableRawPointer
    let blobs: [String: (Int, Int)]
    func blob(_ name: String) -> (UnsafeRawPointer, Int)? {
        guard let (o, n) = blobs[name] else { return nil }
        return (UnsafeRawPointer(payload + o), n)
    }
    func doubles(_ name: String) -> [Double]? {
        guard let (p, n) = blob(name) else { return nil }
        return Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: Double.self), count: n / 8))
    }
    func ints32(_ name: String) -> [Int32]? {
        guard let (p, n) = blob(name) else { return nil }
        return Array(UnsafeBufferPointer(start: p.assumingMemoryBound(to: Int32.self), count: n / 4))
    }
}

func readRequest() -> Request? {
    var len: UInt32 = 0
    if !readFully(&len, 4) { return nil }
    let hlen = Int(UInt32(littleEndian: len))
    let hbuf = UnsafeMutableRawPointer.allocate(byteCount: max(hlen, 1), alignment: 8)
    defer { hbuf.deallocate() }
    if !readFully(hbuf, hlen) { return nil }
    let hdata = Data(bytes: hbuf, count: hlen)
    guard let header = (try? JSONSerialization.jsonObject(with: hdata, options: [])) as? [String: Any] else { return nil }
    let nbytes = (header["nbytes"] as? NSNumber)?.intValue ?? 0
    let payload = UnsafeMutableRawPointer.allocate(byteCount: max(nbytes, 8), alignment: 16)
    if nbytes > 0 && !readFully(payload, nbytes) { return nil }
    var blobs = [String: (Int, Int)]()
    if let t = header["blobs"] as? [String: Any] {
        for (k, v) in t {
            if let a = v as? [NSNumber], a.count == 2 { blobs[k] = (a[0].intValue, a[1].intValue) }
        }
    }
    return Request(header: header, payload: payload, blobs: blobs)
}

func num(_ v: Any?) -> Int? { (v as? NSNumber)?.intValue }
func ints(_ v: Any?) -> [Int]? { (v as? [NSNumber])?.map { $0.intValue } }

struct ServerError: Error { let msg: String }

// ------------------------------------------------------------------ Metal
guard CommandLine.arguments.count >= 2 else {
    FileHandle.standardError.write("用法：gpu_server <kernels_sampling.metal>\n".data(using: .utf8)!)
    exit(2)
}
let metalPath = CommandLine.arguments[1]
let dev: MTLDevice = {
    guard let d = MTLCreateSystemDefaultDevice() else {
        FileHandle.standardError.write("没有可用的 Metal 设备\n".data(using: .utf8)!)
        exit(3)
    }
    return d
}()
let queue: MTLCommandQueue = dev.makeCommandQueue()!
let tCompile0 = Date()
let lib: MTLLibrary
do {
    let src = try String(contentsOfFile: metalPath, encoding: .utf8)
    let opts = MTLCompileOptions()
    if #available(macOS 15.0, iOS 18.0, *) {
        opts.mathMode = .safe
        opts.mathFloatingPointFunctions = .precise
    } else {
        opts.fastMathEnabled = false
    }
    lib = try dev.makeLibrary(source: src, options: opts)
} catch {
    FileHandle.standardError.write("着色器编译失败：\(error)\n".data(using: .utf8)!)
    exit(4)
}
let compileSec = Date().timeIntervalSince(tCompile0)

func pipeline(_ name: String) -> MTLComputePipelineState {
    guard let f = lib.makeFunction(name: name) else { fatalError("没有内核 \(name)") }
    return try! dev.makeComputePipelineState(function: f)
}
let psoCarve = pipeline("carve_kth")
let psoSample = pipeline("sample_views")
let psoPrep = pipeline("prep_mask")
let psoChamfer = pipeline("chamfer5")
let psoFinish = pipeline("finish_sdf")
let psoNan = pipeline("nan_region")
// 倒角距离每个线程组的线程数：默认取流水线允许的最大值（不超过 1024）；环境变量 PROPSCAN_GPU_CHAMFER_TPT 可改小（只供试验）
let chamferTPT: Int = {
    var m = min(1024, psoChamfer.maxTotalThreadsPerThreadgroup)
    if let e = ProcessInfo.processInfo.environment["PROPSCAN_GPU_CHAMFER_TPT"], let v = Int(e), v >= 32 { m = min(m, v) }
    return max(32, (m / 32) * 32)
}()

final class ViewRec {
    let vid: Int
    var X0 = 0, Y0 = 0, W = 0, H = 0
    var w = 0, h = 0
    var K = [Double](repeating: 0, count: 4)
    var T = [Double](repeating: 0, count: 16)
    var mask: MTLBuffer
    var unk: MTLBuffer
    var sdf: MTLBuffer
    var built = false
    var area = 0
    init(vid: Int, rect: [Int]) throws {
        self.vid = vid
        (X0, Y0, W, H) = (rect[0], rect[1], rect[2], rect[3])
        let nb = (W * H + 7) / 8
        guard let m = dev.makeBuffer(length: max(nb, 16), options: .storageModeShared),
              let u = dev.makeBuffer(length: max(nb, 16), options: .storageModeShared),
              let s = dev.makeBuffer(length: max(W * H * 4, 16), options: .storageModeShared) else {
            throw ServerError(msg: "显存不够：vid \(vid)")
        }
        mask = m; unk = u; sdf = s
    }
}

var views = [Int: ViewRec]()
var peakAllocated = 0
var totals = [String: Double]()        // 各操作累计：服务端用时与 GPU 用时（ms）
var counts = [String: Int]()

func notePeak() { peakAllocated = max(peakAllocated, dev.currentAllocatedSize) }

func gpuMs(_ cb: MTLCommandBuffer) -> Double { (cb.gpuEndTime - cb.gpuStartTime) * 1000.0 }

func run(_ enc: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
    guard let cb = queue.makeCommandBuffer(), let e = cb.makeComputeCommandEncoder() else { throw ServerError(msg: "建不了命令缓冲") }
    try enc(e)
    e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error { throw ServerError(msg: "GPU 执行出错：\(err)") }
    return gpuMs(cb)
}

// 双单精度拆分
@inline(__always) func splitDF(_ x: Double) -> (Float, Float) {
    let hi = Float(x)
    return (hi, Float(x - Double(hi)))
}

// SampleView：168 字节，布局见 kernels_sampling.metal
let sampleViewStride = 168
func writeSampleView(_ base: UnsafeMutableRawPointer, _ v: ViewRec, _ Tpre: [Double]) {
    base.storeBytes(of: v.sdf.gpuAddress, toByteOffset: 0, as: UInt64.self)
    let iv: [Int32] = [Int32(v.w), Int32(v.h), Int32(v.X0), Int32(v.Y0), Int32(v.W), Int32(v.H), 0, 0]
    for (i, x) in iv.enumerated() { base.storeBytes(of: x, toByteOffset: 8 + 4 * i, as: Int32.self) }
    // M = T_v · Tpre 的前三行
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
let buildItemStride = 72
func writeBuildItem(_ base: UnsafeMutableRawPointer, _ v: ViewRec, m8: MTLBuffer?, area: MTLBuffer?, cut: Int, nanr: Int) {
    base.storeBytes(of: v.mask.gpuAddress, toByteOffset: 0, as: UInt64.self)
    base.storeBytes(of: v.unk.gpuAddress, toByteOffset: 8, as: UInt64.self)
    base.storeBytes(of: m8?.gpuAddress ?? 0, toByteOffset: 16, as: UInt64.self)
    base.storeBytes(of: v.sdf.gpuAddress, toByteOffset: 24, as: UInt64.self)
    base.storeBytes(of: area?.gpuAddress ?? 0, toByteOffset: 32, as: UInt64.self)
    let iv: [Int32] = [Int32(v.W), Int32(v.H), Int32(v.X0), Int32(v.Y0), Int32(v.w), Int32(v.h), Int32(cut), Int32(nanr)]
    for (i, x) in iv.enumerated() { base.storeBytes(of: x, toByteOffset: 40 + 4 * i, as: Int32.self) }
}

func dfBuffer(_ xs: [Double]) -> MTLBuffer {
    var a = [Float](repeating: 0, count: max(2 * xs.count, 2))
    for (i, x) in xs.enumerated() { let (h, l) = splitDF(x); a[2 * i] = h; a[2 * i + 1] = l }
    return dev.makeBuffer(bytes: a, length: a.count * 4, options: .storageModeShared)!
}

func view(_ vid: Int) throws -> ViewRec {
    guard let v = views[vid] else { throw ServerError(msg: "没有视角 \(vid)") }
    return v
}

func builtViews(_ vids: [Int]) throws -> [ViewRec] {
    return try vids.map { vid in
        let v = try view(vid)
        if !v.built { throw ServerError(msg: "视角 \(vid) 的距离图还没建") }
        return v
    }
}

func specBuffer(_ req: Request) -> MTLBuffer {
    if let (p, n) = req.blob("spec"), n > 0 { return dev.makeBuffer(bytes: p, length: n, options: .storageModeShared)! }
    return dev.makeBuffer(length: 16, options: .storageModeShared)!
}

// ------------------------------------------------------------------ 各操作
func opPut(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let vid = num(req.header["vid"]), let rect = ints(req.header["rect"]), rect.count == 4 else { throw ServerError(msg: "put 缺 vid 或 rect") }
    guard let (mp, mn) = req.blob("mask"), let (up, un) = req.blob("unk") else { throw ServerError(msg: "put 缺 mask 或 unk") }
    let nb = (rect[2] * rect[3] + 7) / 8
    if mn != nb || un != nb { throw ServerError(msg: "put 位图长度 \(mn)/\(un)，应为 \(nb)") }
    var v: ViewRec
    if let old = views[vid], old.W == rect[2], old.H == rect[3] {
        v = old
        (v.X0, v.Y0) = (rect[0], rect[1])
    } else {
        v = try ViewRec(vid: vid, rect: rect)
        views[vid] = v
    }
    memcpy(v.mask.contents(), mp, nb)
    memcpy(v.unk.contents(), up, nb)
    v.built = false
    notePeak()
    return (["ok": true], [])
}

func opBuild(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let items = req.header["items"] as? [[String: Any]], !items.isEmpty else { throw ServerError(msg: "build 缺 items") }
    guard let params = req.doubles("params"), params.count == 20 * items.count else { throw ServerError(msg: "build 的 params 长度不对") }
    let spec = specBuffer(req)
    var recs = [ViewRec]()
    var m8s = [MTLBuffer]()
    var areas = [MTLBuffer]()
    guard let itemBuf = dev.makeBuffer(length: buildItemStride * items.count, options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
    for (n, it) in items.enumerated() {
        guard let vid = num(it["vid"]), let size = ints(it["size"]), size.count == 2 else { throw ServerError(msg: "build 的 item 缺 vid 或 size") }
        let v = try view(vid)
        (v.w, v.h) = (size[0], size[1])
        v.K = Array(params[(20 * n)..<(20 * n + 4)])
        v.T = Array(params[(20 * n + 4)..<(20 * n + 20)])
        if v.W > chamferTPT * 8 { throw ServerError(msg: "rect 宽 \(v.W) 超过 \(chamferTPT * 8)") }
        guard let m8 = dev.makeBuffer(length: max(v.W * v.H, 16), options: .storageModePrivate),
              let ar = dev.makeBuffer(length: 16, options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
        memset(ar.contents(), 0, 16)
        writeBuildItem(itemBuf.contents() + buildItemStride * n, v, m8: m8, area: ar, cut: num(it["cut"]) ?? -1, nanr: num(it["nan"]) ?? -1)
        recs.append(v); m8s.append(m8); areas.append(ar)
    }
    notePeak()
    func useAll(_ e: MTLComputeCommandEncoder) {
        for (n, v) in recs.enumerated() {
            e.useResource(v.mask, usage: .read)
            e.useResource(v.unk, usage: .read)
            e.useResource(v.sdf, usage: [.read, .write])
            e.useResource(m8s[n], usage: [.read, .write])
            e.useResource(areas[n], usage: [.read, .write])
        }
    }
    let tg2 = MTLSize(width: 32, height: 8, depth: 1)
    let msPrep = try run { e in
        useAll(e)
        e.setComputePipelineState(psoPrep)
        e.setBuffer(itemBuf, offset: 0, index: 0)
        e.setBuffer(spec, offset: 0, index: 1)
        for (n, v) in recs.enumerated() {
            var idx = UInt32(n)
            e.setBytes(&idx, length: 4, index: 2)
            e.dispatchThreads(MTLSize(width: v.W, height: v.H, depth: 1), threadsPerThreadgroup: tg2)
        }
    }
    let msChamfer = try run { e in
        useAll(e)
        e.setComputePipelineState(psoChamfer)
        e.setBuffer(itemBuf, offset: 0, index: 0)
        e.dispatchThreadgroups(MTLSize(width: recs.count, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: chamferTPT, height: 1, depth: 1))
    }
    let msFinish = try run { e in
        useAll(e)
        e.setComputePipelineState(psoFinish)
        e.setBuffer(itemBuf, offset: 0, index: 0)
        e.setBuffer(spec, offset: 0, index: 1)
        for (n, v) in recs.enumerated() {
            var idx = UInt32(n)
            e.setBytes(&idx, length: 4, index: 2)
            e.dispatchThreads(MTLSize(width: v.W, height: v.H, depth: 1), threadsPerThreadgroup: tg2)
        }
    }
    var out = [Int]()
    for (n, v) in recs.enumerated() {
        v.area = Int(areas[n].contents().load(as: UInt32.self))
        v.built = true
        out.append(v.area)
    }
    let g = msPrep + msChamfer + msFinish
    return (["ok": true, "areas": out, "gpu_ms": g, "gpu_ms_prep": msPrep, "gpu_ms_chamfer": msChamfer, "gpu_ms_finish": msFinish,
             "chamfer_threads": chamferTPT], [])
}

func opNan(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let items = req.header["items"] as? [[String: Any]], !items.isEmpty else { throw ServerError(msg: "nan 缺 items") }
    let spec = specBuffer(req)
    guard let itemBuf = dev.makeBuffer(length: buildItemStride * items.count, options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
    var recs = [ViewRec]()
    for (n, it) in items.enumerated() {
        guard let vid = num(it["vid"]), let off = num(it["nan"]) else { throw ServerError(msg: "nan 的 item 缺 vid 或 nan") }
        let v = try view(vid)
        if !v.built { throw ServerError(msg: "视角 \(vid) 的距离图还没建") }
        writeBuildItem(itemBuf.contents() + buildItemStride * n, v, m8: nil, area: nil, cut: -1, nanr: off)
        recs.append(v)
    }
    let ms = try run { e in
        for v in recs { e.useResource(v.sdf, usage: [.read, .write]) }
        e.setComputePipelineState(psoNan)
        e.setBuffer(itemBuf, offset: 0, index: 0)
        e.setBuffer(spec, offset: 0, index: 1)
        for (n, v) in recs.enumerated() {
            var idx = UInt32(n)
            e.setBytes(&idx, length: 4, index: 2)
            e.dispatchThreads(MTLSize(width: v.W, height: v.H, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 8, depth: 1))
        }
    }
    return (["ok": true, "gpu_ms": ms], [])
}

func sampleViewsBuffer(_ recs: [ViewRec], _ Tpre: [Double]) -> MTLBuffer {
    let b = dev.makeBuffer(length: max(sampleViewStride * recs.count, 16), options: .storageModeShared)!
    for (n, v) in recs.enumerated() { writeSampleView(b.contents() + sampleViewStride * n, v, Tpre) }
    return b
}

let identity4: [Double] = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]

// 为了让 Swift 不提前释放输出缓冲：回复写完之前一直留着
var keepAlive = [MTLBuffer]()

func opCarve(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let vids = ints(req.header["vids"]), let k = num(req.header["k"]), let em = num(req.header["em"]) else { throw ServerError(msg: "carve 缺 vids、k 或 em") }
    if k < 0 || k >= 64 { throw ServerError(msg: "k = \(k) 超出 0..63") }
    if k >= vids.count { throw ServerError(msg: "k = \(k) 不小于视角数 \(vids.count)") }
    let recs = try builtViews(vids)
    let Tpre = req.doubles("tpre") ?? identity4
    if Tpre.count != 16 { throw ServerError(msg: "tpre 长度不对") }
    var mode: UInt32 = 0
    var nx = 0, ny = 0, nz = 0, n = 0
    var bx: MTLBuffer, by: MTLBuffer, bz: MTLBuffer, bp: MTLBuffer
    if let xs = req.doubles("xs"), let ys = req.doubles("ys"), let zs = req.doubles("zs") {
        (nx, ny, nz) = (xs.count, ys.count, zs.count)
        n = nx * ny * nz
        bx = dfBuffer(xs); by = dfBuffer(ys); bz = dfBuffer(zs); bp = dfBuffer([0])
    } else if let pts = req.doubles("pts") {
        mode = 1
        n = pts.count / 3
        bp = dfBuffer(pts); bx = dfBuffer([0]); by = bx; bz = bx
    } else { throw ServerError(msg: "carve 缺 xs/ys/zs 或 pts") }
    let vb = sampleViewsBuffer(recs, Tpre)
    guard let ok = dev.makeBuffer(length: max(4 * n, 16), options: .storageModeShared),
          let os = dev.makeBuffer(length: max(4 * n, 16), options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
    notePeak()
    var args: [UInt32] = [UInt32(n), UInt32(nx), UInt32(ny), UInt32(nz), UInt32(recs.count), UInt32(k), UInt32(bitPattern: Int32(em)), mode]
    let ms = try run { e in
        for v in recs { e.useResource(v.sdf, usage: .read) }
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
    keepAlive = [ok, os]
    return (["ok": true, "n": n, "gpu_ms": ms], [OutBlob(name: "kth", ptr: UnsafeRawPointer(ok.contents()), count: 4 * n),
                                                OutBlob(name: "seen", ptr: UnsafeRawPointer(os.contents()), count: 4 * n)])
}

func opSample(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let vids = ints(req.header["vids"]), let em = num(req.header["em"]), let pts = req.doubles("pts") else { throw ServerError(msg: "sample 缺 vids、em 或 pts") }
    let recs = try builtViews(vids)
    let n = pts.count / 3
    let V = recs.count
    let bp = dfBuffer(pts)
    let vb = sampleViewsBuffer(recs, identity4)
    guard let ov = dev.makeBuffer(length: max(4 * n * V, 16), options: .storageModeShared),
          let om = dev.makeBuffer(length: max(4 * n * V, 16), options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
    notePeak()
    var args: [UInt32] = [UInt32(n), UInt32(V), UInt32(bitPattern: Int32(em)), 0]
    let ms = try run { e in
        for v in recs { e.useResource(v.sdf, usage: .read) }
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
    keepAlive = [ov, om]
    return (["ok": true, "n": n, "nviews": V, "gpu_ms": ms], [OutBlob(name: "val", ptr: UnsafeRawPointer(ov.contents()), count: 4 * n * V),
                                                              OutBlob(name: "mm", ptr: UnsafeRawPointer(om.contents()), count: 4 * n * V)])
}

func opLookup(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let vid = num(req.header["vid"]), let xy = req.ints32("xy") else { throw ServerError(msg: "lookup 缺 vid 或 xy") }
    let v = try builtViews([vid])[0]
    let n = xy.count / 2
    let p = v.sdf.contents().assumingMemoryBound(to: Float.self)
    guard let ob = dev.makeBuffer(length: max(4 * n, 16), options: .storageModeShared) else { throw ServerError(msg: "显存不够") }
    let o = ob.contents().assumingMemoryBound(to: Float.self)
    for i in 0..<n {
        let x = Int(xy[2 * i]), y = Int(xy[2 * i + 1])
        o[i] = (x >= v.X0 && y >= v.Y0 && x < v.X0 + v.W && y < v.Y0 + v.H) ? p[(y - v.Y0) * v.W + (x - v.X0)] : Float.nan
    }
    keepAlive = [ob]
    return (["ok": true, "n": n], [OutBlob(name: "val", ptr: UnsafeRawPointer(ob.contents()), count: 4 * n)])
}

func opGet(_ req: Request) throws -> ([String: Any], [OutBlob]) {
    guard let vid = num(req.header["vid"]) else { throw ServerError(msg: "get 缺 vid") }
    let v = try builtViews([vid])[0]
    return (["ok": true, "rect": [v.X0, v.Y0, v.W, v.H], "size": [v.w, v.h], "area": v.area],
            [OutBlob(name: "sdf", ptr: UnsafeRawPointer(v.sdf.contents()), count: 4 * v.W * v.H)])
}

func rssMB() -> Double {
    var ru = rusage()
    getrusage(RUSAGE_SELF, &ru)
    return Double(ru.ru_maxrss) / 1e6          // macOS：字节
}

func opStats() -> [String: Any] {
    var sdfBytes = 0, bitBytes = 0
    for v in views.values { sdfBytes += v.sdf.length; bitBytes += v.mask.length + v.unk.length }
    return ["ok": true, "n_views": views.count, "sdf_bytes": sdfBytes, "bits_bytes": bitBytes,
            "allocated_bytes": dev.currentAllocatedSize, "peak_allocated_bytes": peakAllocated, "peak_rss_mb": rssMB(),
            "totals_ms": totals, "counts": counts]
}

// ------------------------------------------------------------------ 主循环
while let req = readRequest() {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let op = req.header["op"] as? String ?? ""
    var header: [String: Any] = ["ok": false]
    var blobs = [OutBlob]()
    var quit = false
    do {
        switch op {
        case "hello":
            header = ["ok": true, "device": dev.name, "unified_memory": dev.hasUnifiedMemory, "compile_s": compileSec,
                      "max_buffer_bytes": dev.maxBufferLength, "chamfer_threads": chamferTPT,
                      "chamfer_max_threads": psoChamfer.maxTotalThreadsPerThreadgroup, "carve_max_threads": psoCarve.maxTotalThreadsPerThreadgroup,
                      "recommended_working_set_bytes": dev.recommendedMaxWorkingSetSize]
        case "put": (header, blobs) = try opPut(req)
        case "build": (header, blobs) = try opBuild(req)
        case "nan": (header, blobs) = try opNan(req)
        case "carve": (header, blobs) = try opCarve(req)
        case "sample": (header, blobs) = try opSample(req)
        case "lookup": (header, blobs) = try opLookup(req)
        case "get": (header, blobs) = try opGet(req)
        case "remove":
            if let vid = num(req.header["vid"]) { views.removeValue(forKey: vid) }
            header = ["ok": true]
        case "clear":
            views.removeAll()
            header = ["ok": true]
        case "stats": header = opStats()
        case "quit":
            header = ["ok": true]
            quit = true
        default: throw ServerError(msg: "不认识的操作 \(op)")
        }
    } catch let e as ServerError {
        header = ["ok": false, "error": e.msg]
        blobs = []
    } catch {
        header = ["ok": false, "error": "\(error)"]
        blobs = []
    }
    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e6
    header["server_ms"] = ms
    totals[op + ":server", default: 0] += ms
    if let g = header["gpu_ms"] as? Double { totals[op + ":gpu", default: 0] += g }
    counts[op, default: 0] += 1
    send(header, blobs)
    req.payload.deallocate()
    keepAlive = []
    if quit { break }
}
