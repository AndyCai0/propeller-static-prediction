import Foundation
import Metal

// 常驻的板判据掩码 GPU 小程序：propscan/board_mask_gpu.py 启动一次，之后每个视角发几条请求。
// 内核在 kernels_boardmask.metal（运行时读入编译）；这里只管调度，判断逻辑里的标量部分（中位数、阈值、分档亮度等）在 Python 端。
//
// 启动：board_mask_server <kernels .metal 路径> <共享内存 fd> <共享内存字节数>
// 共享内存由 Python 端建（POSIX shm，名字建好即删，只靠继承的 fd），两边都映射同一块；图和掩码经它传，不经管道。
// 标准输入逐行一条 JSON 请求，标准输出逐行一条 JSON 结果（{"ok": true/false, ...}）。
//
// 请求（op）：
//   init  {cap, slots: {名字: 字节偏移}}          分配 cap 像素的 GPU 中间缓冲
//   A     {w, h, useroi, hasclean, zk, er, k0,    （gpu_dt 时）两个距离变换得分区与暗区分档；分区膨胀、各类内部（腐蚀）、
//          gpu_dt, hasdetect, dt_int, dt_f,        颜色与暗区直方图；gpu_blur 时先在 GPU 上做 uint8 高斯模糊（raw → f）
//          gpu_blur, gk}
//   A2    {med2, present}                          噪声直方图
//   B     {P, F}                                   颜色差 D、屏幕以内、可能是桌面、桌面判据范围（region）
//   C     {...}                                    图案判据、门限膨胀、拼接、闭开运算，写出掩码与"不知道"
//   quit
// 每个结果带 gpu_ms（命令缓冲在 GPU 上的时间）与 wall_ms（这条请求在程序里的时间）。
// 请求里 "prof": 1 时每次调度单独提交，结果另带 kern_ms（各内核或各次形态学运算在 GPU 上的时间），只供计时用。
// 结果里 enc_ms 是在 CPU 上编码命令的时间，wait_ms 是提交到完成的等待（含 GPU 执行与排队）。
// 以后搬到 iPhone：这个文件只是 Mac 上给 Python 调用的外壳；iOS 上直接用同样的 MTLBuffer 与调度顺序，不需要进程和共享内存。
// Xcode 里离线编译 .metal 时要设 -fmetal-math-mode=safe -fmetal-math-fp32-functions=precise（缺省的 fast 与 CPU 版不逐位相同）。

setvbuf(stdout, nil, _IOLBF, 0)

func emit(_ d: [String: Any]) {
    if let data = try? JSONSerialization.data(withJSONObject: d), let s = String(data: data, encoding: .utf8) {
        print(s)
        fflush(stdout)
    }
}

func fail(_ msg: String) -> Never {
    emit(["ok": false, "error": msg])
    exit(1)
}

let argv = CommandLine.arguments
guard argv.count >= 4, let shmFd = Int32(argv[2]), let shmSize = Int(argv[3]) else { fail("usage: board_mask_server <metal> <fd> <size>") }
guard let dev = MTLCreateSystemDefaultDevice(), let queue = dev.makeCommandQueue() else { fail("no_metal_device") }
let cmdQueue: MTLCommandQueue = queue          // 类里用（顶层 guard 绑定的名字不能在类里引用）
guard let source = try? String(contentsOfFile: argv[1], encoding: .utf8) else { fail("cannot_read_metal_source") }
let copt = MTLCompileOptions()
copt.mathMode = .safe
copt.mathFloatingPointFunctions = .precise
let t0 = Date()
let lib: MTLLibrary
do { lib = try dev.makeLibrary(source: source, options: copt) } catch { fail("metal_compile_failed: \(error)") }
let compileMs = Date().timeIntervalSince(t0) * 1000
var pso: [String: MTLComputePipelineState] = [:]
for name in ["bm_hdist", "bm_vdilate", "bm_hdist_multi", "bm_vdilate_multi", "bm_gauss_h", "bm_gauss_v", "bm_row_nearest", "bm_block_min", "bm_chamfer_zone", "bm_chamfer_bidx", "bm_bidx", "bm_hist_colour", "bm_hist_profile", "bm_hist_noise", "bm_colour_diff",
             "bm_ln", "bm_hbox", "bm_vbox_pattern", "bm_assemble", "bm_final"] {
    guard let fn = lib.makeFunction(name: name) else { fail("missing_kernel \(name)") }
    do { pso[name] = try dev.makeComputePipelineState(function: fn) } catch { fail("pipeline_failed \(name): \(error)") }
}
guard let base = mmap(nil, shmSize, PROT_READ | PROT_WRITE, MAP_SHARED, shmFd, 0), base != MAP_FAILED else { fail("mmap_failed") }
guard let shm = dev.makeBuffer(bytesNoCopy: base, length: shmSize, options: .storageModeShared, deallocator: nil) else { fail("shm_buffer_failed") }

// ------------------------------------------------------------------ 状态
var cap = 0
var slot: [String: Int] = [:]
var bufs: [String: MTLBuffer] = [:]
var W = 0, Hh = 0
var useROI = 0

func priv(_ bytes: Int) -> MTLBuffer {
    guard let b = dev.makeBuffer(length: bytes + 64, options: .storageModePrivate) else { fail("alloc_failed \(bytes)") }
    return b
}

func S(_ name: String) -> (MTLBuffer, Int) {
    guard let off = slot[name] else { fail("no_slot \(name)") }
    return (shm, off)
}

func B(_ name: String) -> (MTLBuffer, Int) {
    guard let b = bufs[name] else { fail("no_buffer \(name)") }
    return (b, 0)
}

func u32(_ v: Any?) -> UInt32 {
    if let x = v as? NSNumber { return x.uint32Value }
    return 0
}

func ints(_ v: Any?) -> [Int32] { (v as? [NSNumber])?.map { $0.int32Value } ?? [] }
func floats(_ v: Any?) -> [Float] { (v as? [NSNumber])?.map { $0.floatValue } ?? [] }

// 一个请求的命令缓冲。profiling 时每次调度单独提交，记下各内核在 GPU 上的时间（只供计时用，会慢一些）。
var profiling = false
var kernMs: [String: Double] = [:]

func nowMs() -> Double { Double(DispatchTime.now().uptimeNanoseconds) / 1e6 }

final class Job {
    var cb: MTLCommandBuffer
    var enc: MTLComputeCommandEncoder
    var open = true
    var gpu = 0.0
    var encMs = 0.0              // 在 CPU 上编码命令的时间
    var waitMs = 0.0             // 提交到完成的等待时间（含 GPU 执行与排队）
    var tEnc = nowMs()

    init(prefill: [(MTLBuffer, Int, Int)] = []) {
        guard let c = cmdQueue.makeCommandBuffer() else { fail("cb_failed") }
        cb = c
        if !prefill.isEmpty { zeroFill(c, prefill) }
        guard let e = c.makeComputeCommandEncoder() else { fail("enc_failed") }
        enc = e
    }

    private func commitWait() -> Double {
        if open { enc.endEncoding(); open = false }
        let t1 = nowMs()
        encMs += t1 - tEnc
        cb.commit()
        cb.waitUntilCompleted()
        tEnc = nowMs()
        waitMs += tEnc - t1
        if let e = cb.error { fail("gpu_error: \(e)") }
        let t = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        gpu += t
        return t
    }

    func split(_ name: String) {
        guard profiling else { return }
        kernMs[name, default: 0] += commitWait()
        guard let c = cmdQueue.makeCommandBuffer(), let e = c.makeComputeCommandEncoder() else { fail("cb_failed") }
        cb = c
        enc = e
        open = true
    }

    // 在两次调度之间把一段缓冲填成同一个字节（结束当前计算编码，填完再开一个）
    func fill(_ b: (MTLBuffer, Int), _ len: Int, _ value: UInt8) {
        if open { enc.endEncoding(); open = false }
        guard let bl = cb.makeBlitCommandEncoder() else { fail("blit_failed") }
        bl.fill(buffer: b.0, range: b.1..<(b.1 + (len + 3) / 4 * 4), value: value)
        bl.endEncoding()
        guard let e = cb.makeComputeCommandEncoder() else { fail("enc_failed") }
        enc = e
        open = true
    }

    func blitCopy(from: MTLBuffer, to: MTLBuffer, toOffset: Int, size: Int) {
        if open { enc.endEncoding(); open = false }
        guard let bl = cb.makeBlitCommandEncoder() else { fail("blit_failed") }
        bl.copy(from: from, sourceOffset: 0, to: to, destinationOffset: toOffset, size: size)
        bl.endEncoding()
    }

    func end() -> Double {
        let t = commitWait()
        if profiling { kernMs["(tail)", default: 0] += t }
        return gpu
    }
}

// 一次调度：buffers 按下标顺序绑定，然后是若干段常量字节
func run(_ job: Job, _ name: String, grid: MTLSize, tg: MTLSize, buffers: [(MTLBuffer, Int)],
         u: [[UInt32]] = [], u8: [UInt8]? = nil, i32: [[Int32]] = [], f32: [[Float]] = [], threadgroups: Bool = false) {
    let enc = job.enc
    enc.setComputePipelineState(pso[name]!)
    var k = 0
    for (b, off) in buffers { enc.setBuffer(b, offset: off, index: k); k += 1 }
    for a in u { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
    if let b = u8 { b.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
    for a in i32 { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
    for a in f32 { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
    if threadgroups { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) } else { enc.dispatchThreads(grid, threadsPerThreadgroup: tg) }
    job.split(name)
}

let TG2 = MTLSize(width: 32, height: 8, depth: 1)
let TG1 = MTLSize(width: 256, height: 1, depth: 1)
func grid2() -> MTLSize { MTLSize(width: W, height: Hh, depth: 1) }
func grid1() -> MTLSize { MTLSize(width: W * Hh, height: 1, depth: 1) }

// 结构元描述：{"r": [r0, r1, r2], "tab": [半宽表拼接], "off": [各段起点]}（只有一个结构元时 r、off 各一项）
struct SE {
    var r: [UInt32]
    var off: [UInt32]
    var tab: [Int32]
    var rmax: UInt32 { r.max() ?? 0 }
}
func se(_ v: Any?) -> SE {
    let d = v as? [String: Any] ?? [:]
    var r = (d["r"] as? [NSNumber])?.map { $0.uint32Value } ?? [1]
    var off = (d["off"] as? [NSNumber])?.map { $0.uint32Value } ?? [0]
    while r.count < 3 { r.append(r.last!) }
    while off.count < 3 { off.append(off.last!) }
    return SE(r: r, off: off, tab: ints(d["tab"]))
}

// 二值膨胀（或 invert 时腐蚀）：src 按 setmask 选中 → H → 竖直一步写到 out
func morph(_ job: Job, _ tag: String, src: (MTLBuffer, Int), setmask: UInt32, e: SE, zone: (MTLBuffer, Int)?, out: (MTLBuffer, Int),
           outbit: UInt32, invert: Bool) {
    run(job, "bm_hdist", grid: grid2(), tg: TG2, buffers: [src, B("H")], u: [[UInt32(W), UInt32(Hh), setmask, e.rmax]])
    if profiling { kernMs["morph:" + tag, default: 0] += kernMs.removeValue(forKey: "bm_hdist") ?? 0 }
    let P: [UInt32] = [UInt32(W), UInt32(Hh), zone == nil ? 0 : 1, invert ? 1 : 0, outbit, e.r[0], e.r[1], e.r[2], e.off[0], e.off[1], e.off[2]]
    run(job, "bm_vdilate", grid: grid2(), tg: TG2, buffers: [B("H"), zone ?? S("zone"), out], u: [P], i32: [e.tab])
    if profiling { kernMs["morph:" + tag, default: 0] += kernMs.removeValue(forKey: "bm_vdilate") ?? 0 }
}

func zeroFill(_ cb: MTLCommandBuffer, _ items: [(MTLBuffer, Int, Int)]) {
    guard let bl = cb.makeBlitCommandEncoder() else { fail("blit_failed") }
    for (b, off, len) in items where len > 0 { bl.fill(buffer: b, range: off..<(off + (len + 3) / 4 * 4), value: 0) }
    bl.endEncoding()
}

// 多掩码形态学：同一张 src 上最多 8 个掩码（memb[v] 的各位 = 取值 v 属于哪些掩码），共用一个结构元：
// usezone 时按 zone 在 zk 的三个里选，否则用 a。结果的 invmask 位取反（腐蚀），第 k 个掩码写到 out 的 obit[k] 位。
func morphMulti(_ job: Job, _ tag: String, src: (MTLBuffer, Int), memb: [UInt8], usezone: Bool, zk: SE, a: SE, obit: [UInt32], invmask: UInt32,
                out: (MTLBuffer, Int)) {
    let nm = obit.count
    let e = usezone ? zk : a
    let R = e.rmax
    if R > 254 { fail("multi_morph_radius_too_large") }
    var mb = memb
    while mb.count < 32 { mb.append(0) }
    run(job, "bm_hdist_multi", grid: grid2(), tg: TG2, buffers: [src, B("H8")], u: [[UInt32(W), UInt32(Hh), R, UInt32(nm)]], u8: mb)
    if profiling { kernMs["morph:" + tag, default: 0] += kernMs.removeValue(forKey: "bm_hdist_multi") ?? 0 }
    let P: [UInt32] = [UInt32(W), UInt32(Hh), UInt32(nm), usezone ? 1 : 0, e.r[0], e.r[1], e.r[2], e.off[0], e.off[1], e.off[2], invmask]
        + obit + Array(repeating: 0, count: 8 - nm)
    run(job, "bm_vdilate_multi", grid: grid2(), tg: TG2, buffers: [B("H8"), S("zone"), out], u: [P], i32: [e.tab])
    if profiling { kernMs["morph:" + tag, default: 0] += kernMs.removeValue(forKey: "bm_vdilate_multi") ?? 0 }
}

let HIST_COLOUR = 3072, HIST_PROFILE = 18432, HIST_NOISE = 8008
let HIST_BYTES = (HIST_COLOUR + HIST_PROFILE + HIST_NOISE + 16) * 4
let PER = 8192

// ------------------------------------------------------------------ 各步
func opInit(_ q: [String: Any]) -> [String: Any] {
    cap = Int(u32(q["cap"]))
    slot = [:]
    for (k, v) in (q["slots"] as? [String: Any]) ?? [:] { slot[k] = Int(u32(v)) }
    let n = cap
    bufs = ["H": priv(2 * n), "H8": priv(8 * n), "g16": priv(6 * n), "Hb": priv(2 * (n / 16 + 16384)), "poss": priv(n), "core": priv(n), "aux": priv(n), "bidx": priv(n), "D": priv(4 * n), "flags": priv(n),
            "Ln": priv(4 * n), "hE": priv(4 * n), "hL": priv(8 * n), "hL2": priv(8 * n), "om": priv(n), "gate": priv(n),
            "occ": priv(n), "unknown": priv(n), "t1": priv(n), "t2": priv(n),
            "cnt": dev.makeBuffer(length: 64, options: .storageModeShared)!]
    return ["ok": true, "device": dev.name, "compile_ms": compileMs, "cap": cap]
}

func opA(_ q: [String: Any]) -> [String: Any] {
    W = Int(u32(q["w"])); Hh = Int(u32(q["h"]))
    if W * Hh > cap || W < 1 || Hh < 1 { fail("size_exceeds_cap") }
    useROI = Int(u32(q["useroi"]))
    let hasClean = u32(q["hasclean"]) != 0
    let zk = se(q["zk"]), er = se(q["er"]), k0 = se(q["k0"])
    let n = W * Hh
    let job = Job(prefill: [(bufs["poss"]!, 0, n), (bufs["core"]!, 0, n), (bufs["aux"]!, 0, n), (shm, slot["hist"]!, HIST_BYTES)])
    let lab = S("lab")
    // uint8 高斯模糊在 GPU 上算（gpu_blur）：原图裁剪在 raw，结果写进 f（后面照旧读 f）
    if u32(q["gpu_blur"]) != 0 {
        let gk = ints(q["gk"]).map { UInt32(bitPattern: $0) }
        guard gk.count == 3 else { fail("bad_gauss_kernel") }
        run(job, "bm_gauss_h", grid: grid2(), tg: TG2, buffers: [S("raw"), B("g16")], u: [[UInt32(W), UInt32(Hh)] + gk])
        run(job, "bm_gauss_v", grid: grid2(), tg: TG2, buffers: [B("g16"), S("f")], u: [[UInt32(W), UInt32(Hh)] + gk])
    }
    // 距离变换在 GPU 上算（gpu_dt）：分区写进共享内存的 zone（后面照旧读它），暗区分档写进 bidx
    let gpuDT = u32(q["gpu_dt"]) != 0
    if gpuDT {
        let dtI = ints(q["dt_int"])            // HV3, DIAG3, LIMIT3, HV5, DIAG5, LONG5, LIMIT5
        let dtF = floats(q["dt_f"])            // scale, t1, t2
        guard dtI.count == 7, dtF.count == 3 else { fail("bad_dt_params") }
        let u = dtI.map { UInt32(bitPattern: $0) }
        if u32(q["hasdetect"]) != 0 {
            run(job, "bm_row_nearest", grid: MTLSize(width: Hh, height: 1, depth: 1), tg: MTLSize(width: 64, height: 1, depth: 1),
                buffers: [S("clean"), B("H")], u: [[UInt32(W), UInt32(Hh), 2]])
            run(job, "bm_block_min", grid: MTLSize(width: W, height: (Hh + 15) / 16, depth: 1), tg: TG2, buffers: [B("H"), B("Hb")],
                u: [[UInt32(W), UInt32(Hh)]])
            run(job, "bm_chamfer_zone", grid: grid2(), tg: TG2, buffers: [B("H"), B("Hb"), S("zone")],
                u: [[UInt32(W), UInt32(Hh), u[0], u[1], u[2]]], f32: [dtF])
        } else {
            job.fill(S("zone"), n, 2)
        }
        run(job, "bm_row_nearest", grid: MTLSize(width: Hh, height: 1, depth: 1), tg: MTLSize(width: 64, height: 1, depth: 1),
            buffers: [lab, B("H")], u: [[UInt32(W), UInt32(Hh), (1 << 3) | (1 << 2) | (1 << 5)]])
        run(job, "bm_block_min", grid: MTLSize(width: W, height: (Hh + 15) / 16, depth: 1), tg: TG2, buffers: [B("H"), B("Hb")],
            u: [[UInt32(W), UInt32(Hh)]])
        run(job, "bm_chamfer_bidx", grid: grid2(), tg: TG2, buffers: [B("H"), B("Hb"), B("bidx")],
            u: [[UInt32(W), UInt32(Hh), u[3], u[4], u[5], u[6]]], f32: [[dtF[0]]])
    }
    // 各类可能出现的范围（分区膨胀，poss 第 0–3 位）、外形以外与以内的分区膨胀（第 4、5 位）：一次多掩码运算
    let members: [[UInt8]] = [[1, 5, 6, 7], [2, 5], [3], [4]]
    var memb1 = [UInt8](repeating: 0, count: 32)
    for (ci, codes) in members.enumerated() { for v in codes { memb1[Int(v)] |= UInt8(1 << ci) } }
    memb1[0] |= 16
    for v in 1..<8 { memb1[v] |= 32 }
    morphMulti(job, "possible_tableish_rim_zone_dilate", src: lab, memb: memb1, usezone: true, zk: zk, a: er,
               obit: [1, 2, 4, 8, 16, 32], invmask: 0, out: B("poss"))
    // 各类内部（腐蚀 = 对补集膨胀再取反，core 第 0–3 位）：一次多掩码运算
    var memb2 = [UInt8](repeating: 0, count: 32)
    for v in 0..<32 { for (ci, own) in [1, 2, 3, 4].enumerated() where v != own { memb2[v] |= UInt8(1 << ci) } }
    morphMulti(job, "core_erode", src: lab, memb: memb2, usezone: false, zk: zk, a: er, obit: [1, 2, 4, 8], invmask: 0xF, out: B("core"))
    if hasClean {
        morph(job, "clean_erode", src: S("clean"), setmask: 1, e: k0, zone: nil, out: B("aux"), outbit: 4, invert: true)
    }
    if !gpuDT {
        run(job, "bm_bidx", grid: grid1(), tg: TG1, buffers: [S("dbright"), B("bidx")], u: [[UInt32(n)]])
    }
    let ntg = MTLSize(width: (n + PER - 1) / PER, height: 1, depth: 1)
    let hist = S("hist")
    run(job, "bm_hist_colour", grid: ntg, tg: TG1, buffers: [S("f"), B("core"), S("roi"), hist], u: [[UInt32(n), UInt32(useROI), UInt32(PER)]], threadgroups: true)
    for ch in 0..<3 {
        run(job, "bm_hist_profile", grid: ntg, tg: TG1, buffers: [S("f"), lab, B("aux"), B("bidx"), (shm, hist.1 + HIST_COLOUR * 4)],
            u: [[UInt32(n), UInt32(ch), hasClean ? 1 : 0, UInt32(PER)]], threadgroups: true)
    }
    let g = job.end()
    return ["ok": true, "gpu_ms": g, "enc_ms": job.encMs, "wait_ms": job.waitMs]
}

func opA2(_ q: [String: Any]) -> [String: Any] {
    let n = W * Hh
    let med2 = ints(q["med2"])
    guard med2.count == 12 else { fail("bad_med2") }
    let job = Job()
    let ntg = MTLSize(width: (n + PER - 1) / PER, height: 1, depth: 1)
    let hist = S("hist")
    run(job, "bm_hist_noise", grid: ntg, tg: TG1, buffers: [S("f"), B("core"), S("roi"), (shm, hist.1 + (HIST_COLOUR + HIST_PROFILE) * 4)],
        u: [[UInt32(n), UInt32(useROI), UInt32(PER), u32(q["present"])]], i32: [med2], threadgroups: true)
    let g = job.end()
    return ["ok": true, "gpu_ms": g, "enc_ms": job.encMs, "wait_ms": job.waitMs]
}

func opB(_ q: [String: Any]) -> [String: Any] {
    let n = W * Hh
    var P = (q["P"] as? [NSNumber])?.map { $0.uint32Value } ?? []
    let F = floats(q["F"])
    guard P.count == 15, F.count == 106 else { fail("bad_B_params") }
    P[0] = UInt32(n)
    let cnt = bufs["cnt"]!
    memset(cnt.contents(), 0, 64)
    let job = Job()
    run(job, "bm_colour_diff", grid: grid1(), tg: TG1,
        buffers: [S("f"), S("lab"), B("poss"), B("aux"), B("bidx"), S("roi"), B("D"), B("flags"), S("region"), (cnt, 0)], u: [P], f32: [F])
    if u32(q["debug"]) != 0 {
        job.blitCopy(from: bufs["D"]!, to: shm, toOffset: slot["D"]!, size: 4 * n)
        job.blitCopy(from: bufs["bidx"]!, to: shm, toOffset: slot["dbright"]!, size: (n + 3) / 4 * 4)   // 调试：暗区分档
    }
    let g = job.end()
    let c = cnt.contents().bindMemory(to: UInt32.self, capacity: 16)
    return ["ok": true, "gpu_ms": g, "enc_ms": job.encMs, "wait_ms": job.waitMs, "region": Int(c[0])]
}

func opC(_ q: [String: Any]) -> [String: Any] {
    let n = W * Hh
    let pmode = u32(q["pmode"])            // 0 off, 1 only, 2 gate
    let tmode = u32(q["tmode"])            // 0 没有，1 外部掩码，2 Python 端桌面判据
    let usetroi = u32(q["usetroi"])
    let extmode = u32(q["extmode"])
    let unknownAll = u32(q["unknown_all"])
    let a = u32(q["half_win"])
    let lnF = floats(q["lnF"])             // lb, den
    let cF = floats(q["cF"])               // c_hi, c_lo
    let gse = se(q["gate"]), cse = se(q["close"]), ose = se(q["open"])
    let cnt = bufs["cnt"]!
    memset(cnt.contents(), 0, 64)
    let job = Job()
    if pmode != 0 {
        run(job, "bm_ln", grid: grid1(), tg: TG1, buffers: [S("f"), B("Ln")], u: [[UInt32(n)]], f32: [lnF])
        run(job, "bm_hbox", grid: grid2(), tg: TG2, buffers: [S("lab"), B("Ln"), B("hE"), B("hL"), B("hL2")], u: [[UInt32(W), UInt32(Hh), a]])
    }
    run(job, "bm_vbox_pattern", grid: grid2(), tg: TG2,
        buffers: [B("hE"), B("hL"), B("hL2"), S("lab"), B("flags"), B("D"), S("ext"), S("tobj"), S("troi"), B("om"), (cnt, 0)],
        u: [[UInt32(W), UInt32(Hh), a, pmode != 0 ? 1 : 0, tmode, usetroi]], f32: [cF.count == 2 ? cF : [0, 0]])
    if pmode == 2 {
        // 门限：图案判据结果（om 第 1 位）膨胀一格半
        morph(job, "gate_dilate", src: B("om"), setmask: (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7), e: gse, zone: nil, out: B("gate"), outbit: 0, invert: false)
    }
    run(job, "bm_assemble", grid: grid1(), tg: TG1,
        buffers: [B("om"), B("gate"), B("flags"), B("poss"), S("ext"), S("roi"), B("occ"), B("unknown")],
        u: [[UInt32(n), pmode, extmode, unknownAll, UInt32(useROI)]])
    // 闭运算（先膨胀后腐蚀），再开运算（先腐蚀后膨胀，3×3 十字）
    morph(job, "close", src: B("occ"), setmask: 2, e: cse, zone: nil, out: B("t1"), outbit: 0, invert: false)
    morph(job, "close", src: B("t1"), setmask: 1, e: cse, zone: nil, out: B("t2"), outbit: 0, invert: true)
    morph(job, "open", src: B("t2"), setmask: 1, e: ose, zone: nil, out: B("t1"), outbit: 0, invert: true)
    morph(job, "open", src: B("t1"), setmask: 2, e: ose, zone: nil, out: B("t2"), outbit: 0, invert: false)
    run(job, "bm_final", grid: grid1(), tg: TG1, buffers: [B("t2"), B("unknown"), S("roi"), S("m"), S("unk"), (cnt, 8)],
        u: [[UInt32(n), UInt32(useROI)]])
    let g = job.end()
    let c = cnt.contents().bindMemory(to: UInt32.self, capacity: 16)
    return ["ok": true, "gpu_ms": g, "enc_ms": job.encMs, "wait_ms": job.waitMs, "n_hidden": Int(c[0]), "n_colour": Int(c[1]),
            "m_sum": Int(c[2])]
}

emit(["ok": true, "ready": true, "device": dev.name, "compile_ms": compileMs])
while let line = readLine(strippingNewline: true) {
    if line.isEmpty { break }
    autoreleasepool {
        let t = DispatchTime.now().uptimeNanoseconds
        guard let data = line.data(using: .utf8), let q = (try? JSONSerialization.jsonObject(with: data)) as? [String: Any],
              let op = q["op"] as? String else {
            emit(["ok": false, "error": "bad_request"])
            return
        }
        profiling = u32(q["prof"]) != 0
        kernMs = [:]
        var r: [String: Any]
        switch op {
        case "init": r = opInit(q)
        case "A": r = opA(q)
        case "A2": r = opA2(q)
        case "B": r = opB(q)
        case "C": r = opC(q)
        case "quit": exit(0)
        default: r = ["ok": false, "error": "unknown_op \(op)"]
        }
        r["wall_ms"] = Double(DispatchTime.now().uptimeNanoseconds - t) / 1e6
        if profiling { r["kern_ms"] = kernMs }
        emit(r)
    }
}
