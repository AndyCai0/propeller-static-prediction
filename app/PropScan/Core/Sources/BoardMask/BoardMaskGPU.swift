import Foundation
import Metal

// 板判据掩码的 Metal 部分（2026-09-25，第二阶段第三批 B：移植清单第 10、13、14 项）：进程内调用版。
//
// 内核是本目录的 kernels_boardmask.metal，与 pipeline/tools/gpu/kernels_boardmask.metal 内容相同，以本目录这份为准，
// 改了要同步过去；Core/Tests/run_boardmask_replay.sh 运行前用 cmp 核对两份一致。
// 调度（每条请求里的内核顺序、参数数组、线程组大小、清零）逐条照搬 Python 用的常驻服务 pipeline/tools/gpu/board_mask_server.swift，
// 只是不经标准输入输出和共享内存，直接在进程里调用；共享内存里的各块换成 storageModeShared 的 MTLBuffer。
// 只实现流水线实际走的那条路：高斯模糊与两个距离变换都在 GPU 上算（board_mask_gpu.py 的 GPU_BLUR、GPU_DT 为真）。
//
// 着色器必须关掉快速数学：运行时编译用 mathMode = .safe、mathFloatingPointFunctions = .precise；
// Xcode 离线编译（App 里 PropScanCore 的 default.metallib）在 project.yml 里已设 MTL_MATH_MODE = SAFE、MTL_MATH_FP32_FUNCTIONS = PRECISE。
//
// 不是线程安全的：一个 BoardMaskGPU 只在一个串行队列上用（与 ReconGPU 相同的规矩）。

public struct BoardMaskError: Error, CustomStringConvertible {
    public let message: String
    public init(_ m: String) { message = m }
    public var description: String { message }
}

/// 结构元描述（board_mask_gpu._se 的结果）：各结构元的半径、逐行半宽表的起点与拼接后的表。
struct BMStructElem {
    var r: [UInt32]
    var off: [UInt32]
    var tab: [Int32]
    var rmax: UInt32 { r.max() ?? 0 }

    /// 补到 3 项（与 board_mask_server.swift 的 se() 相同）
    var padded: BMStructElem {
        var p = self
        if p.r.isEmpty { p.r = [1] }
        if p.off.isEmpty { p.off = [0] }
        while p.r.count < 3 { p.r.append(p.r.last!) }
        while p.off.count < 3 { p.off.append(p.off.last!) }
        return p
    }
}

final class BoardMaskGPU {
    let device: MTLDevice
    let queue: MTLCommandQueue
    var pso: [String: MTLComputePipelineState] = [:]
    let libraryCompileSeconds: Double

    // 容量（像素数）与各块缓冲
    private(set) var cap = 0
    private var shared: [String: MTLBuffer] = [:]      // 相当于 Python 共享内存里的各块
    private var priv: [String: MTLBuffer] = [:]
    private var debugBufs: [String: MTLBuffer] = [:]
    let cnt: MTLBuffer
    private(set) var W = 0, Hh = 0
    private var useROI = 0

    static let HIST_COLOUR = 3072, HIST_PROFILE = 18432, HIST_NOISE = 8008
    static let HIST_BYTES = (HIST_COLOUR + HIST_PROFILE + HIST_NOISE + 16) * 4
    static let PER = 8192

    init(library src: ReconGPU.LibrarySource, device dev: MTLDevice? = nil) throws {
        guard let d = dev ?? MTLCreateSystemDefaultDevice() else { throw BoardMaskError("没有可用的 Metal 设备") }
        device = d
        guard let q = d.makeCommandQueue() else { throw BoardMaskError("建不了命令队列") }
        queue = q
        let t0 = DispatchTime.now().uptimeNanoseconds
        let lib: MTLLibrary
        switch src {
        case .bundle:
            lib = try d.makeDefaultLibrary(bundle: Bundle(for: BoardMaskGPU.self))
        case .source(let text):
            let opts = MTLCompileOptions()
            opts.mathMode = .safe
            opts.mathFloatingPointFunctions = .precise
            lib = try d.makeLibrary(source: text, options: opts)
        case .metallib(let url):
            lib = try d.makeLibrary(URL: url)
        }
        libraryCompileSeconds = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        for name in ["bm_hdist", "bm_vdilate", "bm_hdist_multi", "bm_vdilate_multi", "bm_gauss_h", "bm_gauss_v", "bm_row_nearest",
                     "bm_block_min", "bm_chamfer_zone", "bm_chamfer_bidx", "bm_hist_colour", "bm_hist_profile", "bm_hist_noise",
                     "bm_colour_diff", "bm_ln", "bm_hbox", "bm_vbox_pattern", "bm_assemble", "bm_final"] {
            guard let f = lib.makeFunction(name: name) else { throw BoardMaskError("着色器库里没有内核 \(name)") }
            pso[name] = try d.makeComputePipelineState(function: f)
        }
        guard let c = d.makeBuffer(length: 64, options: .storageModeShared) else { throw BoardMaskError("显存不够") }
        cnt = c
    }

    /// 已分配的缓冲字节数（共享 + 私有 + 调试）。
    var allocatedBytes: Int {
        (Array(shared.values) + Array(priv.values) + Array(debugBufs.values)).reduce(cnt.length) { $0 + $1.length }
    }

    /// 保证能放下 n 个像素；不够时按 n 的 1.25 倍重新分配（opInit 的缓冲表）。
    func reserve(_ n: Int) throws {
        if n <= cap { return }
        let c = Int(Double(n) * 1.25)
        func sh(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: max(bytes, 16) + 64, options: .storageModeShared) else { throw BoardMaskError("显存不够：\(bytes) 字节") }
            return b
        }
        func pv(_ bytes: Int) throws -> MTLBuffer {
            guard let b = device.makeBuffer(length: bytes + 64, options: .storageModePrivate) else { throw BoardMaskError("显存不够：\(bytes) 字节") }
            return b
        }
        shared = [:]; priv = [:]; debugBufs = [:]
        for (name, k) in [("f", 3), ("lab", 1), ("zone", 1), ("roi", 1), ("troi", 1), ("ext", 1), ("clean", 1), ("tobj", 1),
                          ("region", 1), ("m", 1), ("unk", 1), ("raw", 3)] {
            shared[name] = try sh(k * c)
        }
        shared["hist"] = try sh(Self.HIST_BYTES)
        priv = ["H": try pv(2 * c), "H8": try pv(8 * c), "g16": try pv(6 * c), "Hb": try pv(2 * (c / 16 + 16384)), "poss": try pv(c),
                "core": try pv(c), "aux": try pv(c), "bidx": try pv(c), "D": try pv(4 * c), "flags": try pv(c),
                "Ln": try pv(4 * c), "hE": try pv(4 * c), "hL": try pv(8 * c), "hL2": try pv(8 * c), "om": try pv(c), "gate": try pv(c),
                "occ": try pv(c), "unknown": try pv(c), "t1": try pv(c), "t2": try pv(c)]
        cap = c
    }

    /// 调试用的两块（颜色差 D 与暗区分档的拷贝），第一次要时才分配。
    func debugBuffer(_ name: String) throws -> MTLBuffer {
        if let b = debugBufs[name] { return b }
        let bytes = name == "D" ? 4 * cap : cap
        guard let b = device.makeBuffer(length: bytes + 64, options: .storageModeShared) else { throw BoardMaskError("显存不够") }
        debugBufs[name] = b
        return b
    }

    func sharedPtr(_ name: String) -> UnsafeMutablePointer<UInt8> {
        shared[name]!.contents().assumingMemoryBound(to: UInt8.self)
    }

    private func S(_ name: String) -> (MTLBuffer, Int) { (shared[name]!, 0) }
    private func B(_ name: String) -> (MTLBuffer, Int) { (priv[name]!, 0) }

    // ------------------------------------------------------------------ 一个请求的命令缓冲
    final class Job {
        let cb: MTLCommandBuffer
        var enc: MTLComputeCommandEncoder
        var open = true
        var encMs = 0.0, waitMs = 0.0, gpuMs = 0.0
        let tEnc = DispatchTime.now().uptimeNanoseconds

        init(queue: MTLCommandQueue, prefill: [(MTLBuffer, Int)] = []) throws {
            guard let c = queue.makeCommandBuffer() else { throw BoardMaskError("建不了命令缓冲") }
            cb = c
            if !prefill.isEmpty {
                guard let bl = c.makeBlitCommandEncoder() else { throw BoardMaskError("建不了拷贝编码器") }
                for (b, len) in prefill where len > 0 { bl.fill(buffer: b, range: 0..<((len + 3) / 4 * 4), value: 0) }
                bl.endEncoding()
            }
            guard let e = c.makeComputeCommandEncoder() else { throw BoardMaskError("建不了计算编码器") }
            enc = e
        }

        func fill(_ b: MTLBuffer, _ len: Int, _ value: UInt8) throws {
            if open { enc.endEncoding(); open = false }
            guard let bl = cb.makeBlitCommandEncoder() else { throw BoardMaskError("建不了拷贝编码器") }
            bl.fill(buffer: b, range: 0..<((len + 3) / 4 * 4), value: value)
            bl.endEncoding()
            guard let e = cb.makeComputeCommandEncoder() else { throw BoardMaskError("建不了计算编码器") }
            enc = e
            open = true
        }

        func blitCopy(from: MTLBuffer, to: MTLBuffer, size: Int) throws {
            if open { enc.endEncoding(); open = false }
            guard let bl = cb.makeBlitCommandEncoder() else { throw BoardMaskError("建不了拷贝编码器") }
            bl.copy(from: from, sourceOffset: 0, to: to, destinationOffset: 0, size: size)
            bl.endEncoding()
        }

        func end() throws {
            if open { enc.endEncoding(); open = false }
            let t1 = DispatchTime.now().uptimeNanoseconds
            encMs = Double(t1 - tEnc) / 1e6
            cb.commit()
            cb.waitUntilCompleted()
            waitMs = Double(DispatchTime.now().uptimeNanoseconds - t1) / 1e6
            if let e = cb.error { throw BoardMaskError("GPU 出错：\(e)") }
            gpuMs = (cb.gpuEndTime - cb.gpuStartTime) * 1000
        }
    }

    /// 一次调度：buffers 按下标顺序绑定，然后是若干段常量字节（与 board_mask_server.swift 的 run() 相同的顺序）
    private func run(_ job: Job, _ name: String, grid: MTLSize, tg: MTLSize, buffers: [(MTLBuffer, Int)],
                     u: [[UInt32]] = [], u8: [UInt8]? = nil, i32: [[Int32]] = [], f32: [[Float]] = [], threadgroups: Bool = false) {
        let enc = job.enc
        enc.setComputePipelineState(pso[name]!)
        var k = 0
        for (b, off) in buffers { enc.setBuffer(b, offset: off, index: k); k += 1 }
        for a in u { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
        if let b = u8 { b.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
        for a in i32 {
            if a.isEmpty { var z: Int32 = 0; enc.setBytes(&z, length: 4, index: k) } else { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: k) } }
            k += 1
        }
        for a in f32 { a.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: max($0.count, 4), index: k) }; k += 1 }
        if threadgroups { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) } else { enc.dispatchThreads(grid, threadsPerThreadgroup: tg) }
    }

    private let TG2 = MTLSize(width: 32, height: 8, depth: 1)
    private let TG1 = MTLSize(width: 256, height: 1, depth: 1)
    private func grid2() -> MTLSize { MTLSize(width: W, height: Hh, depth: 1) }
    private func grid1() -> MTLSize { MTLSize(width: W * Hh, height: 1, depth: 1) }

    // 二值膨胀（或 invert 时腐蚀）：src 按 setmask 选中 → H → 竖直一步写到 out
    private func morph(_ job: Job, src: (MTLBuffer, Int), setmask: UInt32, e: BMStructElem, zone: (MTLBuffer, Int)?, out: (MTLBuffer, Int),
                       outbit: UInt32, invert: Bool) {
        let e = e.padded
        run(job, "bm_hdist", grid: grid2(), tg: TG2, buffers: [src, B("H")], u: [[UInt32(W), UInt32(Hh), setmask, e.rmax]])
        let P: [UInt32] = [UInt32(W), UInt32(Hh), zone == nil ? 0 : 1, invert ? 1 : 0, outbit, e.r[0], e.r[1], e.r[2], e.off[0], e.off[1], e.off[2]]
        run(job, "bm_vdilate", grid: grid2(), tg: TG2, buffers: [B("H"), zone ?? S("zone"), out], u: [P], i32: [e.tab])
    }

    // 多掩码形态学（board_mask_server.swift 的 morphMulti）
    private func morphMulti(_ job: Job, src: (MTLBuffer, Int), memb: [UInt8], usezone: Bool, zk: BMStructElem, a: BMStructElem, obit: [UInt32],
                            invmask: UInt32, out: (MTLBuffer, Int)) throws {
        let nm = obit.count
        let e = (usezone ? zk : a).padded
        let R = e.rmax
        if R > 254 { throw BoardMaskError("多掩码形态学的结构元半径 \(R) 太大") }
        var mb = memb
        while mb.count < 32 { mb.append(0) }
        run(job, "bm_hdist_multi", grid: grid2(), tg: TG2, buffers: [src, B("H8")], u: [[UInt32(W), UInt32(Hh), R, UInt32(nm)]], u8: mb)
        let P: [UInt32] = [UInt32(W), UInt32(Hh), UInt32(nm), usezone ? 1 : 0, e.r[0], e.r[1], e.r[2], e.off[0], e.off[1], e.off[2], invmask]
            + obit + Array(repeating: 0, count: 8 - nm)
        run(job, "bm_vdilate_multi", grid: grid2(), tg: TG2, buffers: [B("H8"), S("zone"), out], u: [P], i32: [e.tab])
    }

    struct Timing { var gpuMs = 0.0, encMs = 0.0, waitMs = 0.0 }

    // ------------------------------------------------------------------ 各步（与 board_mask_server.swift 的 opA、opA2、opB、opC 相同）
    struct ParamsA {
        var w: Int, h: Int, useROI: Bool, hasClean: Bool
        var zk: BMStructElem, er: BMStructElem, k0: BMStructElem
        var gaussK: [UInt32]                  // GAUSS_K；空表示不在 GPU 上模糊（f 已由调用方填好）
        var hasDetect: Bool
        var dtInt: [UInt32]                   // HV3, DIAG3, LIMIT3, HV5, DIAG5, LONG5, LIMIT5
        var dtF: [Float]                      // scale, 150, 500
    }

    func opA(_ q: ParamsA) throws -> Timing {
        W = q.w; Hh = q.h
        let n = W * Hh
        if n > cap || W < 1 || Hh < 1 { throw BoardMaskError("尺寸超过已分配的容量") }
        useROI = q.useROI ? 1 : 0
        let job = try Job(queue: queue, prefill: [(priv["poss"]!, n), (priv["core"]!, n), (priv["aux"]!, n), (shared["hist"]!, Self.HIST_BYTES)])
        let lab = S("lab")
        if !q.gaussK.isEmpty {
            run(job, "bm_gauss_h", grid: grid2(), tg: TG2, buffers: [S("raw"), B("g16")], u: [[UInt32(W), UInt32(Hh)] + q.gaussK])
            run(job, "bm_gauss_v", grid: grid2(), tg: TG2, buffers: [B("g16"), S("f")], u: [[UInt32(W), UInt32(Hh)] + q.gaussK])
        }
        let u = q.dtInt
        if q.hasDetect {
            run(job, "bm_row_nearest", grid: MTLSize(width: Hh, height: 1, depth: 1), tg: MTLSize(width: 64, height: 1, depth: 1),
                buffers: [S("clean"), B("H")], u: [[UInt32(W), UInt32(Hh), 2]])
            run(job, "bm_block_min", grid: MTLSize(width: W, height: (Hh + 15) / 16, depth: 1), tg: TG2, buffers: [B("H"), B("Hb")],
                u: [[UInt32(W), UInt32(Hh)]])
            run(job, "bm_chamfer_zone", grid: grid2(), tg: TG2, buffers: [B("H"), B("Hb"), S("zone")],
                u: [[UInt32(W), UInt32(Hh), u[0], u[1], u[2]]], f32: [q.dtF])
        } else {
            try job.fill(shared["zone"]!, n, 2)
        }
        run(job, "bm_row_nearest", grid: MTLSize(width: Hh, height: 1, depth: 1), tg: MTLSize(width: 64, height: 1, depth: 1),
            buffers: [lab, B("H")], u: [[UInt32(W), UInt32(Hh), (1 << 3) | (1 << 2) | (1 << 5)]])
        run(job, "bm_block_min", grid: MTLSize(width: W, height: (Hh + 15) / 16, depth: 1), tg: TG2, buffers: [B("H"), B("Hb")],
            u: [[UInt32(W), UInt32(Hh)]])
        run(job, "bm_chamfer_bidx", grid: grid2(), tg: TG2, buffers: [B("H"), B("Hb"), B("bidx")],
            u: [[UInt32(W), UInt32(Hh), u[3], u[4], u[5], u[6]]], f32: [[q.dtF[0]]])
        let members: [[UInt8]] = [[1, 5, 6, 7], [2, 5], [3], [4]]
        var memb1 = [UInt8](repeating: 0, count: 32)
        for (ci, codes) in members.enumerated() { for v in codes { memb1[Int(v)] |= UInt8(1 << ci) } }
        memb1[0] |= 16
        for v in 1..<8 { memb1[v] |= 32 }
        try morphMulti(job, src: lab, memb: memb1, usezone: true, zk: q.zk, a: q.er, obit: [1, 2, 4, 8, 16, 32], invmask: 0, out: B("poss"))
        var memb2 = [UInt8](repeating: 0, count: 32)
        for v in 0..<32 { for (ci, own) in [1, 2, 3, 4].enumerated() where v != own { memb2[v] |= UInt8(1 << ci) } }
        try morphMulti(job, src: lab, memb: memb2, usezone: false, zk: q.zk, a: q.er, obit: [1, 2, 4, 8], invmask: 0xF, out: B("core"))
        if q.hasClean {
            morph(job, src: S("clean"), setmask: 1, e: q.k0, zone: nil, out: B("aux"), outbit: 4, invert: true)
        }
        let ntg = MTLSize(width: (n + Self.PER - 1) / Self.PER, height: 1, depth: 1)
        let hist = shared["hist"]!
        run(job, "bm_hist_colour", grid: ntg, tg: TG1, buffers: [S("f"), B("core"), S("roi"), (hist, 0)],
            u: [[UInt32(n), UInt32(useROI), UInt32(Self.PER)]], threadgroups: true)
        for ch in 0..<3 {
            run(job, "bm_hist_profile", grid: ntg, tg: TG1, buffers: [S("f"), lab, B("aux"), B("bidx"), (hist, Self.HIST_COLOUR * 4)],
                u: [[UInt32(n), UInt32(ch), q.hasClean ? 1 : 0, UInt32(Self.PER)]], threadgroups: true)
        }
        try job.end()
        return Timing(gpuMs: job.gpuMs, encMs: job.encMs, waitMs: job.waitMs)
    }

    func opA2(med2: [Int32], present: UInt32) throws -> Timing {
        let n = W * Hh
        precondition(med2.count == 12)
        let job = try Job(queue: queue)
        let ntg = MTLSize(width: (n + Self.PER - 1) / Self.PER, height: 1, depth: 1)
        run(job, "bm_hist_noise", grid: ntg, tg: TG1, buffers: [S("f"), B("core"), S("roi"), (shared["hist"]!, (Self.HIST_COLOUR + Self.HIST_PROFILE) * 4)],
            u: [[UInt32(n), UInt32(useROI), UInt32(Self.PER), present]], i32: [med2], threadgroups: true)
        try job.end()
        return Timing(gpuMs: job.gpuMs, encMs: job.encMs, waitMs: job.waitMs)
    }

    /// 返回 (用时, region 像素数)
    func opB(P pIn: [UInt32], F: [Float], debug: Bool) throws -> (Timing, Int) {
        let n = W * Hh
        var P = pIn
        precondition(P.count == 15 && F.count == 106)
        P[0] = UInt32(n)
        memset(cnt.contents(), 0, 64)
        let job = try Job(queue: queue)
        run(job, "bm_colour_diff", grid: grid1(), tg: TG1,
            buffers: [S("f"), S("lab"), B("poss"), B("aux"), B("bidx"), S("roi"), B("D"), B("flags"), S("region"), (cnt, 0)], u: [P], f32: [F])
        if debug {
            try job.blitCopy(from: priv["D"]!, to: try debugBuffer("D"), size: 4 * n)
            try job.blitCopy(from: priv["bidx"]!, to: try debugBuffer("bidx"), size: (n + 3) / 4 * 4)
        }
        try job.end()
        let c = cnt.contents().bindMemory(to: UInt32.self, capacity: 16)
        return (Timing(gpuMs: job.gpuMs, encMs: job.encMs, waitMs: job.waitMs), Int(c[0]))
    }

    struct ParamsC {
        var pmode: UInt32, tmode: UInt32, usetroi: UInt32, extmode: UInt32, unknownAll: UInt32
        var halfWin: UInt32
        var lnF: [Float], cF: [Float]
        var gate: BMStructElem, close: BMStructElem, open: BMStructElem
    }

    /// 返回 (用时, n_hidden, n_colour, m_sum)
    func opC(_ q: ParamsC) throws -> (Timing, Int, Int, Int) {
        let n = W * Hh
        memset(cnt.contents(), 0, 64)
        let job = try Job(queue: queue)
        if q.pmode != 0 {
            run(job, "bm_ln", grid: grid1(), tg: TG1, buffers: [S("f"), B("Ln")], u: [[UInt32(n)]], f32: [q.lnF])
            run(job, "bm_hbox", grid: grid2(), tg: TG2, buffers: [S("lab"), B("Ln"), B("hE"), B("hL"), B("hL2")], u: [[UInt32(W), UInt32(Hh), q.halfWin]])
        }
        run(job, "bm_vbox_pattern", grid: grid2(), tg: TG2,
            buffers: [B("hE"), B("hL"), B("hL2"), S("lab"), B("flags"), B("D"), S("ext"), S("tobj"), S("troi"), B("om"), (cnt, 0)],
            u: [[UInt32(W), UInt32(Hh), q.halfWin, q.pmode != 0 ? 1 : 0, q.tmode, q.usetroi]], f32: [q.cF.count == 2 ? q.cF : [0, 0]])
        if q.pmode == 2 {
            morph(job, src: B("om"), setmask: (1 << 2) | (1 << 3) | (1 << 6) | (1 << 7), e: q.gate, zone: nil, out: B("gate"), outbit: 0, invert: false)
        }
        run(job, "bm_assemble", grid: grid1(), tg: TG1,
            buffers: [B("om"), B("gate"), B("flags"), B("poss"), S("ext"), S("roi"), B("occ"), B("unknown")],
            u: [[UInt32(n), q.pmode, q.extmode, q.unknownAll, UInt32(useROI)]])
        morph(job, src: B("occ"), setmask: 2, e: q.close, zone: nil, out: B("t1"), outbit: 0, invert: false)
        morph(job, src: B("t1"), setmask: 1, e: q.close, zone: nil, out: B("t2"), outbit: 0, invert: true)
        morph(job, src: B("t2"), setmask: 1, e: q.open, zone: nil, out: B("t1"), outbit: 0, invert: true)
        morph(job, src: B("t1"), setmask: 2, e: q.open, zone: nil, out: B("t2"), outbit: 0, invert: false)
        run(job, "bm_final", grid: grid1(), tg: TG1, buffers: [B("t2"), B("unknown"), S("roi"), S("m"), S("unk"), (cnt, 8)],
            u: [[UInt32(n), UInt32(useROI)]])
        try job.end()
        let c = cnt.contents().bindMemory(to: UInt32.self, capacity: 16)
        return (Timing(gpuMs: job.gpuMs, encMs: job.encMs, waitMs: job.waitMs), Int(c[0]), Int(c[1]), Int(c[2]))
    }
}
