import Foundation

// 叶素动量方法（静态工况，V = 0）的 Swift 版（2026-10-11）。
// 逐项照 notes/workflow_lab/2026-09-24_bemt_v2/bemt_v2.py（第二版）移植，不依赖 Python 与第三方库：
//   - 每个站位只解入流角 φ 的一个方程 sin²φ = σ′·cn/(4F)，σ′ = Bc/(2πr)；
//   - cl、cd 依赖雷诺数与马赫数，W 依赖切向诱导，每次残差计算内部对 W 做 nInner 次代入；
//   - 求根：在 (1e-4, β − α₀) 上取 nGrid 个点找第一个变号区间，再二分 nBisect 次（与 Python 相同，不用 Brent）；
//   - 修正项与开关、默认值同 Python：Options() = 第一版的行为（切向诱导、叶尖与叶根损失开，Viterna、Snel、CLmax 随雷诺数关）。
// Python 是对所有站位、所有转速一起做 numpy 向量化；这里逐站位标量计算。各站位互不耦合，所以两者是同一套运算，
// 只在求和顺序（numpy 是成对求和）上可能有末位舍入差。
// 系数定义与 UIUC 一致：CT = T/(ρn²D⁴)，CQ = Q/(ρn²D⁵)，CP = 2π·CQ。
// 一致性检验：Core/Tests/run_bemt_check.sh（同一份输入交给 Python 版与本文件，比较 CT、CQ）。

public enum BEMT {
    public static let rho = 1.225          // kg/m³，bemt_v2.RHO
    public static let mu = 1.81e-5         // Pa·s，bemt_v2.MU
    public static let aSound = 340.3       // m/s，bemt_v2.A_SOUND

    /// 翼型参数（bemt_v2.Polar2）。默认值 = 第一版（QPROP 文档示例桨的数值）。
    public struct Polar: Equatable, Codable {
        public var CL0 = 0.50
        public var CL_a = 5.8
        public var CLmin = -0.3
        public var CLmax = 1.2
        public var CD0 = 0.028
        public var CD2u = 0.050
        public var CD2l = 0.020
        public var CLCD0 = 0.5
        public var REref = 70000.0
        public var REexp = -0.7
        public var CDmax = 2.0             // 失速后阻力上限（第一版失速阻力项里的 2；Viterna 的 CDmax）
        public var snel_a = 3.0
        public var snel_n = 2.0
        public var clmax_re_k = 0.1
        public var clmax_floor = 0.6
        public var clmax_ceil = 2.0

        public init() {}

        /// 第二版标定后的“全样本”参数：calib_v2_4p.json 的 full_fit.params（76 支 APC 桨一起标定，CLmax、CD0、CL0、CDmax 四个），
        /// 其余参数取默认值。配 Options.full 使用（标定时第二版全部新项都开）。
        public static let calibratedV2Full: Polar = {
            var p = Polar()
            p.CLmax = 1.1881755002942533
            p.CD0 = 0.02085594703542367
            p.CL0 = 0.4176497558512892
            p.CDmax = 2.498724342611668
            return p
        }()
    }

    /// 各修正项的开关（bemt_v2.Options）。默认值 = 第一版的行为。
    public struct Options: Equatable, Codable {
        public var tangential = true       // (a) 切向诱导
        public var tip_loss = true         // (e) Prandtl 叶尖损失
        public var hub_loss = true         // (e) 叶根损失（桨毂半径 > 0 时）
        public var viterna = false         // (b) 失速后 Viterna–Corrigan 外推
        public var stall_delay = false     // (c) Snel 旋转失速延迟
        public var re_clmax = false        // (d) CLmax 随雷诺数变化
        public var delay_rmax = 1.0        // 失速延迟只用于 r/R ≤ delay_rmax 的站位；1.0 = 全部站位
        public var n_inner = 3

        public init() {}

        /// 第一版的行为（bemt_v2.V1）
        public static let v1 = Options()
        /// 第二版全部新项（bemt_v2.FULL）；标定后的参数都是在这组开关下标出来的
        public static let full: Options = {
            var o = Options()
            o.viterna = true; o.stall_delay = true; o.re_clmax = true
            return o
        }()
    }

    /// 一支桨的几何：截面表（r/R 递增，c/R，β 度）、半径 m、叶片数、桨毂半径比。
    public struct Geometry: Codable {
        public var r_R: [Double]
        public var c_R: [Double]
        public var beta_deg: [Double]
        public var R: Double
        public var B: Double = 2
        public var hub_r_R: Double = 0

        public init(r_R: [Double], c_R: [Double], beta_deg: [Double], R: Double, B: Double = 2, hub_r_R: Double = 0) {
            self.r_R = r_R; self.c_R = c_R; self.beta_deg = beta_deg; self.R = R; self.B = B; self.hub_r_R = hub_r_R
        }
    }

    /// 一个站位的解（bemt_v2 的 detail 输出）。角度单位为弧度，长度 m，速度 m/s。
    public struct Station: Codable {
        public var x: Double               // 站位 r/R（余弦加密的站位格子）
        public var r: Double
        public var c: Double
        public var beta: Double
        public var weight: Double          // 梯形积分权重，m
        public var converged: Bool         // 找到变号区间且 β − α₀ > 1e-4（Python 的 converged）；不收敛的站位不计入推力与扭矩
        public var phi: Double             // 入流角
        public var alpha: Double           // 迎角 = β − φ
        public var F: Double               // 叶尖、叶根损失系数
        public var W: Double               // 合速度
        public var Re: Double
        public var cl: Double
        public var cd: Double
        public var stalled: Bool           // 线性升力超出 [CLmin, CLmax]
        public var dT_dr: Double           // N/m（全部叶片）
        public var dQ_dr: Double           // N·m/m
        public var v: Double               // 轴向诱导速度 W·sinφ
        public var u: Double               // 切向诱导速度 Ωr − W·cosφ
        public var residual: Double
    }

    /// 一个转速的结果。
    public struct Result: Codable {
        public var rpm: Double
        public var CT: Double
        public var CQ: Double
        public var CP: Double              // 2π·CQ
        public var thrustN: Double
        public var torqueNm: Double
        public var powerW: Double          // Q·Ω
        public var stalledFraction: Double // 收敛站位里失速站位的比例（Python 的 stalled_fraction）
        public var nConverged: Int
        public var stations: [Station]

        public var thrustGram: Double { thrustN / 9.80665 * 1000 }
    }

    // MARK: - 升阻力（bemt_v2.clcd，逐站位标量）

    /// 返回 cl、cd、是否失速（线性升力超出 [CLmin, CLmax]）。x 只在 delay_rmax < 1 时用到。
    public static func clcd(_ p: Polar, _ opt: Options, alpha: Double, Re: Double, mach: Double, c_r: Double, x: Double?) -> (cl: Double, cd: Double, stalled: Bool) {
        let m = min(mach, 0.9)
        let bpg = max(1.0 - m * m, 0.19).squareRoot()
        let Reg = max(Re, 1e3)
        let clmax = opt.re_clmax ? min(max(p.CLmax * pow(Reg / p.REref, p.clmax_re_k), p.clmax_floor), p.clmax_ceil) : p.CLmax
        let clLin = (p.CL0 + p.CL_a * alpha) / bpg
        var cl = min(max(clLin, p.CLmin), clmax)
        let hi = clLin > clmax
        let lo = clLin < p.CLmin
        let cd2 = cl > p.CLCD0 ? p.CD2u : p.CD2l
        let dcl = cl - p.CLCD0
        var cd = (p.CD0 + cd2 * (dcl * dcl)) * pow(Reg / p.REref, p.REexp)
        let aCd0 = (p.CLCD0 - p.CL0) / p.CL_a
        if !opt.viterna {
            // 第一版：cl 截在 CLmax，cd 另加 CDmax·sin²(α − α_CD0)
            if hi || lo { let s = sin(alpha - aCd0); cd = cd + p.CDmax * (s * s) }
        } else {
            if lo { let s = sin(alpha - aCd0); cd = cd + p.CDmax * (s * s) }
            // Viterna–Corrigan：α_s 取线性升力达到 CLmax 的迎角，CL_s = CLmax，CD_s = 该处的剖面阻力（此时 cd 就是它）
            let aS = max((clmax * bpg - p.CL0) / p.CL_a, 1.0 * (Double.pi / 180))
            let sa = sin(aS), ca = cos(aS)
            let A2 = (clmax - p.CDmax * sa * ca) * sa / (ca * ca)
            let B2 = (cd - p.CDmax * (sa * sa)) / ca
            let aa = min(max(alpha, aS), 89.0 * (Double.pi / 180))
            let sA = sin(aa), cA = cos(aa)
            let clV = 0.5 * p.CDmax * sin(2.0 * aa) + A2 * (cA * cA) / sA
            let cdV = p.CDmax * (sA * sA) + B2 * cA
            if hi { cl = clV; cd = cdV }
        }
        if opt.stall_delay {
            // Snel：cl_3D = cl_2D + f·(cl_lin − cl_2D)，f = min(a·(c/r)ⁿ, 1)，只改升力。n = 2 时 numpy 的 ** 走平方，这里同样直接相乘
            let crn = p.snel_n == 2.0 ? c_r * c_r : pow(c_r, p.snel_n)
            var f = min(p.snel_a * crn, 1.0)
            if let x, opt.delay_rmax < 1.0 { f = x <= opt.delay_rmax ? f : 0.0 }
            if hi { cl = cl + f * (clLin - cl) }
        }
        return (cl, cd, hi || lo)
    }

    // MARK: - 站位与积分权重（bemt_v2.station_grid）

    /// np.interp：xp 递增；x 在范围外取端点值。
    static func interp(_ x: Double, _ xp: [Double], _ fp: [Double]) -> Double {
        let n = xp.count
        if x > xp[n - 1] { return fp[n - 1] }
        if x < xp[0] { return fp[0] }
        // 找 j：xp[j] ≤ x < xp[j+1]（x = xp[n-1] 时 j = n-1）
        var lo = 0, hi = n
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if xp[mid] <= x { lo = mid } else { hi = mid }
        }
        let j = lo
        if j == n - 1 || xp[j] == x { return fp[j] }
        let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j])
        return slope * (x - xp[j]) + fp[j]
    }

    /// 与 bemt_v2.station_grid 相同：余弦加密两端，梯形积分权重。
    /// 下限 = max(最内站位, 0.15, 桨毂 + 0.02)，上限 = min(最外站位, 0.995)：最外有值站位以外不计入。
    /// 返回 x（r/R）、c（m）、β（rad）、权重（m）。
    public static func stationGrid(_ g: Geometry, nStations: Int = 40, rLo: Double? = nil, rHi: Double = 0.995)
        -> (x: [Double], c: [Double], beta: [Double], w: [Double]) {
        let rr = g.r_R
        let lo = rLo ?? max(max(rr.min() ?? 0, 0.15), g.hub_r_R + 0.02)
        let hi = min(rr.max() ?? 0, rHi)
        let S = nStations
        let step = Double.pi / Double(S - 1)                      // np.linspace(0, π, S)
        var xs = [Double](repeating: 0, count: S), cs = xs, bs = xs, w = xs
        for i in 0..<S {
            let th = i == S - 1 ? Double.pi : Double(i) * step
            xs[i] = lo + (hi - lo) * 0.5 * (1.0 - cos(th))
            cs[i] = interp(xs[i], rr, g.c_R) * g.R
            bs[i] = interp(xs[i], rr, g.beta_deg) * (Double.pi / 180)
        }
        for i in 0..<(S - 1) {
            let d = xs[i + 1] * g.R - xs[i] * g.R
            w[i] += 0.5 * d
            w[i + 1] += 0.5 * d
        }
        return (xs, cs, bs, w)
    }

    // MARK: - 一个站位的求解（bemt_v2.Batch 的 _F、_state、_res、solve）

    private struct StationCtx {
        let r, c, beta, R, B, rhub, omega, sigmaP, c_r, x: Double
        let p: Polar
        let opt: Options
        let rho, mu: Double

        func lossF(_ phi: Double) -> Double {
            if !opt.tip_loss { return 1.0 }
            let s = max(abs(sin(phi)), 1e-6)
            let fTip = B / 2.0 * (R - r) / (r * s)
            var F = 2.0 / Double.pi * acos(min(1.0, exp(-fTip)))
            if opt.hub_loss {
                let has = rhub > 0 && r > rhub
                let rh = rhub > 0 ? rhub : 1.0
                let fHub = B / 2.0 * (r - rh) / (rh * s)
                F = F * (has ? 2.0 / Double.pi * acos(min(1.0, exp(-abs(fHub)))) : 1.0)
            }
            return max(F, 1e-4)
        }

        struct State { var F, alpha, W, Re, cl, cd, cn, ct: Double; var stalled: Bool }

        func state(_ phi: Double) -> State {
            let F = lossF(phi)
            let alpha = beta - phi
            let cph = cos(phi), sph = sin(phi)
            var W = omega * r / max(cph, 1e-6)
            let nIt = opt.tangential ? opt.n_inner : 1
            var Re = 0.0, cl = 0.0, cd = 0.0, cn = 0.0, ct = 0.0, stl = false
            for _ in 0..<nIt {
                Re = rho * W * c / mu
                (cl, cd, stl) = BEMT.clcd(p, opt, alpha: alpha, Re: Re, mach: W / BEMT.aSound, c_r: c_r, x: x)
                cn = cl * cph - cd * sph
                ct = cl * sph + cd * cph
                if opt.tangential {
                    let uW = sigmaP * ct / (4.0 * F * max(sph, 1e-6))
                    W = omega * r / max(cph + uW, 1e-6)
                }
            }
            return State(F: F, alpha: alpha, W: W, Re: Re, cl: cl, cd: cd, cn: cn, ct: ct, stalled: stl)
        }

        func res(_ phi: Double) -> Double {
            let s = state(phi)
            let sp = sin(phi)
            return sp * sp - sigmaP * s.cn / (4.0 * s.F)
        }
    }

    /// numpy 的 sign：NaN 给 NaN（与任何值比较都不等）
    @inline(__always) private static func npSign(_ v: Double) -> Double { v > 0 ? 1 : (v < 0 ? -1 : (v == 0 ? 0 : .nan)) }

    /// 一支桨、一个转速。与 bemt_v2.solve_one(…, p, opt) 对应。
    public static func solve(_ g: Geometry, rpm: Double, polar p: Polar = Polar(), options opt: Options = .v1,
                             rho: Double = BEMT.rho, mu: Double = BEMT.mu,
                             nStations: Int = 40, nGrid: Int = 48, nBisect: Int = 40) -> Result {
        let (xs, cs, bs, ws) = stationGrid(g, nStations: nStations)
        let omega = rpm * 2 * Double.pi / 60
        let n = rpm / 60
        let D = 2 * g.R
        let rhub = g.hub_r_R * g.R
        let phiMax = 89.0 * (Double.pi / 180)
        var stations = [Station]()
        stations.reserveCapacity(nStations)
        var T = 0.0, Q = 0.0
        var nOK = 0, nStall = 0
        for i in 0..<nStations {
            let r = xs[i] * g.R
            let ctx = StationCtx(r: r, c: cs[i], beta: bs[i], R: g.R, B: g.B, rhub: rhub, omega: omega,
                                 sigmaP: g.B * cs[i] / (2 * Double.pi * r), c_r: cs[i] / r, x: r / g.R,
                                 p: p, opt: opt, rho: rho, mu: mu)
            // 找第一个变号区间：(1e-4, min(β − α₀, 89°)) 上 nGrid 个点；α₀ = −CL0/CL_a
            let lo0 = 1e-4
            var hi0 = min(bs[i] + p.CL0 / p.CL_a, phiMax)
            let valid = hi0 > lo0
            if !valid { hi0 = lo0 + 1e-3 }
            var found = false
            var blo = Double.nan, bhi = Double.nan, floB = Double.nan
            var tPrev = 0.0
            var fPrev = ctx.res(lo0)
            for gi in 1..<nGrid {
                let t = Double(gi) / Double(nGrid - 1)
                let phi = lo0 + (hi0 - lo0) * t
                let f = ctx.res(phi)
                if fPrev * f <= 0 {
                    blo = lo0 + (hi0 - lo0) * tPrev; bhi = phi; floB = fPrev
                    found = true
                    break                                          // Python 继续算完网格，但只记第一个变号区间，结果相同
                }
                fPrev = f; tPrev = t
            }
            let ok = found && valid
            // 二分（不收敛的站位 Python 也照样在 (0.1, 0.2) 上二分，只用于诊断输出，这里照做）
            var a = ok ? blo : 0.1, b = ok ? bhi : 0.2, fa = ok ? floB : -1.0
            for _ in 0..<nBisect {
                let m = 0.5 * (a + b)
                let fm = ctx.res(m)
                if npSign(fm) == npSign(fa) { a = m; fa = fm } else { b = m }
            }
            let phi = 0.5 * (a + b)
            let s = ctx.state(phi)
            let q = 0.5 * rho * (s.W * s.W) * g.B * cs[i]
            let dT = ok ? q * s.cn : 0.0
            let dQ = ok ? q * s.ct * r : 0.0
            T += dT * ws[i]
            Q += dQ * ws[i]
            if ok { nOK += 1; if s.stalled { nStall += 1 } }
            let sp = sin(phi)
            stations.append(Station(x: xs[i], r: r, c: cs[i], beta: bs[i], weight: ws[i], converged: ok, phi: phi, alpha: s.alpha,
                                    F: s.F, W: s.W, Re: s.Re, cl: s.cl, cd: s.cd, stalled: s.stalled, dT_dr: dT, dQ_dr: dQ,
                                    v: s.W * sp, u: omega * r - s.W * cos(phi), residual: sp * sp - ctx.sigmaP * s.cn / (4.0 * s.F)))
        }
        let CT = T / (rho * (n * n) * pow(D, 4))
        let CQ = Q / (rho * (n * n) * pow(D, 5))
        return Result(rpm: rpm, CT: CT, CQ: CQ, CP: 2 * Double.pi * CQ, thrustN: T, torqueNm: Q, powerW: Q * omega,
                      stalledFraction: Double(nStall) / Double(max(nOK, 1)), nConverged: nOK, stations: stations)
    }

    /// 多个转速。
    public static func solve(_ g: Geometry, rpms: [Double], polar p: Polar = Polar(), options opt: Options = .v1,
                             rho: Double = BEMT.rho, mu: Double = BEMT.mu) -> [Result] {
        rpms.map { solve(g, rpm: $0, polar: p, options: opt, rho: rho, mu: mu) }
    }

    // MARK: - 截面表 → 几何

    /// 从截面表取出 c/R、β 都有值的行（bemt_1004_11x9.py 的 geom()：缺值站位整行去掉，中间缺的由两侧线性插值，
    /// 两端缺的不计入积分范围），按 r/R 排序。有值站位少于 2 个时返回 nil。
    public static func geometry(rows: [(r_R: Double, c_R: Double?, beta: Double?)], R: Double, B: Double = 2, hub_r_R: Double = 0) -> Geometry? {
        let ok = rows.compactMap { row -> (Double, Double, Double)? in
            guard let c = row.c_R, let b = row.beta, c.isFinite, b.isFinite else { return nil }
            return (row.r_R, c, b)
        }.sorted { $0.0 < $1.0 }
        guard ok.count >= 2 else { return nil }
        return Geometry(r_R: ok.map { $0.0 }, c_R: ok.map { $0.1 }, beta_deg: ok.map { $0.2 }, R: R, B: B, hub_r_R: hub_r_R)
    }
}
