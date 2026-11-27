import Foundation
import simd

// 正面朝上、反面朝上两次采集的桨坐标系对齐（2026-10-11，Mac 端三维预览用）。
//
// 几何关系（两次各自的桨坐标系都由重建器按同一规则定，见 ReconSteps.propFromTable、shiftPropFrame）：
//   X = 桌面法向朝上，Z = 展向（正负由粗外形主方向定，两次之间不一定对应），Y = Z × X（右手系），
//   原点在两叶尖中点、桌面坐标系 z = 0；桨的中间平面在 X = m（垫高时 m = planeBelow = 15 mm，贴桌时 6 mm，sections_3d.json 的 mid_plane_x_mm）。
// 翻面是把桨绕它中间平面里的一条水平轴转 180°。两叶尖中点在这条轴上，所以原点对应原点（高度按中间平面对称）；推力轴反向：
//   x_正 = m_正 + m_反 − x_反。
// 轴沿展向还是沿横向，取决于翻的方式与两次各自展向的正负，两种都是转动（不是镜像），桨的手性不变：
//   绕展向翻（flipSpan）：  y_正 = −y_反，z_正 = z_反   → 反面的 A 叶对正面的 A 叶
//   绕横向翻（flipLateral）：y_正 =  y_反，z_正 = −z_反 → 反面的 A 叶对正面的 B 叶
// 两者相差绕推力轴转 180°，对两叶完全相同的桨分不出来，要靠两叶的实际差别（两叶尖长短、弦线位置）判断，所以两种都算、取残差小的。
// 另算“同一面朝上”的两种（不变、绕推力轴转 180°）作对照：若它们的残差明显更小，说明这两次可能是同一面。
//
// 核对用的小幅配准：按上面的变换把反面各站各叶的两端点换到正面坐标系，同一站同一叶两端按距离配对（两种配法取平方和小的），
// 再用这些点对求一次最小二乘刚体变换（Horn 四元数法），去掉残差大于 max(3 × 中位, 2 mm) 的点对后再求一次。
// 汇报配准前（只用几何变换）与配准后的残差，以及配准修正量（转角、平移）。修正量大说明几何变换的前提（例如中间平面高度）不对。

public struct Rigid3 {
    public var R: simd_double3x3
    public var t: SIMD3<Double>
    public static let identity = Rigid3(R: matrix_identity_double3x3, t: .zero)
    public init(R: simd_double3x3, t: SIMD3<Double>) { self.R = R; self.t = t }
    @inline(__always) public func apply(_ p: SIMD3<Double>) -> SIMD3<Double> { R * p + t }
    /// 先 self 再 b：b ∘ self
    public func then(_ b: Rigid3) -> Rigid3 { Rigid3(R: b.R * R, t: b.R * t + b.t) }
    public var angleDeg: Double {
        let tr = R[0, 0] + R[1, 1] + R[2, 2]
        return acos(max(-1, min(1, (tr - 1) / 2))) * 180 / .pi
    }
}

public enum FaceHypothesis: String, CaseIterable {
    case flipSpan = "flip_about_span"            // 翻面，绕展向：A 对 A
    case flipLateral = "flip_about_lateral"      // 翻面，绕横向：A 对 B
    case same = "same_face"                      // 同一面（对照）
    case sameSwapped = "same_face_swapped"       // 同一面、绕推力轴转 180°（对照）

    public var isFlip: Bool { self == .flipSpan || self == .flipLateral }
    public var text: String {
        switch self {
        case .flipSpan: return "翻面（绕展向，A 叶对 A 叶）"
        case .flipLateral: return "翻面（绕横向，A 叶对 B 叶）"
        case .same: return "同一面朝上（对照）"
        case .sameSwapped: return "同一面朝上、转半圈（对照）"
        }
    }

    /// 几何变换：反面坐标 → 正面坐标。mF、mB 是两次的中间平面高度。
    public func geometric(mFront mF: Double, mBack mB: Double) -> Rigid3 {
        switch self {
        case .flipSpan: return Rigid3(R: simd_double3x3(diagonal: SIMD3(-1, -1, 1)), t: SIMD3(mF + mB, 0, 0))
        case .flipLateral: return Rigid3(R: simd_double3x3(diagonal: SIMD3(-1, 1, -1)), t: SIMD3(mF + mB, 0, 0))
        case .same: return .identity
        case .sameSwapped: return Rigid3(R: simd_double3x3(diagonal: SIMD3(1, -1, -1)), t: SIMD3(mF - mB, 0, 0))
        }
    }
}

public struct FaceAlignResult {
    public var hypothesis: FaceHypothesis
    public var geometric: Rigid3                 // 只按几何关系
    public var refined: Rigid3                   // 几何变换之后再加配准修正
    public var nPairs = 0                        // 用到的点对数（每站每叶两端各一对）
    public var nInliers = 0
    public var rmsBeforeMM = Double.nan, medianBeforeMM = Double.nan
    public var rmsAfterMM = Double.nan, medianAfterMM = Double.nan
    public var correctionDeg = Double.nan        // 配准修正的转角
    public var correctionShiftMM = Double.nan    // 配准修正在原点处的平移
    /// 反面的叶 → 正面的叶
    public var bladeMap: [String: String] = [:]
}

public enum FaceAlign {
    /// 参与配准的站：r/R 0.25–0.95，两次都由边界线求出、外包区域闭合。
    public static var rRange = (0.25, 0.95)

    struct Pair { var f: SIMD3<Double>; var b: SIMD3<Double> }

    /// 按假设 h 配点对：反面端点先经 T 换到正面坐标系，再与同站同叶的正面端点按距离配对。
    static func pairs(front: Sections3D, back: Sections3D, T: Rigid3) -> [Pair] {
        var out = [Pair]()
        for eb in back.ends where eb.fromEdges && !eb.open && eb.r_R >= rRange.0 - 1e-9 && eb.r_R <= rRange.1 + 1e-9 {
            let p = T.apply(eb.p), q = T.apply(eb.q)
            let blade = p.z >= 0 ? "A" : "B"                     // 换过来之后按 Z 的正负对上正面的叶
            guard let ef = front.end(eb.r_R, blade), ef.fromEdges, !ef.open else { continue }
            let a = simd_distance_squared(p, ef.p) + simd_distance_squared(q, ef.q)
            let b = simd_distance_squared(p, ef.q) + simd_distance_squared(q, ef.p)
            if a <= b {
                out.append(Pair(f: ef.p, b: eb.p)); out.append(Pair(f: ef.q, b: eb.q))
            } else {
                out.append(Pair(f: ef.q, b: eb.p)); out.append(Pair(f: ef.p, b: eb.q))
            }
        }
        return out
    }

    /// 最小二乘刚体变换 b → f（Horn 1987 的单位四元数法：4×4 对称阵最大特征值的特征向量，Jacobi 迭代求）。
    public static func horn(_ ps: [(f: SIMD3<Double>, b: SIMD3<Double>)]) -> Rigid3 {
        guard ps.count >= 3 else { return .identity }
        var cf = SIMD3<Double>.zero, cb = SIMD3<Double>.zero
        for p in ps { cf += p.f; cb += p.b }
        cf /= Double(ps.count); cb /= Double(ps.count)
        var S = [[Double]](repeating: [0, 0, 0], count: 3)        // S[i][j] = Σ b_i f_j（去中心）
        for p in ps {
            let a = p.b - cb, c = p.f - cf
            for i in 0..<3 { for j in 0..<3 { S[i][j] += a[i] * c[j] } }
        }
        let (Sxx, Sxy, Sxz, Syx, Syy, Syz, Szx, Szy, Szz) = (S[0][0], S[0][1], S[0][2], S[1][0], S[1][1], S[1][2], S[2][0], S[2][1], S[2][2])
        var N: [[Double]] = [
            [Sxx + Syy + Szz, Syz - Szy, Szx - Sxz, Sxy - Syx],
            [Syz - Szy, Sxx - Syy - Szz, Sxy + Syx, Szx + Sxz],
            [Szx - Sxz, Sxy + Syx, -Sxx + Syy - Szz, Syz + Szy],
            [Sxy - Syx, Szx + Sxz, Syz + Szy, -Sxx - Syy + Szz]]
        var V: [[Double]] = (0..<4).map { i in (0..<4).map { $0 == i ? 1.0 : 0.0 } }
        for _ in 0..<60 {                                         // 循环 Jacobi
            var off = 0.0
            for i in 0..<4 { for j in (i + 1)..<4 { off += N[i][j] * N[i][j] } }
            if off < 1e-22 { break }
            for p in 0..<4 {
                for q in (p + 1)..<4 where abs(N[p][q]) > 1e-300 {
                    let theta = (N[q][q] - N[p][p]) / (2 * N[p][q])
                    let t = (theta >= 0 ? 1.0 : -1.0) / (abs(theta) + (theta * theta + 1).squareRoot())
                    let c = 1 / (t * t + 1).squareRoot(), s = t * c
                    for k in 0..<4 {
                        let a = N[k][p], b = N[k][q]
                        N[k][p] = c * a - s * b; N[k][q] = s * a + c * b
                    }
                    for k in 0..<4 {
                        let a = N[p][k], b = N[q][k]
                        N[p][k] = c * a - s * b; N[q][k] = s * a + c * b
                    }
                    for k in 0..<4 {
                        let a = V[k][p], b = V[k][q]
                        V[k][p] = c * a - s * b; V[k][q] = s * a + c * b
                    }
                }
            }
        }
        var best = 0
        for i in 1..<4 where N[i][i] > N[best][best] { best = i }
        let q = simd_quatd(ix: V[1][best], iy: V[2][best], iz: V[3][best], r: V[0][best]).normalized
        let R = simd_double3x3(q)
        return Rigid3(R: R, t: cf - R * cb)
    }

    static func stats(_ d: [Double]) -> (rms: Double, median: Double) {
        guard !d.isEmpty else { return (.nan, .nan) }
        return ((d.map { $0 * $0 }.reduce(0, +) / Double(d.count)).squareRoot(), NP.median(d))
    }

    /// 一种假设：几何变换、配点、配准两轮（第二轮去掉离群点对）。
    public static func evaluate(front: Sections3D, back: Sections3D, hypothesis h: FaceHypothesis) -> FaceAlignResult {
        let mF = front.frame.mid_plane_x_mm ?? 15, mB = back.frame.mid_plane_x_mm ?? 15
        let G = h.geometric(mFront: mF, mBack: mB)
        var r = FaceAlignResult(hypothesis: h, geometric: G, refined: G)
        var ps = pairs(front: front, back: back, T: G)
        r.nPairs = ps.count
        guard ps.count >= 6 else { return r }
        let before = ps.map { simd_distance(G.apply($0.b), $0.f) }
        (r.rmsBeforeMM, r.medianBeforeMM) = stats(before)
        // 第 1 轮：全部点对
        var T = G.then(horn(ps.map { ($0.f, G.apply($0.b)) }))
        // 配准后两端可能换了配法，按新变换重配一次
        ps = pairs(front: front, back: back, T: T)
        T = G.then(horn(ps.map { ($0.f, G.apply($0.b)) }))
        // 第 2 轮：去掉离群点对
        let d1 = ps.map { simd_distance(T.apply($0.b), $0.f) }
        let lim = max(3 * NP.median(d1), 2.0)
        let keep = zip(ps, d1).filter { $0.1 <= lim }.map { $0.0 }
        if keep.count >= 6 { T = G.then(horn(keep.map { ($0.f, G.apply($0.b)) })) }
        r.nInliers = keep.count
        r.refined = T
        r.nPairs = ps.count
        (r.rmsAfterMM, r.medianAfterMM) = stats(ps.map { simd_distance(T.apply($0.b), $0.f) })
        // 修正量 = 配准后 ∘ 几何的逆：只看转角与原点的位移
        let corr = Rigid3(R: T.R * G.R.transpose, t: T.t - T.R * G.R.transpose * G.t)
        r.correctionDeg = corr.angleDeg
        r.correctionShiftMM = simd_length(corr.t)
        let a = G.apply(SIMD3(0, 0, 1)).z
        r.bladeMap = a > 0 ? ["A": "A", "B": "B"] : ["A": "B", "B": "A"]
        return r
    }

    /// 四种假设都算；best 一般是两种翻面里配准后中位残差小的那种。
    /// 只有“同一面”的最好结果比翻面的最好结果小一半以上时才改用同一面（这时两次多半是同一面朝上采的，界面上要提示核对）。
    public static func solve(front: Sections3D, back: Sections3D) -> (best: FaceAlignResult, all: [FaceAlignResult]) {
        let all = FaceHypothesis.allCases.map { evaluate(front: front, back: back, hypothesis: $0) }
        func key(_ r: FaceAlignResult) -> Double { r.medianAfterMM.isNaN ? .infinity : r.medianAfterMM }
        let flip = all.filter { $0.hypothesis.isFlip }.min { key($0) < key($1) }!
        let same = all.filter { !$0.hypothesis.isFlip }.min { key($0) < key($1) }!
        return (key(same) < 0.5 * key(flip) ? same : flip, all)
    }
}
