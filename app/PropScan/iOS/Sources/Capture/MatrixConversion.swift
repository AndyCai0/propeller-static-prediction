import Foundation
import PropScanCore
import simd

/// simd 矩阵 ↔ 帧 header 里的数组。只有 iPhone 端用（ARKit / AVFoundation 给的是 simd 类型）。
enum MatrixConversion {
    /// simd_float3x3 内参 → [fx, fy, cx, cy]。simd 按列存：columns.0 = (fx,0,0)，columns.2 = (cx,cy,1)。
    static func intrinsicsArray(_ m: simd_float3x3) -> [Double] {
        [Double(m.columns.0.x), Double(m.columns.1.y), Double(m.columns.2.x), Double(m.columns.2.y)]
    }

    /// 内参从参考尺寸缩放到目标尺寸（两者视场相同时成立）。
    static func scaleIntrinsics(_ k: [Double], from ref: (Int, Int), to target: (Int, Int)) -> [Double] {
        guard ref.0 > 0, ref.1 > 0, k.count == 4 else { return k }
        let sx = Double(target.0) / Double(ref.0)
        let sy = Double(target.1) / Double(ref.1)
        return [k[0] * sx, k[1] * sy, k[2] * sx, k[3] * sy]
    }

    /// 4x4 列主序展开成 16 个数。
    static func poseArray(_ t: simd_float4x4) -> [Float] {
        var out: [Float] = []
        out.reserveCapacity(16)
        for c in 0..<4 {
            let col = t[c]
            out.append(contentsOf: [col.x, col.y, col.z, col.w])
        }
        return out
    }

    /// 16 个数（列主序）→ simd_float4x4。
    static func pose(from a: [Float]) -> simd_float4x4? {
        guard a.count == 16 else { return nil }
        return simd_float4x4(columns: (
            SIMD4(a[0], a[1], a[2], a[3]),
            SIMD4(a[4], a[5], a[6], a[7]),
            SIMD4(a[8], a[9], a[10], a[11]),
            SIMD4(a[12], a[13], a[14], a[15])
        ))
    }
}

extension CapturedFrame {
    /// header.pose_arkit 还原成 simd 矩阵。
    var pose: simd_float4x4? { header.pose_arkit.flatMap(MatrixConversion.pose(from:)) }
}
