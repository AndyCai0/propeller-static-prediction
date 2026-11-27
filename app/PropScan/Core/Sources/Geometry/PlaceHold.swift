import Foundation

// 稳定后保持（2026-09-25 原型 incremental_reconstruct.py 的 hold_inset、hold_place；第二阶段第三批 C）。
// 最近 K 次输出的估计取中位数，与正在用的值相差超过门槛才换成这个中位数，否则沿用。严格收尾与 noHold 时直接用这次的估计。
// 门槛与理由见 notes/workflow_lab/2026-09-25_height_freeze/REPORT.md §1.3。

public final class StabilityHold {
    public struct Params {
        public var outputs = 3              // --hold-outputs
        public var insetMM = 0.03           // --hold-inset-mm
        public var heightMM = 2.0           // --hold-height-mm
        public var centreMM = 6.0           // --hold-centre-mm（沿展向）
        public var lateralMM = 2.0          // --hold-lateral-mm
        public var dirDeg = 1.0             // --hold-dir-deg
        public var insetFrames = 40         // INSET_FRAMES：估计用的帧满这么多才开始保持偏差
        public var noHold = false
        public init() {}
    }

    public struct Place: Equatable {
        public var h: Double
        public var c: V3
        public var d: V3
        public var REst: Double
    }

    /// 这次 hold_place 的记录（与原型 rec["hold"] 同名的量）
    public struct PlaceRecord {
        public var hRaw: Double
        public var centreRaw: V3
        public var held = false
        public var changed = false
        public var medianDiff: (h: Double, along: Double, lateral: Double, dirDeg: Double)?
        public var used: Place?
        public var REstRaw: Double?
    }

    public var params: Params
    public private(set) var insetHist = [Double]()
    public private(set) var placeHist = [Place]()
    public private(set) var heldInset: Double?
    public private(set) var heldPlace: Place?
    public private(set) var nInsetChanges = 0
    public private(set) var nPlaceChanges = 0

    public init(params: Params = Params()) { self.params = params }

    /// hold_inset(raw, n_vals)
    public func inset(raw: Double, nVals: Int, strict: Bool) -> Double {
        if strict || params.noHold { return raw }
        insetHist.append(raw)
        if insetHist.count < params.outputs || nVals < params.insetFrames {
            heldInset = raw
            return raw
        }
        let cand = NP.median(Array(insetHist.suffix(params.outputs)))
        if heldInset == nil || abs(cand - heldInset!) > params.insetMM {
            heldInset = cand
            nInsetChanges += 1
        }
        return heldInset!
    }

    /// hold_place(loc, h_sup, have_mask)：返回（用的位置、用的高度、记录）。位置里的 R_est 随位置一起换、一起保持。
    public func place(loc: PropFit, hSup: Double, haveMask: Bool, strict: Bool) -> (PropFit, Double, PlaceRecord) {
        let c = loc.centreWorld, d = loc.spanDirWorld
        var rec = PlaceRecord(hRaw: hSup, centreRaw: c)
        if strict || params.noHold || !haveMask { return (loc, hSup, rec) }
        let rEst = loc.REstMM
        placeHist.append(Place(h: hSup, c: c, d: d, REst: rEst))
        let last = Array(placeHist.suffix(params.outputs))
        guard last.count >= params.outputs, let cur = heldPlace else {
            heldPlace = Place(h: hSup, c: c, d: d, REst: rEst)
            return (loc, hSup, rec)
        }
        let hs = NP.median(last.map { $0.h })
        let cs = GMath.medianRows(last.map { $0.c })
        var ds = V3(0, 0, 0)
        for x in last { ds = ds + (GMath.dot(x.d, cur.d) >= 0 ? x.d : -x.d) }      // np.sum(列表, axis=0)：逐项顺序相加
        let ez = V3(0, 0, 1)
        ds = ds - GMath.dot(ds, ez) * ez
        ds = ds / GMath.norm(ds)
        let dh = abs(hs - cur.h)
        let dxy = (cs.x - cur.c.x, cs.y - cur.c.y)
        let dc = abs((dxy.0 * cur.d.x).addingProduct(dxy.1, cur.d.y))              // 沿展向（2 维 ddot）
        let dl = abs((dxy.0 * -cur.d.y).addingProduct(dxy.1, cur.d.x))             // 横向
        let da = PY.degrees(acos(min(1.0, abs(GMath.dot(ds, cur.d)))))
        rec.medianDiff = (dh, dc, dl, da)
        if dh > params.heightMM || dc > params.centreMM || dl > params.lateralMM || da > params.dirDeg {
            heldPlace = Place(h: hs, c: cs, d: ds, REst: NP.median(last.map { $0.REst }))
            nPlaceChanges += 1
            rec.changed = true
        }
        let u = heldPlace!
        rec.held = true
        rec.used = u
        rec.REstRaw = rEst
        var out = loc
        out.centreWorld = u.c
        out.spanDirWorld = u.d
        out.heightAboveTableMM = u.h
        out.REstMM = u.REst
        return (out, u.h, rec)
    }
}
