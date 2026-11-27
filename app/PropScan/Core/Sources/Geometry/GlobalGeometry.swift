import Foundation

// 每次输出的全局几何（移植清单第 15 项；2026-09-25，第二阶段第三批 C）。
// 调用顺序与 tools/incremental_reconstruct.py output() 第 740–855 行相同（板位姿、运动模糊、关注点之后，到支撑物半径为止）：
// 找桨用的帧 → 找桨（板判据，找不到时颜色判据）→ 毂顶（LiDAR）→ 求桨高的帧与掩码搜索 → 稳定后保持 → 桨的桌面系 T_tw2 →
// 最终选帧 → 范围与裁剪带 →（Vision 分割由调用方做）→ 支撑物半径。
// 需要画面的三样由调用方给（带缓存）：找桨取点（清单第 13 项）、求桨高的板判据掩码（第 14 项）、Vision 掩码（第 9 项）。
// 不是线程安全的：与 HubDepthStore 放在同一个串行队列上用。

public final class GlobalGeometry {
    public struct Params {
        public var RNominal: Double?                // 标称半径（mm）；型号不知道时 nil
        public var onTable = false                  // --on-table
        public var propHeightMM: Double?            // --prop-height-mm（指定桨高）
        public var supportRadiusMM: Double?         // --support-radius-mm（指定支撑物半径）
        public var minElevation: Double? = 15.0     // --min-elevation
        public var maxFrames = 120                  // --max-frames
        public var maxBlurPx = 8.0                  // --max-blur-px
        public var viewBinDeg = (10.0, 8.0)         // --view-bin-deg
        public var outlineHalf: (Double, Double)?   // iPad 外形半尺寸（mm），板模式求桨高只数外形以内的点
        public var colourFallback = true            // 板判据找不到桨时改用颜色判据（颜色判据的取点要调用方能给）
        public var heightSearchThreads = 1          // 桨高搜索各候选高度并行的线程数（1 为逐个算；结果相同）
        public var updateHubAnchor = true           // 按掩码求出桨高时，把掩码定的桨心交给 hubStore.setAnchor（回放核对时由调用方自己给）
        public init() {}
    }

    public static let planeBelow = 15.0             // PLANE_BELOW
    public static let n = V3(0, 0, 1)               // 板模式：桌面就是板面
    public static let p0 = V3(0, 0, 0)

    /// 调用方给的三样。返回的顺序要与帧的顺序相同（没有结果的帧不列）。
    public struct Providers {
        /// 找桨取点：(帧, 判据 "board"/"chroma"/"saturation", 搜索中心) → 各帧两端
        public var picks: (_ idx: [Int], _ method: String, _ centreGuess: V3) -> [PropPick]
        /// 求桨高用的板判据掩码：(帧, 裁剪带世界点, 毂的位置, 外扩像素) → 各帧掩码
        public var heightMasks: (_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int) -> [(k: Int, m: PackedMask)]
        /// Vision 掩码：(帧, 裁剪带, 毂, 外扩像素, "band"/"tall") → 各帧掩码；Vision 不可用时 nil
        public var vision: (_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int, _ kind: String) -> [(k: Int, m: PackedMask)]?
        public init(picks: @escaping (_ idx: [Int], _ method: String, _ centreGuess: V3) -> [PropPick],
                    heightMasks: @escaping (_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int) -> [(k: Int, m: PackedMask)],
                    vision: @escaping (_ idx: [Int], _ ringW: [V3], _ hubW: V3, _ margin: Int, _ kind: String) -> [(k: Int, m: PackedMask)]?) {
            self.picks = picks; self.heightMasks = heightMasks; self.vision = vision
        }
    }

    /// 每帧不变的量（帧头）
    public struct FrameInfo {
        public var K: (Double, Double, Double, Double)
        public var rgbSize: (Int, Int)
        public var depthSize: (Int, Int)
        public init(K: (Double, Double, Double, Double), rgbSize: (Int, Int), depthSize: (Int, Int)) {
            self.K = K; self.rgbSize = rgbSize; self.depthSize = depthSize
        }
    }

    public struct Support {
        public var radiusMM: Double?
        public var zTopMM: Double
        public var zBottomMM: Double
        public var forced: Bool
        public var radiusMeasuredMM: Double?
    }

    /// 范围与裁剪带（output() 第 783–797 行），世界点
    public struct Crops {
        public var halfLen: Double, halfWid: Double, zMid: Double
        public var roiPoly: [(Double, Double)]
        public var visionPoly: [(Double, Double)]
        public var visionZ: (Double, Double)
        public var visionMargin: Int
        public var vringW: [V3]
        public var hubW: V3
        public var ringW: [V3]
        public var coreW: [V3]
        public var tallW: [V3]?
    }

    public enum Stage: String {
        case noProp = "no_prop", tooFewViewsSelected = "too_few_views_selected", visionUnavailable = "vision_unavailable", ready
    }

    public struct Output {
        public var stage: Stage = .noProp
        public var sharpFirst: [Int] = []
        public var locIdx: [Int] = []
        public var hPhoneUsed: Double?
        public var located: PropFit?          // 找桨的直接结果
        public var hCons = 0.0
        public var hub: HubDepthStore.Result?
        public var TProbe: Mat4?
        public var idxH: [Int] = []
        public var height: HeightByMasksResult?
        public var hold: StabilityHold.PlaceRecord?
        public var loc: PropFit?              // 保持之后用的位置
        public var hSup = 0.0
        public var REst = 0.0
        public var support: Support?
        public var hHull = 30.0
        public var Ttw2: Mat4?
        public var ok2: [Int] = []
        public var idx: [Int] = []
        public var selectInfo: FrameSelection.SelectInfo?
        public var RCov = 0.0
        public var RRoi = 0.0                       // 分割范围与粗外形范围的半径（找位置得的与标称中较大的，2026-10-10）
        public var locateExtent: PropLocate.Extent?  // 定高后由找位置各帧两端重求的半径与桨心（2026-10-10 任务 J）
        public var crops: Crops?
        public var sideFrames: [Int] = []
        public var supportWidths: [Double] = []
        /// 分项用时（秒）：不含调用方给的取点、掩码、Vision
        public var timings: [(String, Double)] = []
        public var providerSeconds: [(String, Double)] = []
    }

    public var params: Params
    public let hold: StabilityHold
    public let hubStore: HubDepthStore

    public init(params: Params, hold: StabilityHold = StabilityHold(), hubStore: HubDepthStore = HubDepthStore()) {
        self.params = params; self.hold = hold; self.hubStore = hubStore
    }

    @inline(__always) static func now() -> UInt64 { DispatchTime.now().uptimeNanoseconds }

    /// 一次输出。poses：这次输出时各帧的（板）世界位姿（补帧之后）；blur：运动模糊（像素）；centre：关注点；
    /// hPhone：手机端桨高（这时已有才传）；strict：严格收尾（不保持）。
    public func run(ok: [Int], poses: [Mat4?], frames: [FrameInfo], blur: [Double], centre: V3, hPhone: Double?, strict: Bool,
                    providers P: Providers) -> Output {
        var out = Output()
        let n = GlobalGeometry.n, p0 = GlobalGeometry.p0
        let a = params
        var t = GlobalGeometry.now()
        var prov = 0.0
        func lap(_ name: String) {
            let s = GlobalGeometry.now()
            out.timings.append((name, Double(s - t) / 1e9 - prov))
            prov = 0
            t = s
        }
        func timedProvider<T>(_ name: String, _ f: () -> T) -> T {
            let s = GlobalGeometry.now()
            let r = f()
            let dt = Double(GlobalGeometry.now() - s) / 1e9
            prov += dt
            out.providerSeconds.append((name, dt))
            return r
        }
        let Kf: (Int) -> (Double, Double, Double, Double) = { frames[$0].K }
        let Kl = frames.map { $0.K }
        let sizeF: (Int) -> (Int, Int) = { frames[$0].rgbSize }

        // 找桨用的帧（第 740–750 行）
        // 仰角按桨的高度算（2026-10-10，Andy 定，与 reconstruct_tabletop.py 相同）：手机端定下的桨高已有时原点抬到桨的高度，否则按板面
        let locOrigin: V3 = (a.onTable || hPhone == nil || hPhone! < 20.0) ? centre : centre + hPhone! * n
        let centreT = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (locOrigin.x, locOrigin.y, locOrigin.z))
        let lf = FrameSelection.locateFrames(poses: poses, ok: ok, blur: blur, centreT: centreT)
        out.sharpFirst = lf.sharpFirst
        out.locIdx = lf.locIdx
        let hPh = a.onTable ? nil : hPhone
        out.hPhoneUsed = hPhone
        // 找桨（第 751–767 行）
        var loc = PropLocate.locate(methods: ["board"], picksFor: { m in timedProvider("picks") { P.picks(lf.locIdx, m, centre) } },
                                    poses: poses, K: Kl, n: n, p0: p0, RNominal: a.RNominal, searchHeight: !a.onTable, fixedHeightMM: hPh)
        if loc == nil && a.colourFallback {
            loc = PropLocate.locate(methods: ["chroma", "saturation"], picksFor: { m in timedProvider("picks") { P.picks(lf.locIdx, m, centre) } },
                                    poses: poses, K: Kl, n: n, p0: p0, RNominal: a.RNominal, searchHeight: !a.onTable, fixedHeightMM: nil)
        }
        lap("locate")
        guard var L = loc else { out.stage = .noProp; return out }
        out.located = L
        // 毂顶与桨高（第 771–788 行）
        let hCons = L.heightAboveTableMM
        out.hCons = hCons
        var hSup = hCons
        let step = max(1, ok.count / 200)
        let hubIdx = stride(from: 0, to: ok.count, by: step).map { ok[$0] }
        let hub = hubStore.hubHeight(idx: hubIdx, poses: poses,
                                     Kd: { DepthIntrinsics.from(rgbK: frames[$0].K, rgbSize: frames[$0].rgbSize, depthSize: frames[$0].depthSize) },
                                     centre: L.centreWorld)
        out.hub = hub
        lap("hub_height")
        var hMask: Double? = nil
        let hTop = hub.hTopMM
        if hCons > 0 || (hTop != nil && hTop! >= 25.0) {
            let c = L.centreWorld, d = L.spanDirWorld
            let TProbe = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (c.x, c.y, c.z), xHint: (d.x, d.y, d.z))
            out.TProbe = TProbe
            let (sel, _) = FrameSelection.selectFrames(poses: poses, ok: ok, blur: blur, T_tw: TProbe, maxFrames: 60, maxBlurPx: a.maxBlurPx)
            let idxH = sel.filter { GMath.viewAngle(W: poses[$0]!, Ttw: TProbe).el >= 15.0 }
            out.idxH = idxH
            let h0 = max(hCons, hTop ?? 0.0)
            let (_, ringW, hubW) = HeightByMasks.cropRing(loc0: L, n: n, RNominal: a.RNominal, h0: h0)
            lap("height_select")
            let masks = timedProvider("height_masks") { P.heightMasks(idxH, ringW, hubW, 40) }
            let r = HeightByMasks.search(masks: masks, loc0: L, n: n, p0: p0, RNominal: a.RNominal, h0: h0, boardMode: true,
                                         outlineHalf: a.outlineHalf, threads: a.heightSearchThreads, poses: poses, K: Kf, rgbSize: sizeF)
            out.height = r
            if let hm = r.hMM {
                hMask = hm
                // 毂顶小块的锚点：用俯视帧掩码定的桨心（对高度不敏感）；找桨的桨心在桨高没定时会沿视线偏几十毫米
                if a.updateHubAnchor { hubStore.setAnchor(r.centre!) }
                hSup = hm >= 20.0 ? hm : 0.0
                L.centreWorld = r.centre!
                L.spanDirWorld = r.dir!
                L.heightAboveTableMM = hSup
            }
            lap("height_search")
        }
        // 保持（第 789 行）
        let (L2, h2, hrec) = hold.place(loc: L, hSup: hSup, haveMask: hMask != nil && hSup > 0, strict: strict)
        L = L2
        hSup = h2
        out.hold = hrec
        var REst = L.REstMM
        if let ph = a.propHeightMM {
            hSup = ph
            let c = L.centreWorld
            L.centreWorld = c - (GMath.dot(c, n) - GMath.dot(p0, n) - hSup) * n
            L.heightAboveTableMM = hSup
        }
        // 高度定下之后重求半径和沿展向的桨心（2026-10-10 任务 J，与 reconstruct_tabletop.py 相同；放在 hold.place 之后，用保持后的高度）：
        // 找位置只看 iPad 外形以内，桨垫高时叶尖沿视线落在外形以外，各帧选中的块大多在外形边上断开，按中位数求的半径偏短三成。
        // 只在板判据找到时做；颜色判据的掩码不在外形边上断开。
        if L.method == "board", !L.picks.isEmpty,
           let ext = PropLocate.extentFromPicks(L.picks, poses: poses, K: Kl, n: n, p0: p0, h: hSup, centre: L.centreWorld, dir: L.spanDirWorld) {
            L.centreWorld = ext.centreWorld
            REst = ext.REstMM
            out.locateExtent = ext
        }
        out.loc = L
        out.hSup = hSup
        out.REst = REst
        // 桨的桌面系与选帧（第 797–815 行）
        var support: Support? = nil
        var hHull = 30.0
        var origin = L.centreWorld
        if hSup > 0 {
            origin = L.centreWorld - GlobalGeometry.planeBelow * n
            support = Support(radiusMM: a.supportRadiusMM, zTopMM: GlobalGeometry.planeBelow, zBottomMM: -(hSup - GlobalGeometry.planeBelow),
                              forced: a.supportRadiusMM != nil, radiusMeasuredMM: nil)
            hHull = 30.0 + GlobalGeometry.planeBelow
        }
        out.hHull = hHull
        let d2 = L.spanDirWorld
        let Ttw2 = FrameSelection.tableFrame(n: (n.x, n.y, n.z), origin: (origin.x, origin.y, origin.z), xHint: (d2.x, d2.y, d2.z))
        out.Ttw2 = Ttw2
        var ok2 = ok
        if let me = a.minElevation, me > -90 {
            ok2 = ok.filter { GMath.viewAngle(W: poses[$0]!, Ttw: Ttw2).el >= me }
        }
        out.ok2 = ok2
        let (idx, info) = FrameSelection.selectFrames(poses: poses, ok: ok2, blur: blur, T_tw: Ttw2, maxFrames: a.maxFrames, maxBlurPx: a.maxBlurPx,
                                                      azBin: a.viewBinDeg.0, elBin: a.viewBinDeg.1)
        out.idx = idx
        out.selectInfo = info
        let RCov = a.RNominal ?? REst
        out.RCov = RCov
        out.support = support
        lap("select")
        if idx.count < 12 { out.stage = .tooFewViewsSelected; return out }
        // 范围与裁剪带（第 820–833 行）。长度（2026-10-10 任务 I 后）按找位置得的半径与标称半径中较大的加 45 mm：
        // 10-10 00:34 找位置只得 90 到 100 mm（标称 139.7），范围比桨短，B 叶尖在范围外（Python 端 --roi-radius max）
        let RRoi = max(REst, a.RNominal ?? REst)
        out.RRoi = RRoi
        let halfLen = RRoi + 45.0, halfWid = 0.18 * REst + 55.0
        let roi = GMath.capsulePolygon(halfLen, halfWid)
        let zMid = support != nil ? GlobalGeometry.planeBelow : 6.0
        let vpoly = GMath.capsulePolygon(RCov + 20.0, 0.16 * RCov + 20.0)
        let zlo = zMid - 20.0, zhi = zMid + 20.0
        let Twt = Ttw2.inverse()
        func lift(_ poly: [(Double, Double)], _ zs: [Double]) -> [V3] {
            var r = [V3]()
            for z in zs { for p in poly { r.append(GMath.apply(Twt, V3(p.0, p.1, z))) } }
            return r
        }
        let vringW = lift(vpoly, [zlo, zhi])
        let hubW = GMath.apply(Twt, V3(0, 0, 0.5 * (zlo + zhi)))
        let ringW = lift(roi, [0.0, hHull])
        let th = NP.linspace(0, 2 * Double.pi, 24, endpoint: false)
        let coreZ = support == nil ? 4.0 : support!.zTopMM + 6.0
        let coreW = th.map { GMath.apply(Twt, V3(10.0 * cos($0), 10.0 * sin($0), coreZ)) }
        var crops = Crops(halfLen: halfLen, halfWid: halfWid, zMid: zMid, roiPoly: roi, visionPoly: vpoly, visionZ: (zlo, zhi), visionMargin: 20,
                          vringW: vringW, hubW: hubW, ringW: ringW, coreW: coreW, tallW: nil)
        lap("crops")
        // Vision（第 835–838 行）
        guard let vision = timedProvider("vision_band", { P.vision(idx, vringW, hubW, 20, "band") }) else {
            out.crops = crops
            out.stage = .visionUnavailable
            return out
        }
        // 支撑物半径（第 839–850 行）
        if var s = support, s.radiusMM == nil {
            let zLow = min(zlo, s.zTopMM - SupportRadius.probeBelowMM.max()! - 10.0)
            let tallW = lift(vpoly, [zLow, zhi])
            crops.tallW = tallW
            let side = SupportRadius.sideFrames(idx: idx, poses: poses, Ttw: Ttw2)
            out.sideFrames = side
            var meas: [(k: Int, m: PackedMask)]? = side.isEmpty ? nil : timedProvider("vision_tall") { P.vision(side, tallW, hubW, 20, "tall") }
            if meas == nil || meas!.isEmpty { meas = vision }
            var r: Double? = nil
            if let m = meas, !m.isEmpty {
                let (rr, w) = SupportRadius.measure(vision: m, Ttw: Ttw2, zTop: s.zTopMM, zBottom: s.zBottomMM, poses: poses, K: Kf, rgbSize: sizeF)
                r = rr
                out.supportWidths = w
            }
            s.radiusMM = r.map { $0 + 4.0 } ?? 35.0
            s.radiusMeasuredMM = r
            support = s
            out.support = s
            lap("support_radius")
        }
        out.crops = crops
        out.stage = .ready
        return out
    }
}
