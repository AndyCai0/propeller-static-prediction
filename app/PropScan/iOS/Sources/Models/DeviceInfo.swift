import Foundation
import PropScanCore
import UIKit

enum DeviceInfo {
    /// 例如 "iPhone18,2"。用 utsname 取硬件型号标识，UIDevice.model 只给 "iPhone"。
    static var hardwareIdentifier: String {
        var sys = utsname()
        uname(&sys)
        let mirror = Mirror(reflecting: sys.machine)
        let id = mirror.children.reduce(into: "") { acc, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            acc.append(String(UnicodeScalar(UInt8(value))))
        }
        return id.isEmpty ? UIDevice.current.model : id
    }

    static var osVersion: String {
        "\(UIDevice.current.systemName) \(UIDevice.current.systemVersion)"
    }

    /// 标记板显示用的机型识别结果。
    struct ScreenDensity {
        var identifier: String      // 机型标识，例如 "iPad17,3"
        var family: String          // 识别出的类别，例如 "iPad（264 ppi）"；未识别时为空串
        var ppi: Double             // 屏幕每英寸像素数；未识别时按 264 取
        var recognized: Bool
    }

    /// iPad mini 的机型标识（326 ppi）。iPad16,1 与 iPad16,2 是 iPad mini（A17 Pro），不是 Pro，要先于下面的范围判断。
    private static let iPadMiniIdentifiers: Set<String> = [
        "iPad4,4", "iPad4,5", "iPad4,6",        // iPad mini 2
        "iPad4,7", "iPad4,8", "iPad4,9",        // iPad mini 3
        "iPad5,1", "iPad5,2",                   // iPad mini 4
        "iPad11,1", "iPad11,2",                 // iPad mini（第 5 代）
        "iPad14,1", "iPad14,2",                 // iPad mini（第 6 代）
        "iPad16,1", "iPad16,2",                 // iPad mini（A17 Pro）
    ]

    /// 按机型标识查屏幕像素密度。
    /// iPad mini 取 326 ppi；标识主编号 6 到 17 的其它 iPad（iPad Pro、iPad Air、普通 iPad）都是 264 ppi；
    /// 表里没有的机型（iPhone、主编号 18 以后的新 iPad 等）也取 264 ppi，但 recognized 为 false，界面上提示用尺核对。
    static func screenDensity(identifier: String) -> ScreenDensity {
        if iPadMiniIdentifiers.contains(identifier) {
            return ScreenDensity(identifier: identifier, family: "iPad mini（326 ppi）", ppi: 326, recognized: true)
        }
        if identifier.hasPrefix("iPad"),
           let major = Int(identifier.dropFirst(4).prefix(while: { $0.isNumber })), (6...17).contains(major) {
            return ScreenDensity(identifier: identifier, family: "iPad（264 ppi）", ppi: 264, recognized: true)
        }
        return ScreenDensity(identifier: identifier, family: "", ppi: 264, recognized: false)
    }

    /// 本机的机型标识。模拟器里 utsname 给的是 "arm64"，改取模拟器模拟的机型。
    static var modelIdentifierForDisplay: String {
        if let sim = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"], !sim.isEmpty { return sim }
        return hardwareIdentifier
    }
}

extension SessionMeta {
    /// iPhone 端新建会话：机型与系统版本自动填入，其余按 PropScanCore.SessionMeta.make。
    static func make(propModel: String, route: CaptureRoute, notes: String,
                     surfacePrep: SurfacePrep = .none, setup: CaptureSetup = .tabletop,
                     poseSource: PoseSource? = nil, support: PropSupport? = nil,
                     torchStrobe: TorchStrobeSpec? = nil) -> SessionMeta {
        make(propModel: propModel, route: route, notes: notes,
             device: DeviceInfo.hardwareIdentifier, osVersion: DeviceInfo.osVersion, surfacePrep: surfacePrep,
             setup: setup, poseSource: poseSource, support: support, torchStrobe: torchStrobe)
    }
}
