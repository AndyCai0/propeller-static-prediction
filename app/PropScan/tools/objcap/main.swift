// objcap：用 Apple 的 PhotogrammetrySession（Object Capture）把一个文件夹的照片重建成网格，供照片方法对照。
//
// 用法：objcap <照片文件夹> <输出文件夹> [--detail reduced|medium|full|raw] [--unordered] [--high-sensitivity]
// 输出文件夹里得到 OBJ、MTL 与贴图。输出的坐标系与尺度由 Object Capture 自定，要用
// pipeline/tools/sections_from_mesh.py --frame unknown 配准到本会话的深度法网格后再取截面。
//
// 照片文件夹可以直接用会话的 frames/（只读 .jpg，其余文件被忽略），也可以用 export_colmap.py 导出的 images/。
// Apple 在 WWDC23 讲座里说明：反光、透明、含很薄结构的物体不适合 Object Capture。桨叶属于薄结构，结果只作对照。
// 2026-09-21 只确认能编译，没有用真实照片运行过。
import Foundation
import RealityKit

@available(macOS 12.0, *)
func run() async -> Int32 {
    var args = Array(CommandLine.arguments.dropFirst())
    func flag(_ name: String) -> Bool {
        if let i = args.firstIndex(of: name) { args.remove(at: i); return true }
        return false
    }
    func option(_ name: String) -> String? {
        guard let i = args.firstIndex(of: name), i + 1 < args.count else { return nil }
        let v = args[i + 1]
        args.removeSubrange(i...(i + 1))
        return v
    }
    let unordered = flag("--unordered")
    let highSensitivity = flag("--high-sensitivity")
    let detailName = option("--detail") ?? "medium"
    guard args.count == 2 else {
        FileHandle.standardError.write("用法：objcap <照片文件夹> <输出文件夹> [--detail reduced|medium|full|raw] [--unordered] [--high-sensitivity]\n".data(using: .utf8)!)
        return 64
    }
    let detail: PhotogrammetrySession.Request.Detail
    switch detailName {
    case "reduced": detail = .reduced
    case "medium": detail = .medium
    case "full": detail = .full
    case "raw": detail = .raw
    default:
        FileHandle.standardError.write("未知的 --detail：\(detailName)\n".data(using: .utf8)!)
        return 64
    }
    guard PhotogrammetrySession.isSupported else {
        FileHandle.standardError.write("这台 Mac 不支持 Object Capture。\n".data(using: .utf8)!)
        return 69
    }
    let input = URL(fileURLWithPath: args[0], isDirectory: true)
    let output = URL(fileURLWithPath: args[1], isDirectory: true)
    do {
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        var config = PhotogrammetrySession.Configuration()
        // 绕桨连续拍摄的帧相邻重叠，按顺序匹配更快；乱序的照片用 --unordered
        config.sampleOrdering = unordered ? .unordered : .sequential
        // 单色、少纹理的物体用 high
        config.featureSensitivity = highSensitivity ? .high : .normal
        let session = try PhotogrammetrySession(input: input, configuration: config)
        try session.process(requests: [.modelFile(url: output, detail: detail)])
        for try await out in session.outputs {
            switch out {
            case .requestProgress(_, let fraction):
                print(String(format: "PROGRESS %.0f%%", fraction * 100))
                fflush(stdout)
            case .requestError(_, let error):
                FileHandle.standardError.write("重建失败：\(error)\n".data(using: .utf8)!)
                return 1
            case .requestComplete(_, _):
                print("完成，输出在 \(output.path)")
            case .inputComplete:
                print("照片读取完成，开始重建")
            case .invalidSample(let id, let reason):
                print("第 \(id) 张照片无效：\(reason)")
            case .skippedSample(let id):
                print("第 \(id) 张照片被跳过")
            case .processingComplete:
                return 0
            case .processingCancelled:
                return 1
            default:
                break
            }
        }
        return 0
    } catch {
        FileHandle.standardError.write("出错：\(error)\n".data(using: .utf8)!)
        return 1
    }
}

if #available(macOS 12.0, *) {
    let sem = DispatchSemaphore(value: 0)
    var code: Int32 = 0
    Task {
        code = await run()
        sem.signal()
    }
    sem.wait()
    exit(code)
} else {
    FileHandle.standardError.write("需要 macOS 12 或更高版本。\n".data(using: .utf8)!)
    exit(69)
}
