import SwiftUI
import PropScanCore

// 改会话的桨型号（2026-10-11，Andy 要求）。起因：10-04 那次采集手机端填的是 APC 11x8E，实物是 APC 11x9，
// 结果页与叶素动量页因此按 11x8E 找了 UIUC 参照。
// 改的是会话文件夹里的 meta.json 的 prop_model：Python 流水线（reconstruct_tabletop.py 不给 --prop-model 时）与 Mac 端都从这里读型号。
// 第一次修改前把原文件存成 meta.json.orig，并在 meta.json 里记 prop_model_recorded（手机端采集时填的原型号）与 prop_model_changed_utc。
// raw/raw_meta.json 是手机端的原始记录，不改。文件夹名里的型号也不改。
// 已有的结果（compare.json）是按旧型号算的：结果页给出提示；叶素动量页按新型号重新查 PE0 与 UIUC 参照。

enum PropModelEdit {
    static let recordedKey = "prop_model_recorded"
    static let changedKey = "prop_model_changed_utc"

    /// meta.json 里记的采集时原型号；没改过时为 nil。
    static func recordedModel(folder: URL) -> String? {
        guard let d = try? Data(contentsOf: folder.appendingPathComponent(SessionFolder.metaFileName)),
              let obj = try? JSONSerialization.jsonObject(with: d) as? [String: Any] else { return nil }
        return obj[recordedKey] as? String
    }

    /// 改 meta.json 的 prop_model，其余键原样保留。改回采集时的原型号时去掉两个记录键（备份文件留着）。
    static func setModel(folder: URL, to newModel: String) throws {
        let url = folder.appendingPathComponent(SessionFolder.metaFileName)
        let data = try Data(contentsOf: url)
        guard var obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw NSError(domain: "PropScan", code: 1, userInfo: [NSLocalizedDescriptionKey: "meta.json 不是 JSON 对象"])
        }
        let old = obj["prop_model"] as? String ?? ""
        let recorded = obj[recordedKey] as? String ?? old
        if newModel == old { return }
        let backup = folder.appendingPathComponent(SessionFolder.metaFileName + ".orig")
        if !FileManager.default.fileExists(atPath: backup.path) { try data.write(to: backup) }
        obj["prop_model"] = newModel
        if same(newModel, recorded) {
            obj.removeValue(forKey: recordedKey)
            obj.removeValue(forKey: changedKey)
        } else {
            obj[recordedKey] = recorded
            obj[changedKey] = ISO8601DateFormatter().string(from: Date())
        }
        let out = try JSONSerialization.data(withJSONObject: obj, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
        try out.write(to: url, options: .atomic)
    }

    /// 按型号找参照文件（与实时建模、流水线同一规则），给编辑框实时显示。
    static func references(model: String, pe0Root: String, uiucRoot: String) -> (pe0: URL?, uiuc: URL?) {
        ReferenceFiles.guess(model: model, pe0Root: URL(fileURLWithPath: pe0Root), uiucRoot: URL(fileURLWithPath: uiucRoot))
    }

    /// 两个型号写法是否相同（忽略大小写、空格，× 当 x）。
    static func same(_ a: String, _ b: String) -> Bool {
        func norm(_ s: String) -> String {
            s.lowercased().replacingOccurrences(of: "×", with: "x").filter { !$0.isWhitespace }
        }
        return norm(a) == norm(b)
    }
}

/// 信息页“修改…”弹出的编辑框。
struct PropModelEditor: View {
    @EnvironmentObject var model: AppModel
    @Environment(\.dismiss) private var dismiss
    let session: SessionInfo
    @State private var text = ""
    @State private var error: String?

    var body: some View {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        let refs = PropModelEdit.references(model: trimmed, pe0Root: model.pe0Root, uiucRoot: model.uiucRoot)
        let oldD = ReferenceFiles.guessDiameterIn(session.meta.prop_model)
        let newD = ReferenceFiles.guessDiameterIn(trimmed)
        VStack(alignment: .leading, spacing: 10) {
            Text("修改桨型号").font(.headline)
            Text("会话：\(session.name)").font(.callout).foregroundStyle(.secondary)
            TextField("例如 APC 11x9、APC 10x7E", text: $text)
                .textFieldStyle(.roundedBorder)
                .frame(minWidth: 360)
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 3) {
                GridRow { Text("PE0 设计几何").foregroundStyle(.secondary); Text(refs.pe0?.lastPathComponent ?? "找不到") }
                GridRow { Text("UIUC 实测几何").foregroundStyle(.secondary); Text(refs.uiuc?.lastPathComponent ?? "找不到") }
            }
            .font(.callout)
            if let o = oldD, let n = newD, abs(o - n) > 1e-9 {
                Text("直径从 \(Fmt.num(o, 1)) in 变为 \(Fmt.num(n, 1)) in。重建时要用型号里的直径找桨、定半径，改了直径后已有结果不能再用，要重新建模。")
                    .font(.callout).foregroundStyle(.orange)
            }
            Text("改的是会话文件夹里的 meta.json。第一次修改前原文件备份为 meta.json.orig，采集时填的原型号记在 meta.json 的 prop_model_recorded；手机端的原始记录和文件夹名不改。已有结果是按旧型号算的，结果页的参照对照要重新建模后才会更新。")
                .font(.caption).foregroundStyle(.secondary)
                .fixedSize(horizontal: false, vertical: true)
            if let e = error { Text(e).font(.callout).foregroundStyle(.red) }
            HStack {
                Spacer()
                Button("取消") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("保存") {
                    do {
                        try PropModelEdit.setModel(folder: session.dir, to: trimmed)
                        model.scanSessions()
                        dismiss()
                    } catch {
                        self.error = "保存失败：\(error.localizedDescription)"
                    }
                }
                .keyboardShortcut(.defaultAction)
                .disabled(trimmed.isEmpty || trimmed == session.meta.prop_model)
            }
        }
        .padding(20)
        .frame(width: 480)
        .onAppear { text = session.meta.prop_model }
    }
}
