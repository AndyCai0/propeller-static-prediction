import Foundation

/// Callback-driven stop sequence shared by production capture and deterministic tests.
/// A failed step does not bypass later cleanup; each callback and the whole run are accepted once.
public final class CaptureFinishPipeline {
    public enum Outcome: Equatable {
        case completed(String)
        case skipped(String)
        case failed(String)
    }
    public enum State: Equatable {
        case pending
        case running
        case finished(Outcome)
    }
    public struct Step {
        public let id: String
        public let title: String
        public let operation: (@escaping (Outcome) -> Void) -> Void
        public init(_ id: String, _ title: String, operation: @escaping (@escaping (Outcome) -> Void) -> Void) {
            self.id = id; self.title = title; self.operation = operation
        }
    }
    public struct Row: Identifiable, Equatable {
        public let id: String
        public let title: String
        public var state: State
        public init(id: String, title: String, state: State = .pending) {
            self.id = id; self.title = title; self.state = state
        }
    }
    private let queue: DispatchQueue
    private let steps: [Step]
    private var rows: [Row]
    private var started = false
    private var index = 0
    private let changed: ([Row], Bool) -> Void

    public init(steps: [Step], queue: DispatchQueue = .main, changed: @escaping ([Row], Bool) -> Void) {
        self.steps = steps; self.queue = queue; self.changed = changed
        rows = steps.map { Row(id: $0.id, title: $0.title) }
    }
    public func start() {
        queue.async { [self] in
            guard !started else { return }
            started = true
            advance()
        }
    }
    private func advance() {
        guard index < steps.count else { changed(rows, true); return }
        let current = index
        rows[current].state = .running
        changed(rows, false)
        steps[current].operation { [weak self] outcome in
            guard let self else { return }
            self.queue.async {
                guard self.index == current, self.rows[current].state == .running else { return }
                self.rows[current].state = .finished(outcome)
                self.changed(self.rows, false)
                self.index += 1
                self.advance()
            }
        }
    }
}
