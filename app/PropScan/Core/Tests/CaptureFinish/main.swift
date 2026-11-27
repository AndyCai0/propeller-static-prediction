import Foundation

let queue = DispatchQueue(label: "test.finish")
let sourceQueue = DispatchQueue(label: "test.source")
let ioQueue = DispatchQueue(label: "test.io")
let sourceEntered = DispatchSemaphore(value: 0)
let releaseTail = DispatchSemaphore(value: 0)
let ended = DispatchSemaphore(value: 0)
var writes: [Int] = []
var invoked: [String] = []
var publications: [[CaptureFinishPipeline.Row]] = []
var terminalCount = 0
var finalRows: [CaptureFinishPipeline.Row] = []

// A genuine delayed source callback queues its final write before the stop barrier can complete.
sourceQueue.async {
    sourceEntered.signal()
    releaseTail.wait()
    ioQueue.async { writes.append(42) }
}
sourceEntered.wait()
let pipeline = CaptureFinishPipeline(steps: [
    .init("source", "source") { done in
        invoked.append("source")
        sourceQueue.async { done(.completed("drained")); done(.failed("duplicate must be ignored")) }
    },
    .init("frames", "frames") { done in
        invoked.append("frames")
        ioQueue.async {
            precondition(writes == [42], "Tail frame must be written before frame completion")
            done(.completed("saved"))
        }
    },
    .init("raw", "raw") { done in invoked.append("raw"); done(.failed("disk full")) },
    .init("coverage", "coverage") { done in invoked.append("coverage"); done(.skipped("not enabled")) },
    .init("network", "network") { done in invoked.append("network"); done(.completed("closed")) }
], queue: queue) { rows, terminal in
    publications.append(rows)
    if terminal { terminalCount += 1; finalRows = rows; ended.signal() }
}
pipeline.start()
pipeline.start()
queue.sync {
    precondition(invoked == ["source"])
    precondition(publications.last?.first?.state == .running)
    precondition(publications.last?.dropFirst().allSatisfy { $0.state == .pending } == true)
}
releaseTail.signal()
precondition(ended.wait(timeout: .now() + 5) == .success)
queue.sync {
    precondition(invoked == ["source", "frames", "raw", "coverage", "network"])
    precondition(terminalCount == 1)
    precondition(finalRows[0].state == .finished(.completed("drained")))
    precondition(finalRows[2].state == .finished(.failed("disk full")))
    precondition(finalRows[3].state == .finished(.skipped("not enabled")))
    precondition(finalRows[4].state == .finished(.completed("closed")))
}
pipeline.start()
queue.sync { precondition(terminalCount == 1) }

// Late duplicate callbacks after a following step is running cannot advance or overwrite it.
let waiting = DispatchSemaphore(value: 0)
let end2 = DispatchSemaphore(value: 0)
var firstCallback: ((CaptureFinishPipeline.Outcome) -> Void)?
var secondCallback: ((CaptureFinishPipeline.Outcome) -> Void)?
var rows2: [CaptureFinishPipeline.Row] = []
let late = CaptureFinishPipeline(steps: [
    .init("first", "first") { done in firstCallback = done; done(.completed("first")) },
    .init("second", "second") { done in secondCallback = done; waiting.signal() }
], queue: queue) { rows, terminal in rows2 = rows; if terminal { end2.signal() } }
late.start()
precondition(waiting.wait(timeout: .now() + 5) == .success)
queue.sync { firstCallback?(.failed("late duplicate")) }
queue.sync {
    precondition(rows2[0].state == .finished(.completed("first")))
    precondition(rows2[1].state == .running)
    secondCallback?(.completed("second"))
}
precondition(end2.wait(timeout: .now() + 5) == .success)
print("PASS: delayed tail-frame drain, callback ordering, repeat start, duplicate callbacks, failure cleanup, skip, and terminal once")
