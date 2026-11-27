#!/bin/zsh
set -euo pipefail
cd "${0:A:h}/../.."
TEMP_DIR=$(mktemp -d /tmp/propscan-finish-tests.XXXXXX)
trap 'rm -rf "$TEMP_DIR"' EXIT
swiftc Core/Sources/CaptureFinishPipeline.swift Core/Tests/CaptureFinish/main.swift -o "$TEMP_DIR/test"
"$TEMP_DIR/test"
