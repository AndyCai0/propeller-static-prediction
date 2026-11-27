#!/bin/sh
# 编译 objcap 命令行工具（macOS）。用 Xcode 27 正式版的工具链，与 xcodebuild-local 一致。
set -e
cd "$(dirname "$0")"
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun swiftc -O main.swift -o objcap
echo "已生成 $(pwd)/objcap"
