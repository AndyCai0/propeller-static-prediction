// PropScanCore 框架的伞头文件（2026-09-25 加）。框架里的 Swift 代码经它看到 C 接口 PSOpenCV.h（OpenCV 外壳）。
// 这里只能放纯 C 头文件；OpenCV 的 C++ 头文件只在 Board/PSOpenCV.mm 里包含。
#import <PropScanCore/PSOpenCV.h>
// 2026-09-25 第三批 B：板判据掩码用的 OpenCV 与 LAPACK 外壳（BoardMask/PSBoardMaskCV.h，同样只用 C 类型）
#import <PropScanCore/PSBoardMaskCV.h>
// 2026-09-25 第三批 C：全局几何的 OpenCV 与 LAPACK 外壳（Geometry/PSGeometryCV.mm）
#import <PropScanCore/PSGeometryCV.h>
// 第三批 A（2026-09-25）：逐帧掩码用的 OpenCV 外壳（Mask/PSMaskCV.h）
#import <PropScanCore/PSMaskCV.h>
