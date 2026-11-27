"""PropScan 重建流水线（Mac 端调用）。

模块：
- session   读会话文件夹（meta.json、frames/）
- board     ArUco 网格板几何、检测与位姿解算
- poses     逐帧位姿（板解算 / ARKit 相邻帧链接 / 丢弃）
- fusion    Open3D TSDF 融合
- geometry  裁切、对齐到桨坐标系、截面提取
- refs      PE0 与 UIUC 参照几何读取
- report    误差表 JSON、PNG 图
"""
__version__ = "0.1.0"
