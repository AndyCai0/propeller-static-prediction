// PropScan 桨支架（参数化，OpenSCAD）。参数与 FEATURES.md §5 一致。
// 单位 mm。底板上表面为 z = 0，立柱沿 +z，桨以毂孔插在顶端的销上。
// 打印后贴 make_board.py 生成的 ArUco 板：板中心对准底板中心（立柱轴），板的 +x 沿底板长边。
// 建议哑光深色材料（PLA 黑/灰），减少反光。

base_x        = 200;     // 底板长（x）
base_y        = 150;     // 底板宽（y）
base_t        = 8;       // 底板厚
column_h      = 120;     // 立柱高（底板上表面到柱顶）
column_d      = 16;      // 立柱直径
pin_d         = 6.35;    // 销直径，默认 1/4 英寸；等桨到手量毂孔后改
pin_h         = 15;      // 销高
pin_chamfer   = 1.0;     // 销顶倒角
fillet_d      = 30;      // 立柱根部加强盘直径
fillet_h      = 4;       // 立柱根部加强盘厚
corner_r      = 6;       // 底板圆角
board_w       = 145;     // 贴板区域（只画浅槽定位，深 0.4）
board_h       = 95;
board_recess  = 0.4;
foot_d        = 10;      // 四角橡胶脚位（浅孔）
foot_depth    = 1.5;
$fn           = 96;

module rounded_plate(x, y, t, r) {
    hull() for (sx = [-1, 1], sy = [-1, 1])
        translate([sx * (x / 2 - r), sy * (y / 2 - r), -t]) cylinder(r = r, h = t);
}

module stand() {
    difference() {
        rounded_plate(base_x, base_y, base_t, corner_r);
        // 贴板浅槽（帮助对中，板中心 = 立柱轴）
        translate([-board_w / 2, -board_h / 2, -board_recess]) cube([board_w, board_h, board_recess + 0.01]);
        // 四角脚垫浅孔
        for (sx = [-1, 1], sy = [-1, 1])
            translate([sx * (base_x / 2 - 15), sy * (base_y / 2 - 15), -base_t - 0.01]) cylinder(d = foot_d, h = foot_depth);
    }
    // 立柱与根部加强盘
    cylinder(d = column_d, h = column_h);
    cylinder(d = fillet_d, h = fillet_h);
    // 销（顶端倒角）
    translate([0, 0, column_h]) {
        cylinder(d = pin_d, h = pin_h - pin_chamfer);
        translate([0, 0, pin_h - pin_chamfer]) cylinder(d1 = pin_d, d2 = pin_d - 2 * pin_chamfer, h = pin_chamfer);
    }
}

stand();

// 校核：
// echo(str("board area ", board_w, " x ", board_h, " mm inside base ", base_x, " x ", base_y));
