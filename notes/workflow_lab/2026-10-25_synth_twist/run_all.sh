#!/bin/zsh
# 2026-10-25：已知几何的合成会话（tools/tabletop_synth.py）→ 现行流水线重建，五种桨：翼型 apc/camb12/sym12 × 平面或弯面朝上。一次一个，nice 15。
set -u
ROOT=.
APP=$ROOT/app/PropScan
PY=$APP/pipeline/.venv/bin/python
S=~/Documents/PropScan/synth_1025
OUT=~/Documents/PropScan/results/synth_1025
LOG=$ROOT/notes/workflow_lab/2026-10-25_synth_twist
PE0=$ROOT/notes/datasets/APC_official/PE0-FILES_WEB/11x9-PERF.PE0
UIUC=$ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x9_geom.txt
mkdir -p $S $OUT
cd $APP
run() {  # name airfoil face
  name=$1; af=$2; face=$3
  echo "==== $name 渲染开始 $(date '+%H:%M:%S')" >> $LOG/progress.txt
  rm -rf $S/$name
  nice -n 15 $PY pipeline/tools/tabletop_synth.py --out $S/$name --airfoil $af --face $face > $LOG/${name}_synth.log 2>&1
  echo "==== $name 重建开始 $(date '+%H:%M:%S') 渲染退出码 $?" >> $LOG/progress.txt
  nice -n 15 $PY pipeline/reconstruct_tabletop.py $S/$name --out $OUT/$name --pose-source board --board $APP/fixture/ipad13/board_ipad.json \
      --prop-model APC 11x9 --ref-pe0 $PE0 --ref-uiuc $UIUC > $LOG/${name}_recon.log 2>&1
  echo "==== $name 结束 $(date '+%H:%M:%S') 退出码 $?" >> $LOG/progress.txt
  cp $OUT/$name/compare.json $LOG/${name}_compare.json 2>/dev/null
  cp $OUT/$name/sections.csv $LOG/${name}_sections.csv 2>/dev/null
  cp $S/$name/truth.json $LOG/${name}_truth.json 2>/dev/null
}
run apc_flat apc flat
run apc_camber apc camber
run sym12 sym12 flat
run camb12_flat camb12 flat
run camb12_camber camb12 camber
echo "==== 全部结束 $(date '+%H:%M:%S')" >> $LOG/progress.txt
