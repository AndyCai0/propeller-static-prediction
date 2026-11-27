#!/bin/zsh
# 2026-10-25：用现行 Python 流水线（reconstruct_tabletop.py，板位姿）重算四份会话，保存逐站文件并记录倾斜估计；一次只运行一个，nice 15。
set -u
ROOT=.
APP=$ROOT/app/PropScan
PY=$APP/pipeline/.venv/bin/python
S=~/Documents/PropScan/sessions
OUT=~/Documents/PropScan/results/rerun_1025
LOG=$ROOT/notes/workflow_lab/2026-10-25_twist_figure/recon
PE0=$ROOT/notes/datasets/APC_official/PE0-FILES_WEB
UIUC=$ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data
BOARD="--pose-source board --board $APP/fixture/ipad13/board_ipad.json"
cd $APP
run() {  # name session prop-model... ; extra args after --
  name=$1; sess=$2; shift 2
  echo "==== $name 开始 $(date '+%H:%M:%S')" >> $LOG/progress.txt
  nice -n 15 $PY pipeline/reconstruct_tabletop.py $S/$sess --out $OUT/$name ${=BOARD} "$@" > $LOG/$name.log 2>&1
  echo "==== $name 结束 $(date '+%H:%M:%S') 退出码 $?" >> $LOG/progress.txt
  cp $OUT/$name/compare.json $LOG/${name}_compare.json 2>/dev/null
  cp $OUT/$name/sections.csv $LOG/${name}_sections.csv 2>/dev/null
}
run 11x5_front_210107 20260923_210107_rear_APC_11_5 --prop-model APC 11x5 Sport --ref-pe0 $PE0/11x5-PERF.PE0 --ref-uiuc $UIUC/apcsp_11x5_geom.txt
run 11x5_back_210941  20260923_210941_rear_APC_11_5 --prop-model APC 11x5 Sport --ref-pe0 $PE0/11x5-PERF.PE0 --ref-uiuc $UIUC/apcsp_11x5_geom.txt
run 11x9_1004_180946  20261004_180946_rear_APC_11_8E_2 --prop-model APC 11x9 --ref-pe0 $PE0/11x9-PERF.PE0 --ref-uiuc $UIUC/apcsp_11x9_geom.txt
run 11x9_1010_003416  20261010_003416_rear_APC_11_9_2 --prop-model APC 11x9 --ref-pe0 $PE0/11x9-PERF.PE0 --ref-uiuc $UIUC/apcsp_11x9_geom.txt
run 11x9_1004_tiltboth 20261004_180946_rear_APC_11_8E_2 --prop-model APC 11x9 --ref-pe0 $PE0/11x9-PERF.PE0 --ref-uiuc $UIUC/apcsp_11x9_geom.txt --tilt-correct both
echo "==== 全部结束 $(date '+%H:%M:%S')" >> $LOG/progress.txt
