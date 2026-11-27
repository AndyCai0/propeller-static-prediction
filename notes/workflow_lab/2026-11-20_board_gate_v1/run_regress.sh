#!/bin/zsh
# 旧会话回归（2026-11-20）：改后的流水线按默认参数重建 9-23 21:01 会话（meta.json 没有 board_gate，走原来的自适应规则），
# 与 notes/workflow_lab/2026-11-19_bblade_offset/runs/r0_base、g0_gpu 比较。参数同 2026-11-19 run_queue.sh 的 COMMON。会话目录只读。
set -u
D=${0:A:h}
ROOT=.
APP=$ROOT/app/PropScan
PY=$APP/pipeline/.venv/bin/python
S=/Volumes/研究/PropScan/sessions/20260923_210107_rear_APC_11_5
PE0=$ROOT/notes/datasets/APC_official/PE0-FILES_WEB/11x5-PERF.PE0
UIUC=$ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x5_geom.txt
cd $APP/pipeline
echo "regress 开始 $(date '+%H:%M:%S')" > $D/regress_progress.txt
nice -n 10 $PY -u reconstruct_tabletop.py $S --out $D/regress_s0923a --pose-source board --board $APP/fixture/ipad13/board_ipad.json \
  --prop-model APC 11x5 Sport --ref-pe0 $PE0 --ref-uiuc $UIUC --contours-out > $D/regress_s0923a.log 2>&1
echo "regress 结束 $(date '+%H:%M:%S') 退出码 $?" >> $D/regress_progress.txt
