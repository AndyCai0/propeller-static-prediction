#!/bin/zsh
# 2026-11-22 用 9-25 两次 11x5 采集（之前没分析过）检验 B−A 偏差是否只在 9-23 21:01 那次摆放出现。现行默认参数，一次一个，nice 10，会话目录只读。
set -u
D=notes/workflow_lab/2026-11-19_bblade_offset
ROOT=.
APP=$ROOT/app/PropScan
PY=$APP/pipeline/.venv/bin/python
PE0=$ROOT/notes/datasets/APC_official/PE0-FILES_WEB/11x5-PERF.PE0
UIUC=$ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x5_geom.txt
cd $APP/pipeline
for pair in s0925a:20260925_100659_rear_APC_11_5_2 s0925b:20260925_100952_rear_APC_11_5_2; do
  name=${pair%%:*}; S=/Volumes/研究/PropScan/sessions/${pair#*:}
  [[ -e $D/runs/$name ]] && continue
  echo "== $name 开始 $(date '+%H:%M:%S')" >> $D/progress.txt
  nice -n 10 $PY -u reconstruct_tabletop.py $S --out $D/runs/$name --pose-source board --board $APP/fixture/ipad13/board_ipad.json --prop-model APC 11x5 Sport --ref-pe0 $PE0 --ref-uiuc $UIUC --contours-out > $D/runs_$name.log 2>&1
  echo "== $name 结束 $(date '+%H:%M:%S') 退出码 $?" >> $D/progress.txt
done
