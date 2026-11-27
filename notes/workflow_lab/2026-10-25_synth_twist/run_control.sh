#!/bin/zsh
# 等五种桨结束后，对 apc_flat 再做一次不补贴弦帧的对照（--chord-aligned-per-station 0），因为 Swift 对照会话发现贴弦帧第二遍在真机 11x5 上让桨叶角差增大 0.30°。
set -u
ROOT=.
APP=$ROOT/app/PropScan
PY=$APP/pipeline/.venv/bin/python
S=~/Documents/PropScan/synth_1025
OUT=~/Documents/PropScan/results/synth_1025
LOG=$ROOT/notes/workflow_lab/2026-10-25_synth_twist
PE0=$ROOT/notes/datasets/APC_official/PE0-FILES_WEB/11x9-PERF.PE0
UIUC=$ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x9_geom.txt
until grep -q "全部结束" $LOG/progress.txt; do sleep 30; done
cd $APP
name=apc_flat_nochord
echo "==== $name 重建开始 $(date '+%H:%M:%S')" >> $LOG/progress.txt
nice -n 15 $PY pipeline/reconstruct_tabletop.py $S/apc_flat --out $OUT/$name --pose-source board --board $APP/fixture/ipad13/board_ipad.json \
    --prop-model APC 11x9 --ref-pe0 $PE0 --ref-uiuc $UIUC --chord-aligned-per-station 0 > $LOG/${name}_recon.log 2>&1
echo "==== $name 结束 $(date '+%H:%M:%S') 退出码 $?" >> $LOG/progress.txt
cp $OUT/$name/compare.json $LOG/${name}_compare.json; cp $OUT/$name/sections.csv $LOG/${name}_sections.csv
echo "==== 对照结束 $(date '+%H:%M:%S')" >> $LOG/progress.txt
