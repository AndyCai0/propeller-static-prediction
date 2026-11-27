#!/bin/zsh
# 回归之后的逐帧比较与回放数据导出，一次只运行一个、nice 10。会话目录只读，输出都在本目录。
set -u
D=${0:A:h}
APP=app/PropScan
PY=$APP/pipeline/.venv/bin/python
S=/Volumes/研究/PropScan/sessions
W=notes/workflow_lab
P=$D/after_progress.txt
echo "开始 $(date '+%H:%M:%S')" > $P
cd $D
typeset -A SD BP
SD=(s0923a 20260923_210107_rear_APC_11_5 s0923b 20260923_210941_rear_APC_11_5 s1004 20261004_180946_rear_APC_11_8E_2 s1010 20261010_003416_rear_APC_11_9_2)
BP=(s0923a $W/2026-11-19_bblade_offset/runs/r0_base/board_poses.json s0923b $W/2026-10-25_nb_geom_bemt/inputs/after_s0923b_board_poses.json
    s1004 $W/2026-10-25_nb_geom_bemt/inputs/after_s1004_board_poses.json s1010 /Volumes/研究/PropScan/results/rerun_1025/11x9_1010_003416/board_poses.json)
for n in s0923a s0923b s1004 s1010; do
  # 流水线逐帧判定已有（py_v1_$n.json，1/4 缩小，与 py_v1_f4_$n.json 相同）
  nice -n 10 $APP/Core/Tests/run_board_gate_replay.sh $S/$SD[$n] --frames py_v1_$n.json --threads 0 --out swift_v1_$n.json > swift_v1_$n.log 2>&1
  echo "swift $n 结束 $(date '+%H:%M:%S') 退出码 $?" >> $P
done
cd $APP/pipeline
for n in s0923a s1004; do
  nice -n 10 $PY tools/dump_guide_testdata.py $S/$SD[$n] --out $D/replay/anchors_$n --anchors-only > $D/replay/anchors_$n.log 2>&1
  echo "anchors $n 结束 $(date '+%H:%M:%S') 退出码 $?" >> $P
done
nice -n 10 $PY tools/dump_guide_testdata.py $S/$SD[s0923b] --out $D/replay/guide_s0923b --prop-model "APC 11x5 Sport" --board-anchors > $D/replay/guide_s0923b.log 2>&1
echo "guide s0923b 结束 $(date '+%H:%M:%S') 退出码 $?" >> $P
# 同一份 9-23 21:01 会话强制按 board_gate_v1 重建（检验 v1 分支能走完全程，并看几何结果与旧规则的差别；会话 meta.json 没有 board_gate，所以用 --board-gate v1）
ROOT=.
nice -n 10 $PY -u reconstruct_tabletop.py $S/$SD[s0923a] --out $D/v1_s0923a --pose-source board --board $APP/fixture/ipad13/board_ipad.json \
  --prop-model APC 11x5 Sport --ref-pe0 $ROOT/notes/datasets/APC_official/PE0-FILES_WEB/11x5-PERF.PE0 \
  --ref-uiuc $ROOT/notes/datasets/UIUC_propDB/UIUC-propDB/volume-1/data/apcsp_11x5_geom.txt --board-gate v1 > $D/v1_s0923a.log 2>&1
echo "v1 重建 s0923a 结束 $(date '+%H:%M:%S') 退出码 $?" >> $P
echo "全部结束 $(date '+%H:%M:%S')" >> $P
