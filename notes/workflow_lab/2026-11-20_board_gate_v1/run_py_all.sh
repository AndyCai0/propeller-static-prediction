#!/bin/zsh
PY=app/PropScan/pipeline/.venv/bin/python
S=/Volumes/研究/PropScan/sessions
W=notes/workflow_lab
cd ${0:A:h}
nice -n 10 $PY run_py_v1.py $S/20260923_210107_rear_APC_11_5 $W/2026-11-19_bblade_offset/runs/r0_base/board_poses.json py_v1_s0923a.json
nice -n 10 $PY run_py_v1.py $S/20260923_210941_rear_APC_11_5 $W/2026-10-25_nb_geom_bemt/inputs/after_s0923b_board_poses.json py_v1_s0923b.json
nice -n 10 $PY run_py_v1.py $S/20261004_180946_rear_APC_11_8E_2 $W/2026-10-25_nb_geom_bemt/inputs/after_s1004_board_poses.json py_v1_s1004.json
nice -n 10 $PY run_py_v1.py $S/20261010_003416_rear_APC_11_9_2 /Volumes/研究/PropScan/results/rerun_1025/11x9_1010_003416/board_poses.json py_v1_s1010.json
echo 全部结束
