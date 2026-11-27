#!/bin/sh
# 依次运行本目录全部脚本（一次一个 Python 进程，nice 10，线程 3）。约 1 分钟。
set -e
cd "$(dirname "$0")"
PY=../../../../app/PropScan/pipeline/.venv/bin/python
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
nice -n 10 $PY thesis_vs_online.py > thesis_vs_online.log
nice -n 10 $PY same_prop_volumes.py > same_prop_volumes.log
nice -n 10 $PY static_vs_sweep.py > static_vs_sweep.log
nice -n 10 $PY volume_bias.py > volume_bias.log
nice -n 10 $PY model_free_check.py > model_free_check.log
echo done
