#!/bin/sh
# 依次运行各配置的标定（一次只运行一个 Python 进程，降低优先级，限制线程数）。
cd "$(dirname "$0")"
PY=../../../../app/PropScan/pipeline/.venv/bin/python
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
for cfg in "$@"; do
  nice -n 10 $PY calib_t.py $cfg 150 > calib_t_$cfg.log 2>&1
  echo "$cfg exit $? $(date '+%H:%M:%S')" >> run_all.status
done
