#!/bin/zsh
# 依次运行标定配置（一次一个 Python 进程，nice 10，线程 3）。用法：./run_all.sh 配置1 配置2 ...
cd "$(dirname "$0")"
PY=../../../../app/PropScan/pipeline/.venv/bin/python
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
for c in "$@"; do
  echo "$(date '+%F %T') 开始 $c" >> run_all.status
  nice -n 10 $PY calib_tip.py "$c" > /dev/null 2> "calib_$c.err"
  echo "$(date '+%F %T') 结束 $c 退出码 $?" >> run_all.status
  [ -s "calib_$c.err" ] || rm -f "calib_$c.err"
done
echo "$(date '+%F %T') 全部结束" >> run_all.status
