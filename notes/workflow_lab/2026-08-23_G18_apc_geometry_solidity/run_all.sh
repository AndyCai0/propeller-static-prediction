#!/bin/zsh
# G18 一键复现：按顺序跑 r0 → r1 → r2/r3 → r4–r12 → r13–r17 → r18–r21。全部确定性、无 LLM、不读 PERFILES。
set -e
cd "$(dirname "$0")"
python3 r0_mapping.py > /dev/null
python3 r1_geometry_check.py > /dev/null
python3 r2_r3_model.py > /dev/null
python3 r4_plus.py > /dev/null
python3 r13_plus.py > /dev/null
python3 r18_plus.py > /dev/null
shasum -a 256 out_*.json *.csv | sort -k2 > "_hash_$(date +%Y%m%d_%H%M%S).txt"
echo "done: $(ls _hash_*.txt | tail -1)"
