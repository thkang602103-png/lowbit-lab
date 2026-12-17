#!/bin/bash
# 14:15 GPU 해방 후 실행 — 커널 최적화 성적표 + 검증 + 대조군 재발사
cd "C:/Users/강/Desktop/lowbit-lab"
echo "=== SPEEDUP MEASUREMENT $(date) ===" | tee results/speedup_report.txt
for mode in fp32 leto; do
  for comp in "" "--compile"; do
    .venv/Scripts/python.exe bench_suite.py $mode $comp --steps 30 2>/dev/null | grep BENCH | tee -a results/speedup_report.txt
  done
done
echo "=== DONE $(date) ===" | tee -a results/speedup_report.txt
