#!/bin/bash
# leto500m 종료 감시 후 fp32ctrl500m-3e4 자동 발사 (정직한 대조군)
cd "C:/Users/강/Desktop/lowbit-lab"
while true; do
  cnt=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -like '*leto500m*' } | Measure-Object).Count" 2>/dev/null | tr -d '\r\n ' | tail -c 3)
  if [ "$cnt" = "0" ]; then break; fi
  sleep 180
done
echo "$(date): leto500m exited, launching fp32ctrl500m-3e4" >> results/chain_events.txt
nohup .venv/Scripts/python.exe run_train.py --run_name fp32ctrl500m3e4 --d 1280 --n_layer 20 --batch_size 8 --steps 20000 --lr 3e-4 --grad_accum 4 --control_fp32 > results/fp32ctrl500m3e4_out.txt 2>&1 &
echo "$(date): fp32ctrl500m3e4 launched" >> results/chain_events.txt
