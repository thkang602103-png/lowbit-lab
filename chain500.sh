#!/bin/bash
# fp32ctrl500m 종료 감시 후 leto500m 자동 발사
cd "C:/Users/강/Desktop/lowbit-lab"
while true; do
  cnt=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -like '*fp32ctrl500m*' } | Measure-Object).Count" 2>/dev/null | tr -d '\r\n ' | tail -c 3)
  if [ "$cnt" = "0" ]; then break; fi
  sleep 180
done
echo "$(date): fp32ctrl500m exited, launching leto500m" >> results/chain_events.txt
nohup .venv/Scripts/python.exe run_train.py --run_name leto500m --d 1280 --n_layer 20 --batch_size 16 --steps 20000 --lr 6e-4 --grad_accum 2 > results/leto500m_out.txt 2>&1 &
echo "$(date): leto500m launched" >> results/chain_events.txt
