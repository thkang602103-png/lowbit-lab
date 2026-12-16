#!/bin/bash
# fp32ctrl6e4 종료를 감시하다가 끝나면 leto6e4를 자동 발사
cd "C:/Users/강/Desktop/lowbit-lab"
while true; do
  cnt=$(powershell -NoProfile -Command "(Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | Where-Object { \$_.CommandLine -like '*fp32ctrl6e4*' } | Measure-Object).Count" 2>/dev/null | tr -d '\r\n ' | tail -c 3)
  if [ "$cnt" = "0" ]; then break; fi
  sleep 120
done
echo "$(date): fp32ctrl6e4 exited, launching leto6e4" >> results/chain_events.txt
nohup .venv/Scripts/python.exe run_train.py --run_name leto6e4 --d 768 --n_layer 12 --batch_size 32 --steps 120000 --lr 6e-4 > results/leto6e4_out.txt 2>&1 &
echo "$(date): leto6e4 launched" >> results/chain_events.txt
