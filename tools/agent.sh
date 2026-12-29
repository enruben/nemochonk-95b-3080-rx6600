#!/bin/bash
# gate.sh NAME [N] : agent-style long-context session (tools/agent.py) of configs/NAME.json under the lock: starts it, runs tools/gate.py, samples both GPUs and RAM, stops.
W="$(cd "$(dirname "$0")/.." && pwd)"; cd $W; n=$1; exec 9>/tmp/inference-hillclimb.lock; flock 9
for i in $(seq 1 120); do ss -ltn | grep -q ':8089 ' || break; sleep 5; done
mapfile -t L < <(python3 -I -c "import json,sys;[print(a) for a in json.load(open(sys.argv[1]))['launch']]" configs/$n.json)
for i in "${!L[@]}"; do [ "${L[$i]}" = "$n" ] && L[$i]=agent-$n; done
"${L[@]}" 9>&-; p=$(cat srv.pid)
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; kill -0 $p 2>/dev/null || { echo "no server"; tail -3 logs/srv-agent-$n.log; exit 1; }; sleep 1; done
RXH=$(echo /sys/class/drm/card2/device/hwmon/hwmon*)
( while kill -0 $p 2>/dev/null; do echo "$(nvidia-smi --query-gpu=memory.used,temperature.gpu --format=csv,noheader,nounits | tr -d ' ') $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) $(( $(cat /sys/class/drm/card2/device/mem_info_gtt_used)/1048576 )) $(( $(cat $RXH/temp2_input)/1000 )) $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; sleep 2; done > logs/gpu-agent-$n.log ) &
python3 -I tools/agent.py ${2:-60000} 2>&1 | tee logs/agent-$n.log
kill -0 $p 2>/dev/null && echo "server alive at the end" || echo "SERVER DIED: $(grep -iE 'error|abort|out of memory|assert' logs/srv-agent-$n.log | tail -2)"
kill $p 2>/dev/null; for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done; kill -9 $p 2>/dev/null; rm -f srv.pid
awk -F'[, ]' '{if($1>v)v=$1;if($2>t)t=$2;if($3>rv)rv=$3;if($4>g)g=$4;if($5>rt)rt=$5;if(!m||$6<m)m=$6} END{printf "max 3080 vram %d MiB %d C | RX vram %d MiB gtt %d MiB %d C | min MemAvailable %d MiB\n",v,t,rv,g,rt,m}' logs/gpu-agent-$n.log | tee -a logs/agent-$n.log
sed -i "s|$HOME|~|g" logs/*agent-$n.log
