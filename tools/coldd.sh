#!/bin/bash
# coldd.sh CFG TAG [VAR=VALUE ...] : under the lock, start configs/CFG.json (server name coldd-TAG) with the extra env vars,
# run tools/coldd.py (CDARGS, default "4096,15000 256 2"), print the peak VRAM of the 3080 and min MemAvailable, stop.
# Do not read pp_dpm_sclk while measuring: it slowed the decode from 12 to 18-22 ms/token.
# Env: BIN replaces the --bin of the config; CDPY runs another client (tools/idle.py).
W="$(cd "$(dirname "$0")/.." && pwd)"; cd $W; c=$1; tag=$2; shift 2; exec 9>/tmp/inference-hillclimb.lock; flock 9
for i in $(seq 1 120); do ss -ltn | grep -q ':8089 ' || break; sleep 5; done
ss -ltn | grep -q ':8089 ' && { echo "port 8089 busy"; exit 1; }
mapfile -t L < <(python3 -I -c "import json,sys;[print(a) for a in json.load(open(sys.argv[1]))['launch']]" configs/$c.json)
for i in "${!L[@]}"; do
  [ "${L[$i]}" = "$c" ] && L[$i]=coldd-$tag
  [ -n "$BIN" ] && [ "${L[$i]}" = "--bin" ] && L[$((i+1))]=$BIN
done
[ "${L[0]}" = env ] && L=(env "$@" "${L[@]:1}")
"${L[@]}" 9>&-; p=$(cat srv.pid)
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; kill -0 $p 2>/dev/null || { echo "no server"; tail -3 logs/srv-coldd-$tag.log; exit 1; }; sleep 1; done
RXH=$(echo /sys/class/drm/card2/device/hwmon/hwmon*)
( while kill -0 $p 2>/dev/null; do echo "$(nvidia-smi --query-gpu=memory.used,temperature.gpu,clocks.sm,clocks.mem,pstate,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits | tr -d ' ' | tr , ' ') $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) $(date +%s) rx $(( $(cat $RXH/temp2_input)/1000 ))"; sleep 1; done > logs/gpu-coldd-$tag.log ) &
python3 -I tools/${CDPY:-coldd.py} ${CDARGS:-4096,15000 256 2} 2>&1 | tee logs/coldd-$tag.log
kill -0 $p 2>/dev/null && echo "server alive at the end" || echo "SERVER DIED: $(grep -iE 'error|abort|out of memory|assert' logs/srv-coldd-$tag.log | tail -2)"
kill -INT $p 2>/dev/null; for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done; kill -9 $p 2>/dev/null; rm -f srv.pid
awk '{if($1>v)v=$1;if(!m||$8<m)m=$8} END{printf "max 3080 vram %d MiB | min MemAvailable %d MiB\n",v,m}' logs/gpu-coldd-$tag.log | tee -a logs/coldd-$tag.log
sed -i "s|$HOME|~|g" logs/*coldd-$tag.log
