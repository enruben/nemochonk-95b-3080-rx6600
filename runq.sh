#!/bin/bash
# runq.sh NAME...  : serialized; runs the skill's bench on configs/NAME.json, samples both GPUs during the run
W="$(cd "$(dirname "$0")" && pwd)"; K=$HOME/.claude/skills/inference-optimisation/scripts; cd $W
exec 9>/tmp/inference-hillclimb.lock; flock 9
RXH=$(echo /sys/class/drm/card2/device/hwmon/hwmon*)   # RX 6600 sensors
for n in "$@"; do
  ( while :; do echo "$(nvidia-smi --query-gpu=utilization.gpu,memory.used,pcie.link.gen.current --format=csv,noheader,nounits | tr -d ' ') $(cat /sys/class/drm/card2/device/gpu_busy_percent) $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) $(( $(cat /sys/class/drm/card2/device/mem_info_gtt_used)/1048576 )) $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) $(nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits | tr -d ' ') $(( $(cat $RXH/temp2_input)/1000 )) $(( $(cat $RXH/power1_average)/1000000 )) $(sensors -u k10temp-pci-00c3 2>/dev/null | awk '/temp1_input/{print int($2)}')"; [ $(cat $RXH/temp2_input) -gt 100000 ] && { echo "THERMAL_ABORT RX junction >100C" >> logs/run-$n.log; ./stop.sh; }; sleep 2; done > logs/gpu-$n.log ) & sp=$!
  # Page-cache warm-up: the model (34.5 GiB) does not fit in the page cache, and loading the GPU tensors through mmap evicts
  # host experts. So: launch here, time the startup, run WARM (default 2) requests of 512 tokens on prompts outside the
  # bench panel, then bench the running server with a copy of the config without "launch" (startup_s is then not measured
  # by bench.py: see logs/run-NAME.log, line "startup").
  ok=0; python3 -I tools/warm.py configs/$n.json configs/.tmp-$n.json > logs/run-$n.log 2>&1 && \
  python3 -I $K/bench.py run configs/.tmp-$n.json --skip-cN --reps 6 >> logs/run-$n.log 2>&1 && ok=1; rm -f configs/.tmp-$n.json
  kill $sp
  sed -i "s|$HOME|~|g" logs/*-$n.log   # no absolute home paths in versioned logs
  [ $ok = 1 ] || { echo "$n: FAILED, nothing added to the ledger (see logs/run-$n.log, logs/srv-$n.log)"; sed -i "s|$HOME|~|g" logs/*-$n.log; continue; }
  r=$(tail -1 ledger.jsonl | python3 -I -c "import json,sys;d=json.loads(sys.stdin.read());print(d.get('c1_decode'),d.get('c1_all'),'prefill4k',d.get('prefill_4096'),'ttft',d.get('ttft_short_ms'),'startup',d.get('startup_s'),d.get('flags'),d.get('error',''))")
  # GPU stats over samples where the 3080 is busy (decode window)
  g=$(awk -F'[, ]' '$1>30{n++;nu+=$1;if($2>nm)nm=$2;au+=$4;if($5>am)am=$5;if($6>gt)gt=$6;if(!ra||$7<ra)ra=$7;if($3>pg)pg=$3} END{if(n)printf "3080 util %d%% vram %d MiB pcie-gen %d | RX util %d%% vram %d MiB gtt %d MiB | minRAMavail %d MiB",nu/n,nm,pg,au/n,am,gt,ra}' logs/gpu-$n.log)
  acc=$(grep -o 'draft acceptance[^,]*' logs/srv-$n.log 2>/dev/null | tail -1)
  th=$(awk '{split($6,a,","); if(a[1]>t3)t3=a[1]; if(a[2]>p3)p3=a[2]; if($7>tr)tr=$7; if($8>pr)pr=$8; if($9>tc)tc=$9} END{printf "max 3080 %d C %d W | RX junction %d C %d W | CPU %d C",t3,p3,tr,pr,tc}' logs/gpu-$n.log)
  echo "$n: c1 median $r | $g | $acc | $th"
done
$W/stop.sh
