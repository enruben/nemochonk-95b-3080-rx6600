#!/bin/bash
# pp.sh NAME [env...] -- server args : start server under lock, measure prompt time for 1k/2k/4k/8k-token raw prompts (2 reps)
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; shift; [ "$1" = "--" ] && shift
BIN=${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server}
exec 9>/tmp/inference-hillclimb.lock; flock 9
$W/start.sh pp-$n --bin $BIN -- "$@" 9>&-
ok=0
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat $W/srv.pid) 2>/dev/null || break; sleep 1; done
if [ $ok = 1 ]; then
# page cache: host tensors (-ot ...=CPU) resident, GPU tensors dropped (tools/pcache.py); PCACHE=0 skips (pinned -lm none)
  set -f; pats=(); prev=; for x in "$@"; do [ "$prev" = -ot ] && for y in ${x//,/ }; do [[ $y == *=CPU ]] && pats+=("${y%=CPU}"); done; prev=$x; done; set +f
  [ "${PCACHE:-1}" = 0 ] || python3 -I $W/tools/pcache.py ~/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf "${pats[@]}"
  echo "vram 3080 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) RX $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB"
  python3 -I $W/tools/pp.py ${PPN:-1024,2048,4096,8192}
else echo "$n: server did not start"; tail -5 $W/logs/srv-pp-$n.log; fi
$W/stop.sh
sed -i "s|$HOME|~|g" $W/logs/srv-pp-$n.log
