#!/bin/bash
# check.sh NAME BIN -- server args...  : starts BIN, runs greedy.py twice (runs a and b), stops. Output in logs/greedy-NAME-{a,b}.json
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; BIN=$2; shift 3
exec 9>/tmp/inference-hillclimb.lock; flock 9
$W/start.sh chk-$n --bin $BIN -- "$@" 9>&-
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; kill -0 $(cat $W/srv.pid) 2>/dev/null || { echo "$n: no server"; exit 1; }; sleep 1; done
# page cache: host tensors (-ot ...=CPU) resident, GPU tensors dropped (tools/pcache.py); PCACHE=0 skips (pinned -lm none)
set -f; pats=(); prev=; for x in "$@"; do [ "$prev" = -ot ] && for y in ${x//,/ }; do [[ $y == *=CPU ]] && pats+=("${y%=CPU}"); done; prev=$x; done; set +f
[ "${PCACHE:-1}" = 0 ] || python3 -I $W/tools/pcache.py ~/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${NEMO_QUANT:-IQ3_XXS}.gguf "${pats[@]}"
for r in a b; do python3 -I $W/tools/greedy.py run $W/logs/greedy-$n-$r.json; done
$W/stop.sh; sed -i "s|$HOME|~|g" $W/logs/srv-chk-$n.log
