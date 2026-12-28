#!/bin/bash
# ppd.sh NAME -- server args : one server load (under the GPU lock), prefill at PPN sizes (2 reps, tools/pp.py)
# and then decode (DN tokens, DREP greedy requests, ms/token). Env: BIN, PPN (default 1024,4096), DN (128), DREP (2).
# Env vars set by the caller reach the server. Server log: logs/srv-ppd-NAME.log.
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; shift; [ "$1" = "--" ] && shift
BIN=${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server}
exec 9>/tmp/inference-hillclimb.lock; flock 9
$W/start.sh ppd-$n --bin $BIN -- "$@" 9>&-
ok=0
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat $W/srv.pid) 2>/dev/null || break; sleep 1; done
if [ $ok = 1 ]; then
  echo "load vram 3080 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) RX $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB"
  python3 -I $W/tools/pp.py ${PPN:-1024,4096}
  echo "after pp vram 3080 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) RX $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB"
  P='{"messages":[{"role":"user","content":"Write a detailed essay about the history of bridges, from Roman arches to modern cable-stayed designs."}],"temperature":0,"cache_prompt":false,"max_tokens":'
  for r in $(seq 1 ${DREP:-2}); do
    curl -s http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d "${P}${DN:-128}}" | \
      python3 -I -c "import json,sys;t=json.load(sys.stdin)['timings'];print(f\"decode n={t['predicted_n']} ms/tok={t['predicted_per_token_ms']:.2f} tok/s={t['predicted_per_second']:.2f} pp_ms={t['prompt_ms']:.0f}\")"
  done
else echo "$n: server did not start"; tail -5 $W/logs/srv-ppd-$n.log; fi
$W/stop.sh
sed -i "s|$HOME|~|g" $W/logs/srv-ppd-$n.log
