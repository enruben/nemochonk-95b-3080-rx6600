#!/bin/bash
# prof.sh NAME N_PREDICT -- server args...   (env vars set by the caller reach the server; BIN selects the build)
# Runs under the GPU lock: starts the server, warms up with one request, runs one greedy request of N_PREDICT tokens, stops it.
# Server log: logs/srv-prof-NAME.log. Prints the request timings.
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; N=$2; shift 3
BIN=${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server}
exec 9>/tmp/inference-hillclimb.lock; flock 9
$W/start.sh prof-$n --bin $BIN -- "$@" 9>&-
ok=0
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat $W/srv.pid) 2>/dev/null || break; sleep 1; done
if [ $ok = 1 ]; then
  P='{"messages":[{"role":"user","content":"Write a detailed essay about the history of bridges, from Roman arches to modern cable-stayed designs."}],"temperature":0,"cache_prompt":false,"max_tokens":'
  curl -s http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d "${P}16}" >/dev/null
  curl -s http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' -d "${P}$N}" | python3 -I -c "import json,sys;d=json.load(sys.stdin);print('$n',d.get('timings'))"
else echo "$n: server did not start"; tail -5 $W/logs/srv-prof-$n.log; fi
$W/stop.sh
