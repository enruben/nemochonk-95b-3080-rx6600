#!/bin/bash
# trace-all.sh NAME PROMPTS.txt N_PREDICT : like trace.sh, 3080 only (R2-A layout: all 28 MoE layers on host, mmap, cache 5400):
# routing trace of ALL MoE layers. BIN= other build. Output traces/NAME.trace + traces/NAME.txt.
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; pf=$2; N=$3; mkdir -p $W/traces
PAT='ffn_(up|down)_exps'
exec 9>/tmp/inference-hillclimb.lock; flock 9
rm -f $W/traces/$n.trace
LLAMA_MOE_CACHE_TRACE=$W/traces/$n.trace $W/start.sh trace-$n --bin ${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server} -- --device CUDA0 -ngl 99 -fit off -t 10 -tb 10 --cache-ram 0 \
  -ot "$PAT=CPU" --moe-cache-mib 5400 --moe-cache-cpu-share 0.8 9>&-
ok=0
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat $W/srv.pid) 2>/dev/null || break; sleep 1; done
if [ $ok = 1 ]; then
  python3 -I - "$pf" $N > $W/traces/$n.txt <<'P'
import json, sys, urllib.request
for p in open(sys.argv[1]):
    if not p.strip(): continue
    b = {'messages': [{'role': 'user', 'content': p.strip()}], 'temperature': 0, 'max_tokens': int(sys.argv[2]), 'cache_prompt': False}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(r, timeout=1800))['timings']
    print(t['prompt_n'], t['predicted_n'], round(t['predicted_per_second'], 1), p.strip()[:60], flush=True)
P
else echo "$n: server did not start"; tail -5 $W/logs/srv-trace-$n.log; fi
$W/stop.sh; sed -i "s|$HOME|~|g" $W/logs/srv-trace-$n.log; ls -la $W/traces/$n.*; cat $W/traces/$n.txt
