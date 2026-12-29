#!/bin/bash
# sess.sh CONFIG LABEL "EXTRA SERVER ARGS" CMD... : under the GPU lock, start the server of configs/CONFIG.json (its launch: env +
# ./start.sh) with EXTRA appended to its args and LABEL as the log name, wait for /health, WARM (default 1) warm-up requests of
# 512 greedy tokens, run CMD (any command; the server is at 127.0.0.1:8089), stop. Env SBIN=other llama-server build. Extra
# env vars (LLAMA_*, GGML_*) reach the server. The page-cache step of warm.py is skipped (pinned partial + WILLNEED cold tail).
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd $W
cfg=configs/$1.json; lab=$2; extra=$3; shift 3
exec 9>/tmp/inference-hillclimb.lock; flock 9
ss -ltn | grep -q ':8089 ' && { echo "port 8089 busy"; exit 1; }
mapfile -t L < <(python3 -I -c "
import json,sys; c=json.load(open(sys.argv[1])); a=c['launch']; i=a.index('./start.sh'); a[i+1]=sys.argv[2]
[print(x) for x in a]" $cfg spec-$lab)
if [ -n "$SBIN" ]; then for i in "${!L[@]}"; do [ "${L[$i]}" = "--bin" ] && L[$((i+1))]=$SBIN; done; fi
"${L[@]}" $extra 9>&-
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && break; kill -0 $(cat srv.pid) 2>/dev/null || { echo "$lab: server died"; tail -5 logs/srv-spec-$lab.log; exit 1; }; sleep 1; done
python3 -I - <<'PY'
import json, os, urllib.request
P = ["Describe in detail how a modern CPU pipeline handles branch misprediction, with examples.",
     "Escribe una guía detallada para plantar un huerto urbano en un balcón, con calendario por estaciones."]
for i in range(int(os.environ.get('WARM', 1))):
    b = {'messages': [{'role': 'user', 'content': P[i % 2]}], 'temperature': 0, 'max_tokens': 512, 'cache_prompt': False}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(r, timeout=1800))['timings']
    print(f"warm {i}: {t['predicted_per_second']:.2f} t/s", flush=True)
PY
"$@" 9>&-
rc=$?
./stop.sh; sed -i "s|$HOME|~|g" logs/srv-spec-$lab.log logs/mem-spec-$lab.log 2>/dev/null
exit $rc
