#!/bin/bash
# smoke.sh NAME -- server args : under the GPU lock, start the server, wait for health, ask 5 fixed questions (temp 0,
# reasoning_effort low, up to 900 tokens), sample both GPUs (util, clocks, VRAM) while answering, stop. Answers in logs/smoke-NAME.txt
W="$(cd "$(dirname "$0")/.." && pwd)"; n=$1; shift; [ "$1" = "--" ] && shift
BIN=${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server}
exec 9>/tmp/inference-hillclimb.lock; flock 9
$W/start.sh smoke-$n --bin $BIN -- "$@" 9>&-
ok=0; t0=$(date +%s)
for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat $W/srv.pid 2>/dev/null) 2>/dev/null || break; sleep 1; done
echo "$n: health ok=$ok after $(( $(date +%s)-t0 )) s; vram 3080 $(nvidia-smi --query-gpu=memory.used --format=csv,noheader) RX $(( $(cat /sys/class/drm/card2/device/mem_info_vram_used)/1048576 )) MiB; MemAvailable $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo) MiB"
if [ $ok = 1 ]; then
  ( while :; do echo "$(nvidia-smi --query-gpu=utilization.gpu,clocks.sm,memory.used --format=csv,noheader,nounits|tr -d ' ') RX $(cat /sys/class/drm/card2/device/gpu_busy_percent) $(grep '\*' /sys/class/drm/card2/device/pp_dpm_sclk|awk '{print $2}') $(grep '\*' /sys/class/drm/card2/device/pp_dpm_mclk|awk '{print $2}')"; sleep 0.5; done > $W/logs/smokegpu-$n.log ) & sp=$!
  python3 -I - "$W/logs/smoke-$n.txt" <<'PY'
import json, sys, urllib.request
Q = ["What is heavier, a kilogram of feathers or a kilogram of iron? Answer briefly and explain.",
     "If I have 3 apples and eat one, then buy 5 more, how many apples do I have? Show the steps.",
     "¿Cuál es la capital de Australia y por qué no es Sídney?",
     "A train leaves at 14:40 and the trip takes 2 hours and 35 minutes. At what time does it arrive?",
     "Write a Python function that returns the n-th Fibonacci number iteratively, with a short docstring."]
out = open(sys.argv[1], 'w')
for q in Q:
    b = {'messages': [{'role': 'user', 'content': q}], 'temperature': 0, 'max_tokens': 900, 'cache_prompt': False, 'chat_template_kwargs': {'reasoning_effort': 'low'}}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=900)); t = d['timings']
    m = d['choices'][0]['message']; s = f"### {q}\n{m['content']}\n[reasoning {len(m.get('reasoning_content') or '')} chars | finish {d['choices'][0]['finish_reason']} | prompt {t['prompt_n']} tok {t['prompt_per_second']:.1f} t/s | gen {t['predicted_n']} tok {t['predicted_per_second']:.2f} t/s]\n"
    out.write(s); out.flush(); print(s, flush=True)
PY
  kill $sp
  awk '{split($1,a,","); if(a[1]>30){n++;u+=a[1];r+=$3; s[$4]++}} END{if(n){printf "decode samples %d: 3080 util %d%%, RX busy %d%%, RX sclk:", n,u/n,r/n; for(k in s) printf " %s(%d)",k,s[k]; print ""}}' $W/logs/smokegpu-$n.log
fi
$W/stop.sh; sleep 1; tail -1 $W/logs/mem-smoke-$n.log
sed -i "s|$HOME|~|g" $W/logs/srv-smoke-$n.log
