#!/bin/bash
# ab.sh CONFIG [LABEL] : T1 fast filter (one arm of C A C). Under the GPU lock: start the server with the args of
# configs/CONFIG.json (or CONFIG as a path), wait for /health, page cache step if mmap, 1 warm-up request, then 2 fixed prompts x N
# greedy tokens (cache_prompt false, temp 0). Prints one line: decode ms/token (from timings, mean and per prompt), prefill
# tok/s, min MemAvailable during the run, wall time, and, if the server prints them, the phase profile and the MoE cache
# stats of the measured window (see abparse.py).
# Env: BIN=other llama-server build; N (256) tokens per prompt; WARM_N tokens of the warm-up (64 pinned, 512 mmap); PCACHE (auto: 0 with
#      "-lm none", else 1); PROMPTS=file with one prompt per line (default: the two fixed below); KEEP=1 leaves the server up;
#      REUSE=1 measures the server already running (no start, no page cache step); EXTRA="args" appended to the server args.
#      Any other variable (LLAMA_*, GGML_*) reaches the server: e.g. LLAMA_MOE_CACHE_STATS=128 LLAMA_DECODE_PROF=1.
W="$(cd "$(dirname "$0")/.." && pwd)"; cd $W
cfg=$1; [ -f "$cfg" ] || cfg=configs/$1.json; [ -f "$cfg" ] || { echo "no config $1"; exit 1; }
lab=${2:-$(basename $cfg .json)}; N=${N:-256}; WARM_N=${WARM_N:-}
BIN=${BIN:-$HOME/src/llama.cpp-nemo/build/bin/llama-server}
mapfile -t ARGS < <(python3 -I -c "import json,sys;[print(a) for a in json.load(open(sys.argv[1]))['args']]" $cfg)
ARGS+=($EXTRA)
if [ -z "$PCACHE" ]; then PCACHE=1; for i in "${!ARGS[@]}"; do [ "${ARGS[$i]}" = "-lm" ] && [ "${ARGS[$((i+1))]}" = "none" ] && PCACHE=0; done; fi
[ -z "$WARM_N" ] && { [ "$PCACHE" = 0 ] && WARM_N=64 || WARM_N=512; }
t0=$(date +%s.%N)
exec 9>/tmp/inference-hillclimb.lock; flock 9
tl=$(date +%s.%N)
log=logs/srv-ab-$lab.log; mlog=logs/mem-ab-$lab.log
# REUSE guard: several agents share the port and srv.pid, and any start.sh stops the server that another one left with KEEP=1.
# So the running server must be the BIN of this call (each agent has its own build).
if [ "$REUSE" = 1 ]; then
  sp=$(cat srv.pid 2>/dev/null); exe=$(readlink /proc/$sp/exe 2>/dev/null)
  [ -n "$exe" ] && [ "$exe" = "$(readlink -f ${BIN/#\~\//$HOME/})" ] || { echo "$lab: REUSE refused: the running server is not the BIN of this call (pid ${sp:-none}, exe ${exe:-none}); another agent replaced it or it was rebuilt. Start it again with KEEP=1"; exit 1; }
fi
if [ "$REUSE" != 1 ]; then
  rm -f $mlog
  ./start.sh ab-$lab --bin $BIN -- "${ARGS[@]}" 9>&-
  ok=0
  for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat srv.pid) 2>/dev/null || break; sleep 0.5; done
  [ $ok = 1 ] || { echo "$lab: server did not start"; tail -5 $log; ./stop.sh; exit 1; }
  if [ "$PCACHE" != 0 ]; then
    pats=(); for i in "${!ARGS[@]}"; do [ "${ARGS[$i]}" = "-ot" ] && for y in ${ARGS[$((i+1))]//,/ }; do [[ $y == *=CPU ]] && pats+=("${y%=CPU}"); done; done
    python3 -I tools/pcache.py ~/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf "${pats[@]}" > /dev/null
  fi
fi
tr=$(date +%s.%N)
python3 -I tools/abparse.py run "$lab" $N $WARM_N "$log" "$mlog" "${PROMPTS:-}" "$t0" "$tl" "$tr"
rc=$?
[ "$KEEP" = 1 ] || [ "$REUSE" = 1 ] || ./stop.sh
sed -i "s|$HOME|~|g" $log 2>/dev/null
exit $rc
