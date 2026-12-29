#!/bin/bash
# speed.sh LABEL A|T ARM... : T1 of the lossy routing in one locked session (as ab.sh measures, tools/abparse.py), one server with
# LLAMA_ROUTE_KNOBS (hot), ROWWARP on, profiles LLAMA_MOE_CACHE_STATS=128 LLAMA_TOKEN_PROF=1 GGML_CUDA_HPROF=1.
# A: reparto A with pin (configs/R1-B-rx8-cs8-t10-pin.json). T: 3080 only (configs/R2-V-T-R21.json + host list R21000).
# ARM: exact | bias=A | tau=T | bias=A+tau=T. OFF=1: no LLAMA_ROUTE_KNOBS (true off build path; the ARMs are labels only).
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd $W
lab=$1; cfg=$2; shift 2; N=${N:-256}; WARM_N=${WARM_N:-64}
BIN=$HOME/src/llama.cpp-nemo-route/build/bin/llama-server; O=$W/logs/route; mkdir -p $O; KF=$O/knobs-speed.txt; printf 'bias=0\ntau=0\n' > $KF
export GGML_CUDA_MMVQ_ROWWARP=4 GGML_CUDA_MMVQ_ROWWARP_R=2 LLAMA_MOE_CACHE_STATS=128 LLAMA_TOKEN_PROF=1 GGML_CUDA_HPROF=1
if [ $cfg = A ]; then C=configs/R1-B-rx8-cs8-t10-pin.json
else C=configs/R2-V-T-R21.json; export LLAMA_MOE_PIN_PARTIAL=1 LLAMA_MOE_COLD_WILLNEED=1 LLAMA_MOE_HOST_LIST=traces/cold-R21000.txt; fi
mapfile -t ARGS < <(python3 -I -c "import json,sys;[print(a) for a in json.load(open(sys.argv[1]))['args']]" $C)
[ "$OFF" = 1 ] || export LLAMA_ROUTE_KNOBS=$KF
t0=$(date +%s.%N)
exec 9>/tmp/inference-hillclimb.lock; flock 9
# another agent's server may still hold the port (KEEP=1 or a race on srv.pid): wait for it instead of killing it
for i in $(seq 1 120); do ss -ltn | grep -q ':8089 ' || break; sleep 5; done
tl=$(date +%s.%N)
log=logs/srv-ab-$lab.log; mlog=logs/mem-ab-$lab.log; rm -f $mlog
./start.sh ab-$lab --bin $BIN -- "${ARGS[@]}" 9>&-
ok=0; for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat srv.pid) 2>/dev/null || break; sleep 0.5; done
[ $ok = 1 ] || { echo "$lab: server did not start"; tail -5 $log; ./stop.sh; exit 1; }
for arm in "$@"; do
  if [ "$arm" = exact ]; then printf 'bias=0\ntau=0\n' > $KF.tmp; else echo "$arm" | tr '+' '\n' > $KF.tmp; fi
  mv $KF.tmp $KF
  n0=$(wc -l < $log); tr=$(date +%s.%N)
  python3 -I tools/abparse.py run "$lab-$arm" $N $WARM_N "$log" "$mlog" "" "$t0" "$tl" "$tr" | cut -c1-600
  tail -n +$((n0+1)) $log > $O/slice-$lab-$arm-$(date +%H%M%S).log
done
./stop.sh
sed -i "s|$HOME|~|g" $log 2>/dev/null
