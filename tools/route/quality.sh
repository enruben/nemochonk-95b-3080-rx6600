#!/bin/bash
# quality.sh tasks|ppl ARM... : quality of the lossy routing (LLAMA_ROUTE_*), 3080-only config (R2-V-T-R21 + host list), one lock per phase.
#  tasks: one server with LLAMA_ROUTE_KNOBS (hot): generates the exact-routing corpus text if missing, then tools/route/tasks.py per ARM.
#  ppl:   llama-perplexity per ARM over tools/route/corpus.txt (-c 1024, ubatch UB=4 so the routing applies), the first ARM must be
#         "exact": it writes the KL base (full-vocabulary logits, ~1.6 GB in KLDIR), the others report PPL, KL and same-top-1 against it.
# PEXTRA="args" appended to the llama-perplexity args (e.g. a different cache size for an exact-vs-exact control with another cache history).
# ARM: exact | bias=A | tau=T | bias=A+tau=T     Out: logs/route/
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd $W; mode=$1; shift
B=$HOME/src/llama.cpp-nemo-route/build/bin; KLDIR=${KLDIR:-$HOME/.cache/nemochonk-route}; UB=${UB:-4}
O=$W/logs/route; mkdir -p $O; KF=$O/knobs.txt
mapfile -t ARGS < <(python3 -I -c "import json,sys;[print(a) for a in json.load(open(sys.argv[1]))['args']]" configs/R2-V-T-R21.json)
export LLAMA_MOE_PIN_PARTIAL=1 LLAMA_MOE_COLD_WILLNEED=1 LLAMA_MOE_HOST_LIST=traces/cold-R21000.txt GGML_CUDA_MMVQ_ROWWARP=4 GGML_CUDA_MMVQ_ROWWARP_R=2
knob() { if [ "$1" = exact ]; then echo "bias=0" > $KF.tmp; echo "tau=0" >> $KF.tmp; else echo "$1" | tr '+' '\n' > $KF.tmp; fi; mv $KF.tmp $KF; }
exec 9>/tmp/inference-hillclimb.lock; flock 9
# another agent's server may still hold the port (KEEP=1 or a race on srv.pid): wait for it instead of killing it
for i in $(seq 1 120); do ss -ltn | grep -q ':8089 ' || break; sleep 5; done
: > $KF
if [ $mode = tasks ]; then
  LLAMA_ROUTE_KNOBS=$KF ./start.sh route-q --bin $B/llama-server -- "${ARGS[@]}" 9>&-
  ok=0; for i in $(seq 1 900); do curl -sf http://127.0.0.1:8089/health >/dev/null && { ok=1; break; }; kill -0 $(cat srv.pid) 2>/dev/null || break; sleep 1; done
  [ $ok = 1 ] || { echo "no server"; tail -5 logs/srv-route-q.log; ./stop.sh; exit 1; }
  if [ ! -s $O/corpus-gen.txt ]; then knob exact; python3 -I tools/route/gen.py tools/route/corpus.prompts > $O/corpus-gen.txt; wc -w $O/corpus-gen.txt; fi
  i=0; for arm in "$@"; do knob $arm; i=$((i+1)); python3 -I tools/route/tasks.py $O/tasks.json "$i:$arm"; done
  ./stop.sh; sed -i "s|$HOME|~|g" logs/srv-route-q.log
else
  PARGS=(); skip=0; for x in "${ARGS[@]}"; do [ $skip = 1 ] && { skip=0; continue; }; [ "$x" = --cache-ram ] && { skip=1; continue; }; PARGS+=("$x"); done
  for arm in "$@"; do
    knob $arm; [ $arm = exact ] && kl=() || kl=(--kl-divergence)
    LLAMA_ROUTE_KNOBS=$KF $B/llama-perplexity -m $HOME/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_XXS.gguf \
      -f tools/route/corpus.txt -c 1024 -b $UB -ub $UB --kl-divergence-base $KLDIR/base.kld "${kl[@]}" "${PARGS[@]}" $PEXTRA > $O/ppl-$arm.log 2>&1 9>&- &
    pid=$!; tools/memwatch.sh $pid logs/mem-route-ppl.log > /dev/null 2>&1 & mw=$!
    wait $pid; echo "$arm rc=$?"; kill $mw 2>/dev/null
    grep -E "^Final estimate|^Mean PPL|^Mean +KLD|^Same top|^Mean ln|RMS Δp|^PPL\(Q\)|^PPL\(base\)|^Cor\(" $O/ppl-$arm.log
    [ $arm = exact ] && mv $KLDIR/base.kld $KLDIR/base.kld.tmp 2>/dev/null && mv $KLDIR/base.kld.tmp $KLDIR/base.kld
    sed -i "s|$HOME|~|g" $O/ppl-$arm.log
  done
fi
