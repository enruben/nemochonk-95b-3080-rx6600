#!/bin/bash
# synth.sh CONFIG M... : t(k) inside the speculative loop. Per M: own server (tools/spec/sess.sh) with ngram-simple (lookup 1
# token, draft M tokens) and synthetic acceptance of every draft token (--spec-synth-rates 1,...,1), LLAMA_SPEC_PROF=1; a
# repetitive prompt keeps a draft available every cycle, so each target pass verifies k = M+1 tokens. Prints the spec_prof lines
# (ms/cycle of the target decode with its sync = t(k); checkpoint save; tok/cycle). Output text is not valid (synthetic).
W="$(cd "$(dirname "$0")/../.." && pwd)"; cd $W; cfg=$1; shift
for M in "$@"; do
  r=$(python3 -I -c "import sys;print(','.join(['1']*int(sys.argv[1])))" $M)
  LLAMA_SPEC_PROF=1 tools/spec/sess.sh $cfg synth-m$M "--spec-type ngram-simple --spec-ngram-simple-size-n 1 --spec-ngram-simple-size-m $M --spec-synth-rates $r" \
    python3 -I -c "
import json, urllib.request
for i in range(2):
    b = {'messages': [{'role': 'user', 'content': 'Repeat the line \"alpha beta gamma delta epsilon\" 400 times, one per line, nothing else.'}], 'temperature': 0, 'max_tokens': 1500, 'cache_prompt': False}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(r, timeout=3600))['timings']
    print('M=$M', 'tps', round(t['predicted_per_second'], 2), 'draft', t.get('draft_n'), 'acc', t.get('draft_n_accepted'), flush=True)
"
  echo "M=$M k=$((M+1))"; grep "spec_prof:" logs/srv-spec-synth-m$M.log | tail -4
done
