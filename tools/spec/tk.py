# tk.py [KS] [REPS] [SRVLOG]: cost t(k) of one forward pass over k new tokens on a warm server (127.0.0.1:8089). The prompt
# grows by k real tokens of tools/route/corpus.txt per request (/completion, raw tokens, cache_prompt, n_predict 1), so every
# request evaluates exactly k tokens on top of an exactly reused prefix (recurrent state at the end of the previous prompt).
# Blocks of REPS (default 256) requests per k. Prints the median wall prompt_ms (includes server overhead per request) and,
# if the server runs with LLAMA_DECODE_PROF=1 and SRVLOG is given, the engine's own time per ubatch (graph_compute, build, ...)
# from the decode_prof line printed every 128 ubatches (the last full line of each block).
import json, re, statistics, sys, urllib.request, os
U = 'http://127.0.0.1:8089'
KS = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '1,2,3,4,6,8').split(',')]
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 256
LOG = sys.argv[3] if len(sys.argv) > 3 else None
def post(path, body):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))
txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../route/corpus.txt')).read()
toks = post('/tokenize', {'content': txt})['tokens']
pos = 200
post('/completion', {'prompt': toks[:pos], 'n_predict': 1, 'cache_prompt': True, 'temperature': 0})
out = []
for k in KS:
    off = os.path.getsize(LOG) if LOG else 0; w = []; bad = 0
    for r in range(REPS):
        if pos + k > len(toks): sys.exit('corpus too short')
        pos += k
        t = post('/completion', {'prompt': toks[:pos], 'n_predict': 1, 'cache_prompt': True, 'temperature': 0})['timings']
        if t['prompt_n'] != k: bad += 1
        w.append(t['prompt_ms'])
    eng = ''
    if LOG:
        with open(LOG, 'rb') as f: f.seek(off); s = f.read().decode('utf-8', 'replace')
        L = [l for l in s.splitlines() if l.startswith('decode_prof:')]
        if L:
            m = re.search(r'\(([0-9]+) reused, ([0-9.]+) tok\) \| us: apply ([0-9.]+) build\+alloc ([0-9.]+) set_inputs ([0-9.]+) graph_compute ([0-9.]+)', L[-1])
            if m:
                ap, bu, si, gc = (float(m.group(i)) / 1000 for i in (3, 4, 5, 6))
                eng = (ap + bu + si + gc, gc, bu, int(m.group(1)), float(m.group(2)))
    out.append((k, statistics.median(w), eng, bad))
    print(k, f"wall {statistics.median(w):.2f}", eng, bad, flush=True)
t1 = out[0][2][0] if out[0][2] else None
print(f"k | wall prompt_ms | engine ms (apply+build+inputs+compute) | compute | build | reused/128 | tok/ubatch | t/k | t(k)/t(1)  (ctx end {pos})")
for k, w, e, bad in out:
    if e: print(f"{k} | {w:.2f} | {e[0]:.2f} | {e[1]:.2f} | {e[2]:.2f} | {e[3]} | {e[4]:.2f} | {e[0]/k:.2f} | {e[0]/t1:.2f}" + (f" | {bad} mismatches" if bad else ''))
    else: print(f"{k} | {w:.2f} | - | {bad} mismatches")
