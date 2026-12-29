# coldd.py [SIZES] [N] [REPS] : decode right after a large prefill, against the running server (port 8089).
# For each size (default 4096,15000) and rep: COLD = prompt of SIZE tokens, cache_prompt off, N (256) greedy tokens streamed;
# WARM = the same prompt again with cache_prompt on (no prefill, same context, same tokens, cache warmed by COLD).
# PAUSE=S (env): the cold decode is replaced by a prefill-only request, S seconds of pause and the decode on the cached prompt.
# Prints TTFT, prefill tok/s, mean ms/token of the first 64 and of all N, and ms/token per window of 32 tokens.
import json, os, sys, time, urllib.request
S = os.path.expanduser('~/src/llama.cpp-nemo/')   # same fixed corpus as tools/pp.py
U = 'http://127.0.0.1:8089'
def post(p, d):
    r = urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))
def majflt():   # major page faults of the server (file pages read from disk: the cold experts by mmap)
    try: return int(open(f'/proc/{open("srv.pid").read().strip()}/stat').read().rsplit(')', 1)[1].split()[9])
    except Exception: return -1
def stream(toks, n, cache):
    d = {'prompt': toks, 'n_predict': n, 'cache_prompt': cache, 'temperature': 0, 'ignore_eos': True, 'stream': True}
    r = urllib.request.Request(U + '/completion', json.dumps(d).encode(), {'Content-Type': 'application/json'})
    t0 = time.time(); ts = []; tm = {}
    with urllib.request.urlopen(r, timeout=1800) as f:
        for line in f:
            if not line.startswith(b'data: '): continue
            ev = json.loads(line[6:])
            if ev.get('stop'): tm = ev.get('timings', {}); break
            ts.append(time.time())
            if len(ts) == 1: global F1; F1 = majflt()
    return t0, ts, tm
base = ''.join(open(S + p, errors='replace').read() for p in ('docs/build.md', 'docs/moe-cache.md', 'tools/server/README.md'))
toks = post('/tokenize', {'content': base * 6})['tokens']
sizes = [int(x) for x in (sys.argv[1] if len(sys.argv) > 1 else '4096,15000').split(',')]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 256; reps = int(sys.argv[3]) if len(sys.argv) > 3 else 2
PAUSE = float(os.environ['PAUSE']) if 'PAUSE' in os.environ else None
assert len(toks) >= max(sizes) + 1000 * reps, len(toks)
for rep in range(reps):
    for n in sizes:
        p = toks[1000 * rep + 7 * n % 991:][:n]
        for kind, cache in (('cold', False), ('warm', True)):
            if kind == 'cold' and PAUSE is not None:   # prefill alone, a pause, then the decode on the cached prompt
                post('/completion', {'prompt': p, 'n_predict': 1, 'cache_prompt': True, 'temperature': 0}); time.sleep(PAUSE); kind = f'pause{PAUSE:g}'; cache = True
            f0 = majflt(); t0, ts, tm = stream(p, N, cache); f1 = majflt()
            d = [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]   # inter-token gaps: d[0] is token 1 -> 2
            w = [sum(d[i:i + 32]) / len(d[i:i + 32]) for i in range(0, len(d), 32)]
            print(f"t={t0:.0f} {kind} n={n} rep={rep} ttft {1e3 * (ts[0] - t0):.0f} ms pp {tm.get('prompt_per_second', 0):.0f} tok/s "
                  f"first64 {sum(d[:64]) / 64:.2f} all {sum(d) / len(d):.2f} ms/tok majflt pre {F1 - f0} dec {f1 - F1} | win32 " + ' '.join(f'{x:.1f}' for x in w), flush=True)
