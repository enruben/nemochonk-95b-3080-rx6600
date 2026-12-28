import json, sys, urllib.request, random
import os; S = os.path.expanduser('~/src/llama.cpp-nemo/')   # fixed corpus (read only), independent of this repo's notes
base = ''.join(open(S + p, errors='replace').read() for p in ('docs/build.md', 'docs/moe-cache.md', 'tools/server/README.md'))
def post(p, d):
    r = urllib.request.Request('http://127.0.0.1:8089' + p, json.dumps(d).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=600))
toks = post('/tokenize', {'content': base * 4})['tokens']
post('/completion', {'prompt': toks[:512], 'n_predict': 1, 'cache_prompt': False})
for rep in range(2):
    for n in map(int, sys.argv[1].split(',')):
        off = 1000 * rep + n % 977
        t = post('/completion', {'prompt': toks[off:off + n], 'n_predict': 1, 'cache_prompt': False, 'temperature': 0})['timings']
        print(f"n={t['prompt_n']} ms={t['prompt_ms']:.1f} tok/s={t['prompt_per_second']:.1f}", flush=True)
