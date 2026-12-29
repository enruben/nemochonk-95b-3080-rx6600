# idle.py [PAUSES] : decode after idle pauses, against the running server. For each pause (s, default 0,0,20,0,20,5,0,60,0):
# sleep, then 256 greedy tokens on a short prompt (cache_prompt off); prints ms/token (all, first 64) and per window of 64.
import json, sys, time, urllib.request
U = 'http://127.0.0.1:8089'
def run(n=256):
    d = {'prompt': 'Write a detailed essay about the history of bridges, from Roman arches to modern cable-stayed designs.',
         'n_predict': n, 'cache_prompt': False, 'temperature': 0, 'ignore_eos': True, 'stream': True}
    r = urllib.request.Request(U + '/completion', json.dumps(d).encode(), {'Content-Type': 'application/json'}); ts = []
    with urllib.request.urlopen(r, timeout=1800) as f:
        for line in f:
            if line.startswith(b'data: '):
                if json.loads(line[6:]).get('stop'): break
                ts.append(time.time())
    return [(b - a) * 1e3 for a, b in zip(ts, ts[1:])]
for p in map(float, (sys.argv[1] if len(sys.argv) > 1 else '0,0,20,0,20,5,0,60,0').split(',')):
    time.sleep(p); d = run()
    print(f"pause {p:g} s: all {sum(d) / len(d):.2f} first64 {sum(d[:64]) / 64:.2f} ms/tok | win64 " +
          ' '.join(f'{sum(d[i:i + 64]) / len(d[i:i + 64]):.1f}' for i in range(0, len(d), 64)), flush=True)
