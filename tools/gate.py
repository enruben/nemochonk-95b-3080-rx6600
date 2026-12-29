# gate.py : T3 gates against the running server (port 8089). Prints one line per step and a final GATE_OK / GATE_FAIL.
#  1. prefill ladder with needles: documents of ~1K, 4K, 4K, 8K and ~15.3K tokens (context 16384), cache_prompt off; each has two
#     random codes (at ~50 % and ~97 % of the text) that the answer must reproduce exactly.
#  2. long session: N (default 20) generations of 512 tokens, decode tok/s of each (drift = thermal or cache trouble).
import json, random, sys, time, urllib.request
U = 'http://127.0.0.1:8089'; random.seed(7)
def post(p, d, t=1800):
    r = urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
W = ('river granite lantern orchard copper signal meadow harbor thread window ledger compass velvet engine marble '
     'garden pocket silver bridge candle forest paper anchor mirror tunnel basket feather hammer island ladder').split()
def sent(): return ' '.join(random.choice(W) for _ in range(random.randint(8, 14))).capitalize() + '. '
def ntok(s): return len(post('/tokenize', {'content': s})['tokens'])
def doc(target):
    parts = []; s = ''
    while True:
        parts += [sent() for _ in range(40)]; s = ''.join(parts)
        if ntok(s) >= target: break
    while ntok(''.join(parts)) > target: parts = parts[:-3]
    c1, c2 = ('%06d' % random.randrange(10**6) for _ in range(2))
    parts.insert(len(parts) // 2, f'The archive code for section alpha is {c1}. ')
    parts.insert(int(len(parts) * 0.97), f'The archive code for section omega is {c2}. ')
    return ''.join(parts), c1, c2
ok = True
for target in (1000, 4000, 4000, 8000, 15300):
    d, c1, c2 = doc(target)
    m = [{'role': 'user', 'content': d + '\n\nWhat are the archive codes for section alpha and section omega? Answer with the two codes only.'}]
    t = time.time()
    try:
        r = post('/v1/chat/completions', {'messages': m, 'max_tokens': 600, 'temperature': 0, 'cache_prompt': False})
        a = r['choices'][0]['message'].get('content') or ''; tm = r.get('timings', {}); good = c1 in a and c2 in a
        print(f"needle {target}: prompt {r['usage']['prompt_tokens']} tok, prefill {tm.get('prompt_per_second', 0):.0f} tok/s, "
              f"decode {tm.get('predicted_per_second', 0):.1f} tok/s, {time.time() - t:.1f} s, {'FOUND' if good else 'MISSING ' + repr(a[:80])}", flush=True)
    except Exception as e: good = False; print(f'needle {target}: ERROR {e}', flush=True)
    ok &= good
N = int(sys.argv[1]) if len(sys.argv) > 1 else 20; rates = []
for i in range(N):
    try:
        r = post('/v1/chat/completions', {'messages': [{'role': 'user', 'content': f'Write a detailed technical essay, part {i + 1}, about {random.choice(W)} and {random.choice(W)} in engineering.'}],
                                          'max_tokens': 512, 'temperature': 0, 'cache_prompt': False})
        rates.append(r['timings']['predicted_per_second']); n = r['usage']['completion_tokens']
        if n < 400: ok = False; print(f'session {i}: only {n} tokens', flush=True)
    except Exception as e: ok = False; print(f'session {i}: ERROR {e}', flush=True); break
if rates:
    print('session tok/s:', ' '.join(f'{x:.1f}' for x in rates), flush=True)
    a, b = sum(rates[:5]) / len(rates[:5]), sum(rates[-5:]) / len(rates[-5:])
    print(f'session first5 {a:.1f} last5 {b:.1f} drift {100 * (b / a - 1):+.1f} %', flush=True)
    if b < 0.93 * a: ok = False
print('GATE_OK' if ok else 'GATE_FAIL')
