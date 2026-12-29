# gen.py PROMPTS : greedy answers (800 tokens) of the running server, one per prompt, joined by blank lines (corpus text)
import json, sys, urllib.request
out = []
for p in open(sys.argv[1]):
    if not p.strip(): continue
    b = {'messages': [{'role': 'user', 'content': p.strip()}], 'temperature': 0, 'max_tokens': 900, 'cache_prompt': False}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    d = json.load(urllib.request.urlopen(r, timeout=3600))
    m = d['choices'][0]['message']; out.append(((m.get('reasoning_content') or '') + '\n\n' + (m.get('content') or '')).strip())
    print(len(out[-1]), file=sys.stderr, flush=True)
print('\n\n'.join(out))
