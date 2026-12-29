# rep.py LABEL [N] : 2 greedy requests of N (1500) tokens of a repetitive answer on the running server; prints decode tok/s and drafts.
import json, sys, urllib.request
for i in range(2):
    b = {'messages': [{'role': 'user', 'content': 'Repeat the line "alpha beta gamma delta epsilon" 400 times, one per line, nothing else.'}],
         'temperature': 0, 'max_tokens': int(sys.argv[2]) if len(sys.argv) > 2 else 1500, 'cache_prompt': False}
    r = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(r, timeout=3600))['timings']
    print(sys.argv[1], 'tps', round(t['predicted_per_second'], 2), 'ms/tok', round(1000 / t['predicted_per_second'], 2), 'gen', t['predicted_n'],
          'draft', t.get('draft_n'), 'acc', t.get('draft_n_accepted'), flush=True)
