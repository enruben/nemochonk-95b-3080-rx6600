# agent.py [TOKENS] : agent-style session against the running server (port 8089): one conversation that grows to ~TOKENS with
# cache_prompt on (each turn adds a ~4K-token "tool output" holding a code), then recall of early/middle/late codes, a 512-token
# generation at depth, a tool call at depth, and a full re-read of the whole context (what a context compaction or edit costs).
import json, random, sys, time, urllib.request
U = 'http://127.0.0.1:8089'; random.seed(11); T = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
def post(p, d, t=3600):
    r = urllib.request.Request(U + p, json.dumps(d).encode(), {'Content-Type': 'application/json'})
    return json.loads(urllib.request.urlopen(r, timeout=t).read())
W = ('river granite lantern orchard copper signal meadow harbor thread window ledger compass velvet engine marble '
     'garden pocket silver bridge candle forest paper anchor mirror tunnel basket feather hammer island ladder').split()
def doc(n): return ''.join(' '.join(random.choice(W) for _ in range(random.randint(8, 14))).capitalize() + '. ' for _ in range(n))
def chat(m, n, **k):
    t = time.time(); r = post('/v1/chat/completions', dict({'messages': m, 'max_tokens': n, 'temperature': 0, 'cache_prompt': True}, **k))
    tm = r.get('timings', {}); msg = r['choices'][0]['message']
    return msg, r['usage']['prompt_tokens'], tm.get('prompt_n', 0), tm.get('prompt_per_second', 0), tm.get('predicted_per_second', 0), time.time() - t
m = [{'role': 'system', 'content': 'You are a coding agent. Tool outputs arrive as user messages. Be brief.'}]; codes = []; ok = True; i = 0
while True:
    i += 1; c = '%06d' % random.randrange(10**6); codes.append(c); d = doc(330)
    m.append({'role': 'user', 'content': f'[tool output {i}]\n{d[:len(d)//2]}The build code for step {i} is {c}. {d[len(d)//2:]}\n\nReply with the build code for step {i} only.'})
    try: a, pt, pn, pps, dps, s = chat(m, 300)
    except Exception as e: print(f'turn {i}: ERROR {e}', flush=True); ok = False; break
    txt = a.get('content') or ''; good = c in txt; ok &= good; m.append({'role': 'assistant', 'content': txt})
    print(f"turn {i}: context {pt} tok, new {pn} tok at {pps:.0f} tok/s, decode {dps:.1f} tok/s, {s:.1f} s, {'FOUND' if good else 'MISSING ' + repr(txt[:60])}", flush=True)
    if pt >= T: break
if ok or len(m) > 4:
    n = len(codes); q = [1, n // 2, n - 1]
    m.append({'role': 'user', 'content': 'Give the build codes for steps %d, %d and %d, in that order, codes only.' % tuple(q)})
    a, pt, pn, pps, dps, s = chat(m, 400); txt = a.get('content') or ''; good = all(codes[j - 1] in txt for j in q); ok &= good
    print(f"recall: context {pt} tok, decode {dps:.1f} tok/s, {'FOUND 3/3' if good else 'MISSING ' + repr(txt[:90])}", flush=True); m.append({'role': 'assistant', 'content': txt})
    m.append({'role': 'user', 'content': 'Write a detailed technical essay about bridges and engines in engineering.'})
    a, pt, pn, pps, dps, s = chat(m, 512); print(f"long answer at depth: context {pt} tok, decode {dps:.1f} tok/s, {s:.1f} s", flush=True); m.pop()
    m.append({'role': 'user', 'content': 'Read the file src/main.c using the tool.'})
    tools = [{'type': 'function', 'function': {'name': 'read_file', 'description': 'Read a file', 'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}}, 'required': ['path']}}}]
    try:
        a, pt, pn, pps, dps, s = chat(m, 400, tools=tools); tc = a.get('tool_calls') or []
        good = bool(tc) and 'main.c' in tc[0]['function']['arguments']; ok &= good
        print(f"tool call at depth: context {pt} tok, new {pn} tok (tools change the prompt head), {s:.1f} s, {'OK ' + tc[0]['function']['arguments'] if good else 'NO TOOL CALL ' + repr((a.get('content') or '')[:80])}", flush=True)
    except Exception as e: print(f'tool call: ERROR {e}', flush=True); ok = False
    m.pop(); m[1]['content'] = 'Edited. ' + m[1]['content']; m.append({'role': 'user', 'content': f'Reply with the build code for step {n} only.'})
    a, pt, pn, pps, dps, s = chat(m, 300); good = codes[-1] in (a.get('content') or ''); ok &= good
    print(f"full re-read: context {pt} tok, new {pn} tok at {pps:.0f} tok/s, {s:.1f} s, decode {dps:.1f} tok/s, {'FOUND' if good else 'MISSING'}", flush=True)
print('AGENT_OK' if ok else 'AGENT_FAIL')
