# panel.py SET OUT.json [N] : greedy decode panel on the running server (127.0.0.1:8089), for speculative decoding.
# SET = runq (the 6 prompts of the skill's bench.py, N tokens, default 512) or edit (tasks where a draft taken from the context
# should hit: whole-file code edits, JSON rewrite, patterned list; N default 1024). Per prompt: decode tok/s (server timings),
# draft tokens and accepted; the texts go to OUT.json (compare two runs with: panel.py cmp A.json B.json).
import json, os, sys, urllib.request
U = 'http://127.0.0.1:8089'
D = os.path.dirname(os.path.abspath(__file__))


def runq_prompts():
    src = open(os.path.expanduser('~/.claude/skills/inference-optimisation/scripts/bench.py')).read()
    i = src.index('PROMPTS = ['); j = src.index(']', i)
    return eval(src[i + 10:j + 1])


def edit_prompts():
    a = open(D + '/data/edit_a.py').read(); b = open(D + '/data/edit_b.py').read()
    recs = [{'id': i, 'name': f'user_{i:03d}', 'city': ['Madrid', 'Lisboa', 'Paris', 'Berlin', 'Roma'][i % 5],
             'age': 20 + (i * 7) % 45, 'email': f'user_{i:03d}@example.com'} for i in range(1, 41)]
    return [
        'Rename the function `dump_logits` to `dump_remote_logits` everywhere in this file. Return the entire modified file '
        'in a single Python code block, with no explanation.\n\n```python\n' + a + '```',
        'In this file, add a helper `def log(*a): print(*a, flush=True)` right after the imports and replace every other call '
        'to `print(` with `log(`. Return the entire modified file in a single Python code block, with no explanation.\n\n```python\n'
        + b + '```',
        'Rewrite this JSON: rename the key "city" to "location" and add "active": true as the last key of every record. '
        'Output only the full JSON, indented with 2 spaces.\n\n' + json.dumps(recs, indent=2),
        'Write SQL INSERT statements for a table employees(id, name, dept, salary) for ids 1 to 80: name is Employee_<id>, '
        'dept cycles through eng, ops, sales, hr, and salary is 50000 + 750*id. One statement per line, output only SQL.',
    ]


def run(set_, out, n):
    P = runq_prompts() if set_ == 'runq' else edit_prompts()
    res = []
    for i, p in enumerate(P):
        b = {'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'max_tokens': n, 'cache_prompt': False}
        r = urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
        d = json.load(urllib.request.urlopen(r, timeout=3600)); t = d['timings']
        m = d['choices'][0]['message']; txt = (m.get('reasoning_content') or '') + '\n----\n' + (m.get('content') or '')
        dn, da = t.get('draft_n', 0), t.get('draft_n_accepted', 0)
        res.append({'i': i, 'tps': t['predicted_per_second'], 'n': t['predicted_n'], 'pp': t['prompt_n'], 'draft_n': dn,
                    'draft_acc': da, 'text': txt})
        print(f"{set_}[{i}] {t['predicted_per_second']:6.2f} t/s  gen {t['predicted_n']}  prompt {t['prompt_n']}  "
              f"draft {dn} acc {da} ({100 * da / dn if dn else 0:.0f} %)", flush=True)
    v = sorted(x['tps'] for x in res); m = (v[len(v) // 2] + v[(len(v) - 1) // 2]) / 2
    dn = sum(x['draft_n'] for x in res); da = sum(x['draft_acc'] for x in res)
    print(f"{set_}: median {m:.2f} t/s, mean {sum(v) / len(v):.2f}, draft {dn} acc {da} ({100 * da / dn if dn else 0:.1f} %)", flush=True)
    json.dump(res, open(out, 'w'), indent=1)


def cmp(a, b):
    A = json.load(open(a)); B = json.load(open(b)); same = 0
    for x, y in zip(A, B):
        if x['text'] == y['text']: same += 1; continue
        k = next((i for i, (c, d) in enumerate(zip(x['text'], y['text'])) if c != d), min(len(x['text']), len(y['text'])))
        print(f"[{x['i']}] differs at char {k}: {x['text'][max(0, k - 60):k + 40]!r} || {y['text'][max(0, k - 60):k + 40]!r}")
    print(f"identical {same}/{len(A)}")


if __name__ == '__main__':
    if sys.argv[1] == 'cmp': cmp(sys.argv[2], sys.argv[3])
    else: run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else (512 if sys.argv[1] == 'runq' else 1024))
