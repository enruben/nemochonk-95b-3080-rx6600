# greedy.py run OUT.json        : 4 prompts of 300+ tokens, 320 greedy tokens each with logprobs, against the running server
# greedy.py cmp A.json B.json   : where the texts diverge, and the logprob difference up to that point
import json, os, sys, urllib.request
R = os.path.expanduser('~/src/llama.cpp-nemo/')
def f(p, a, n): return open(R + p, errors='replace').read()[a:a+n]
def prompts():
    return ['Explain what this C code does, function by function:\n\n' + f('ggml/src/ggml-alloc.c', 3000, 2200),
            'Summarise this document and list its main recommendations:\n\n' + f('README.md', 2000, 2600),
            'Resume en español este documento técnico y comenta sus puntos débiles:\n\n' + f('docs/build.md', 0, 2200),
            'Write a Python port of the following code, with comments:\n\n' + f('common/sampling.cpp', 4000, 2000)]
def run(out):
    res = []
    for p in prompts():
        b = {'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'max_tokens': 320, 'cache_prompt': False, 'logprobs': True, 'top_logprobs': 2}
        q = urllib.request.Request('http://127.0.0.1:8089/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
        d = json.load(urllib.request.urlopen(q, timeout=600)); c = d['choices'][0]
        res.append({'n_prompt': d['usage']['prompt_tokens'], 'timings': d.get('timings'),
                    'toks': [(t['token'], t['logprob'], [(x['token'], x['logprob']) for x in t['top_logprobs']]) for t in c['logprobs']['content']]})
    json.dump(res, open(out, 'w'))
    print(out, [(r['n_prompt'], len(r['toks']), round(r['timings']['predicted_per_second'], 1)) for r in res])
def cmp(a, b):
    for i, (x, y) in enumerate(zip(json.load(open(a)), json.load(open(b)))):
        X, Y = x['toks'], y['toks']; n = min(len(X), len(Y))
        k = next((j for j in range(n) if X[j][0] != Y[j][0]), n)
        d = [abs(X[j][1] - Y[j][1]) for j in range(k)]
        s = f'  prompt {i}: {k}/{n} tokens equal, |dlogprob| max {max(d, default=0):.4f} mean {sum(d)/max(k,1):.5f}'
        if k < n: s += f' | diverges: A {X[k][2]} vs B {Y[k][2]}'
        print(s)
run(sys.argv[2]) if sys.argv[1] == 'run' else cmp(sys.argv[2], sys.argv[3])
