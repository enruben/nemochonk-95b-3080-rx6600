# abparse.py run LABEL N WARM_N SRVLOG MEMLOG PROMPTS T0 TLOCK TREADY : the measuring part of tools/ab.sh (see there).
# 1 warm-up request of WARM_N tokens, then each prompt x N greedy tokens; then summarises the server log lines printed during
# the measured window by the profiling switches that are on (LLAMA_DECODE_PROF, GGML_SCHED_PROF, GGML_CUDA_HPROF,
# GGML_VK_HOST_PROF, LLAMA_MOE_CACHE_STATS, LLAMA_TOKEN_PROF) and prints one line.
# abparse.py log SRVLOG [FROM_BYTE] : only the summary of the profile lines of a log.
import json, os, re, statistics, sys, time, urllib.request

U = 'http://127.0.0.1:8089'
DEF = ["Write a Python implementation of an LRU cache with O(1) get and put, with docstrings and tests.",
       "Explain, step by step, how TCP congestion control works, including slow start and fast recovery."]
WARM = "Describe in detail how a modern CPU pipeline handles branch misprediction, with examples."
NUM = r'(-?[0-9.]+)'


def req(p, n):
    b = {'messages': [{'role': 'user', 'content': p}], 'temperature': 0, 'max_tokens': n, 'cache_prompt': False}
    r = urllib.request.Request(U + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    return json.load(urllib.request.urlopen(r, timeout=1800))['timings']


def mean(v):
    return sum(v) / len(v) if v else float('nan')


def drop_first(lines):
    # the first periodic line of each kind after the warm-up covers part of the warm-up: dropped when there are more
    out, seen = [], set()
    kinds = ('decode_prof:', 'token_prof:', 'hprof:', 'hprof_layers:', 'vk_host_prof:', 'moe_cache_stats: ', 'reuse_prof:')
    cnt = {k: sum(1 for l in lines if l.startswith(k)) for k in kinds}
    tt = [i for i, l in enumerate(lines) if l.startswith('Total time:')]
    first_tt = tt[0] if len(tt) > 1 else -1
    for i, l in enumerate(lines):
        k = next((k for k in kinds if l.startswith(k)), None)
        if k and cnt[k] > 1 and k not in seen and not (k == 'moe_cache_stats: ' and 'group' in l):
            seen.add(k); continue
        if i <= first_tt and re.match(r'(.+): (\d+) x ', l):
            continue
        if i == first_tt:
            continue
        out.append(l)
    return out


def summarise(lines):
    lines = drop_first(lines)
    out = []
    # LLAMA_DECODE_PROF: host phases of process_ubatch (small ubatches), us per ubatch
    d = [list(map(float, m.groups())) for l in lines if (m := re.search(
        r'decode_prof: .*\| us: apply ' + NUM + r' build\+alloc ' + NUM + ' set_inputs ' + NUM + ' graph_compute ' + NUM, l))]
    if d:
        a = [mean([x[i] for x in d]) / 1e3 for i in range(4)]
        out.append('dec[apply %.3f build %.3f inp %.3f compute %.3f]' % tuple(a))
    # LLAMA_TOKEN_PROF: the server loop between tokens
    t = [l for l in lines if 'token_prof:' in l]
    if t:
        keys = re.findall(r'([a-z_]+) ' + NUM, t[0].split('|', 1)[1])
        vals = {k: mean([float(re.search(k + ' ' + NUM, l).group(1)) for l in t if re.search(k + ' ' + NUM, l)]) for k, _ in keys}
        out.append('tok[' + ' '.join('%s %.3f' % (k, v) for k, v in vals.items()) + ']')
    # GGML_SCHED_PROF: one line per graph, host us per backend (copy includes the wait for the backend that computes the input)
    s = []
    for l in lines:
        if 'sched_prof:' not in l:
            continue
        m = re.search(r'nodes (\d+) idle_before (-?\d+) total (\d+)', l)
        be = {b: (int(c), int(k)) for b, c, k in re.findall(r'\| (\S+) splits \d+ copy (\d+) compute (\d+)', l)}
        s.append((int(m.group(1)), int(m.group(2)), int(m.group(3)), be))
    if s:
        mode = statistics.mode([x[0] for x in s]); s = [x for x in s if x[0] == mode]
        bes = sorted({b for x in s for b in x[3]})
        out.append('sched[%d graphs idle %.3f total %.3f ' % (len(s), mean([x[1] for x in s[1:]]) / 1e3, mean([x[2] for x in s]) / 1e3) +
                   ' '.join('%s copy %.3f comp %.3f' % (b, mean([x[3].get(b, (0, 0))[0] for x in s]) / 1e3, mean([x[3].get(b, (0, 0))[1] for x in s]) / 1e3) for b in bes) + ']')
    # GGML_CUDA_HPROF: GPU span of the CUDA graph, joins with the host calls (CPU misses) and the fills
    h = [l for l in lines if l.startswith('hprof:') or ' hprof: ' in l]
    if h:
        f = lambda pat: mean([float(m.group(1)) for l in h if (m := re.search(pat, l))])
        out.append('cuda[span %.3f call-wait %.3f fill-wait %.3f gaps %.3f host-gc %.3f serve-fn %.3f]' % (
            f(r'GPU ms/graph: span ' + NUM), f(r'call-wait ' + NUM), f(r'fill-wait ' + NUM), f(r'gaps ' + NUM),
            f(r'host ms/graph: graph_compute ' + NUM), f(r'serve-fn ' + NUM)))
    # GGML_CUDA_HPROF=2: GPU ms per layer of the CUDA graph (span from the previous layer stamp / joins waits / launches)
    hl = [l for l in lines if l.startswith('hprof_layers:')]
    if hl:
        L = {}
        for l in hl:
            for il, ms, w, n in re.findall(r' L(\d+) ' + NUM + '/' + NUM + r'/(\d+)', l):
                x = L.setdefault(int(il), [0.0, 0.0, 0, 0]); x[0] += float(ms); x[1] += float(w); x[2] = int(n); x[3] += 1
        tot = sum(x[0] / x[3] for x in L.values()); wt = sum(x[1] / x[3] for x in L.values())
        out.append('layers[total %.3f waits %.3f launches %d]' % (tot, wt, sum(x[2] for x in L.values())))
    # GGML_VK_HOST_PROF
    v = [list(map(float, m.groups())) for l in lines if (m := re.search(
        r'vk_host_prof: wall ' + NUM + r' us, graphs (\d+), nodes (\d+), .*submits (\d+), graph_compute (\d+) us, synchronize (\d+) us \(fence waits (\d+), (\d+) us', l))]
    if v:
        g = sum(x[1] for x in v)
        out.append('vk[nodes %.0f submits %.1f graph_compute %.3f sync %.3f fence %.3f per graph]' % (
            sum(x[2] for x in v) / g, sum(x[3] for x in v) / g, sum(x[4] for x in v) / g / 1e3, sum(x[5] for x in v) / g / 1e3, sum(x[7] for x in v) / g / 1e3))
    # LLAMA_VK_GPU_PROF / GGML_SPLIT_PROF style lines: split_prof
    sp = [l for l in lines if 'split_prof:' in l]
    if sp:
        keys = [k for k, _ in re.findall(r'([A-Za-z0-9_>-]+) ' + NUM, sp[0].split('|', 1)[1])]
        vals = {k: mean([float(m.group(1)) for l in sp if (m := re.search(re.escape(k) + ' ' + NUM, l))]) for k in keys}
        out.append('split[' + ' '.join('%s %.3f' % (k, x) for k, x in vals.items()) + ']')
    # GGML_VK_PERF_LOGGER (+ _FREQUENCY=F): GPU time of each Vulkan op, summed over blocks of F graphs; per graph and the top ops
    vt = [float(m.group(1)) for l in lines if (m := re.match(r'Total time: ([0-9.e+]+) us', l))]
    if vt:
        F = int(os.environ.get('GGML_VK_PERF_LOGGER_FREQUENCY', '1'))
        ops = {}
        for l in lines:
            m = re.match(r'(.+): (\d+) x ' + NUM + ' us = ' + NUM + ' us', l)
            if m:
                o = ops.setdefault(m.group(1), [0, 0.0]); o[0] += int(m.group(2)); o[1] += float(m.group(4))
        ng = len(vt) * F
        top = sorted(ops.items(), key=lambda x: -x[1][1])[:6]
        out.append('vkgpu[%.3f ms/graph, %.0f ops/graph; top: %s]' % (sum(vt) / ng / 1e3, sum(o[0] for o in ops.values()) / ng,
                   '; '.join('%s x%.0f %.3f' % (k[:48], v[0] / ng, v[1] / ng / 1e3) for k, v in top)))
    # LLAMA_MOE_CACHE_STATS: token-weighted over the windows
    c = []
    for l in lines:
        m = re.search(r'moe_cache_stats: (\d+) tok .* lookups/tok ' + NUM + ' hit ' + NUM + r'% up/tok ' + NUM + r' \(' + NUM +
                      r' MiB\) cpu/tok ' + NUM + r' \(' + NUM + r' MiB\) miss ' + NUM, l)
        if m:
            c.append(list(map(float, m.groups())))
    if c:
        n = sum(x[0] for x in c); w = lambda i: sum(x[0] * x[i] for x in c) / n
        lk = w(1); hit = sum(x[0] * x[1] * x[2] for x in c) / max(1e-9, sum(x[0] * x[1] for x in c))
        out.append('moe[%d tok lk %.1f hit %.1f%% up %.2f/%.1fMiB cpu %.2f/%.1fMiB miss %.1f MiB/tok]' % (n, lk, hit, w(3), w(4), w(5), w(6), w(7)))
    return ' '.join(out)


def read_from(path, off):
    try:
        with open(path, 'rb') as f:
            f.seek(off); return f.read().decode('utf-8', 'replace').splitlines()
    except FileNotFoundError:
        return []


if sys.argv[1] == 'log':
    print(summarise(read_from(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 0))); sys.exit(0)

_, _, lab, N, WN, log, mlog, pf, t0, tl, tr = sys.argv
N, WN = int(N), int(WN); t0, tl, tr = float(t0), float(tl), float(tr)
P = [x.strip() for x in open(pf) if x.strip()] if pf else DEF
def majflt():
    try:
        return int(open('/proc/%s/stat' % open('srv.pid').read().strip()).read().rsplit(')', 1)[1].split()[9])
    except Exception:
        return -1


tw = time.time()
try:
    req(WARM, WN)
    off = os.path.getsize(log); moff = os.path.getsize(mlog) if os.path.exists(mlog) else 0
    tm = time.time(); f0 = majflt()
    T = [req(p, N) for p in P]
except Exception as e:
    time.sleep(1.5)
    ab = [l.strip() for l in read_from(mlog, 0) if 'MEMWATCH_ABORT' in l]
    print(f'{lab}: request failed: {e}' + (f' ({ab[-1]})' if ab else '')); sys.exit(1)
te = time.time(); f1 = majflt()
time.sleep(0.3)
ms = [t['predicted_ms'] / t['predicted_n'] for t in T]
pp = mean([t['prompt_per_second'] for t in T])
mem = [int(m.group(1)) for l in read_from(mlog, moff) if (m := re.search(r'avail (\d+)', l))]
print(f"{lab}: {mean(ms):.3f} ms/tok ({' '.join('%.2f' % x for x in ms)}; {1000 / mean(ms):.2f} t/s, {sum(t['predicted_n'] for t in T)} tok) "
      f"pp {pp:.0f} t/s minavail {min(mem) if mem else -1} MiB majflt/tok {(f1 - f0) / sum(t['predicted_n'] for t in T):.1f} | wall {te - t0:.0f}s (lock {tl - t0:.0f} load {tr - tl:.0f} warm {tm - tw:.0f} meas {te - tm:.0f}) "
      f"| {summarise(read_from(log, off))}", flush=True)
