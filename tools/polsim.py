# polsim.py TRACE [BUDGET_MIB] : T0 comparison of cache admission/eviction policies on a routing trace (byte hit rate, 2nd half).
# LRU, LRU with admission on the 2nd miss (ghost list), SLRU (probation + protected), decayed-frequency eviction, Belady (oracle bound).
import sys, os, collections, heapq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace
lay, te, _ = read_trace(sys.argv[1]); B = int(sys.argv[2] if len(sys.argv) > 2 else 5400) * 2**20
seq = [((il, e), lay[il][1]) for il, ids in te for e in ids]; half = len(seq) // 2; ntok = len(te) / len(lay)

def report(name, hits): tot = sum(b for _, b in seq[half:]); print(f'{name:34s} h = {hits / tot:6.1%}   misses {(tot - hits) / (ntok / 2) / 2**20:6.1f} MiB/token')

def lru(admit2=False, ghost_n=4000):
    od = collections.OrderedDict(); used = 0; hits = 0; ghost = collections.OrderedDict()
    for i, (k, b) in enumerate(seq):
        if k in od: od.move_to_end(k); hits += b * (i >= half); continue
        if admit2 and used + b > B:           # cache full: admit only on the second miss within the ghost window
            if k not in ghost:
                ghost[k] = 1
                if len(ghost) > ghost_n: ghost.popitem(last=False)
                continue
            del ghost[k]
        while used + b > B: used -= od.popitem(last=False)[1]
        od[k] = b; used += b
    return hits

def slru(frac=0.8):
    prob = collections.OrderedDict(); prot = collections.OrderedDict(); up = uq = 0; hits = 0
    for i, (k, b) in enumerate(seq):
        if k in prot: prot.move_to_end(k); hits += b * (i >= half); continue
        if k in prob:
            hits += b * (i >= half); del prob[k]; up -= b; prot[k] = b; uq += b
            while uq > B * frac: kk, bb = prot.popitem(last=False); uq -= bb; prob[kk] = bb; up += bb
        else: prob[k] = b; up += b
        while up + uq > B and prob: up -= prob.popitem(last=False)[1]
    return hits

def decay(d=0.999):
    sc = {}; inc = 1.0; cache = {}; used = 0; hits = 0
    for i, (k, b) in enumerate(seq):
        inc /= d; sc[k] = sc.get(k, 0) + inc
        if k in cache: hits += b * (i >= half); continue
        while used + b > B:
            v = min(cache, key=lambda x: sc[x]) if len(cache) < 64 else min(list(cache)[:0] or cache, key=lambda x: sc[x])
            if sc[v] >= sc[k]: break
            used -= cache.pop(v)
        if used + b <= B: cache[k] = b; used += b
    return hits

def belady():
    nxt = [0] * len(seq); last = {}
    for i in range(len(seq) - 1, -1, -1): nxt[i] = last.get(seq[i][0], 1 << 60); last[seq[i][0]] = i
    cache = {}; heap = []; used = 0; hits = 0
    for i, (k, b) in enumerate(seq):
        if k in cache: hits += b * (i >= half)
        else:
            while used + b > B:
                n, kk = heapq.heappop(heap)
                if kk in cache and cache[kk][1] == -n: used -= cache.pop(kk)[0]
            used += b
        cache[k] = (b, nxt[i]); heapq.heappush(heap, (-nxt[i], k))
    return hits

print(f'{sys.argv[1]}: {len(lay)} layers, budget {B >> 20} MiB, {ntok:.0f} tokens')
report('LRU', lru()); report('LRU + admit on 2nd miss', lru(True)); report('SLRU 80 % protected', slru()); report('SLRU 50 % protected', slru(0.5))
report('Belady (oracle upper bound)', belady())
if os.environ.get('DECAY'): report('decayed frequency 0.999', decay())
