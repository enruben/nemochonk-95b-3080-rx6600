# tiersim.py TRAIN.trace TEST.trace : tiered expert store, 3080 only (all 28 MoE layers), offline (seconds, no GPU).
# Levels: VRAM LRU cache of V MiB -> RAM (R MiB pinned) -> cold tail (page cache LRU of P MiB, then NVMe or an RX store).
# The traces cover blocks 3-30 (23 MoE layers); blocks 32-37 (5 layers, 5.5 GiB) are NOT traced: they are synthesised from
# blocks 25,27,28,29,30 of the same token with a fixed random permutation of the expert ids and their own expert size
# (same per-layer locality and cross-layer timing as real layers; an assumption, see the report).
# Policies:
#   static : RAM holds a static hot set (most TRAIN reads per byte) of R MiB, pinned; the VRAM LRU caches only those; the
#            other experts are computed by the CPU from mmap (page cache LRU of P MiB, else NVMe). [prototype, no engine change
#            to the cache logic: LLAMA_MOE_HOST_LIST + in-place pinning of the hot ranges]
#   lru-inc: RAM is an LRU of R MiB of pinned slots (inclusive of VRAM); a miss in both is read from the cold store into RAM
#   lru-exc: same, exclusive: VRAM evictions go to RAM (VRAM + RAM hold V + R MiB of distinct experts)
# 'tiersim.py homes TRAIN TEST V R X P' (comma lists): static homes RAM / RX store / mmap, see homes().
# Output per token (second half of TEST, warm): VRAM misses served from RAM (count, MiB), cold reads (count, MiB) split into
# page-cache hits and store (NVMe/RX) reads.
import sys, os, random, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace, EXPS_MIB
MiB = 2**20
CLONE = {32: 25, 33: 27, 34: 28, 36: 29, 37: 30}


def extend(lay, recs):
    if all(il in lay for il in CLONE): return recs   # full trace (tools/trace-all.sh): nothing to synthesise
    rng = random.Random(1); perm = {}
    for il, src in CLONE.items():
        n = lay[src][0]; p = list(range(n)); rng.shuffle(p); perm[il] = p; lay[il] = (n, EXPS_MIB[il] * MiB // n)
    out = []; nl = len([l for l in lay if l not in CLONE])
    for i in range(0, len(recs), nl):
        tok = recs[i:i + nl]; out += tok; by = dict(tok)
        for il, src in CLONE.items():
            if src in by: out.append((il, tuple(perm[il][e] for e in by[src])))
    return out


class LRU:
    def __init__(s, cap): s.cap = cap; s.od = collections.OrderedDict(); s.used = 0
    def hit(s, k):
        if k in s.od: s.od.move_to_end(k); return True
        return False
    def put(s, k, b, lay):   # returns evicted keys
        ev = []
        if s.cap <= 0 or b > s.cap: return [k]
        while s.used + b > s.cap and s.od:
            kk, _ = s.od.popitem(last=False); s.used -= lay[kk[0]][1]; ev.append(kk)
        s.od[k] = 1; s.used += b; return ev
    def pop(s, k, lay):
        if k in s.od: del s.od[k]; s.used -= lay[k[0]][1]


def hot_set(cnt, lay, budget):
    s = set(); used = 0
    for (il, e), v in sorted(cnt.items(), key=lambda kv: -kv[1] / lay[kv[0][0]][1]):
        b = lay[il][1]
        if used + b <= budget: s.add((il, e)); used += b
    # fill the rest of the budget with never-seen experts? no: unused budget stays free
    return s


def run(pol, lay, te, cnt, V, R, P):
    V *= MiB; R *= MiB; P *= MiB; half = len(te) // 2
    vr = LRU(V); ram = LRU(R); pc = LRU(P)
    hs = hot_set(cnt, lay, R) if pol.startswith('static') else None
    K = int(pol.split('-')[1]) if pol.startswith('static-') else 0   # static-K: re-pick the hot set every K tokens by recency
    rec = collections.OrderedDict(); nl = len(lay)
    st = collections.Counter()
    for i, (il, ids) in enumerate(te):
        b = lay[il][1]; m = i >= half
        if K and i % (nl * K) == 0 and i:
            new = set(); used = 0
            for k in reversed(rec):
                bb = lay[k[0]][1]
                if used + bb > R: break
                new.add(k); used += bb
            if m: st['churn_b'] += sum(lay[k[0]][1] for k in new - hs)
            hs = new
        for e in ids: rec[(il, e)] = 1; rec.move_to_end((il, e))
        for e in ids:
            k = (il, e)
            if m: st['acc'] += 1
            if pol.startswith('static'):
                if k in hs:
                    if not vr.hit(k):
                        vr.put(k, b, lay)
                        if m: st['ram'] += 1; st['ram_b'] += b
                elif pc.hit(k):
                    if m: st['cpu_pc'] += 1; st['cpu_pc_b'] += b
                else:
                    pc.put(k, b, lay)
                    if m: st['cold'] += 1; st['cold_b'] += b
                continue
            if vr.hit(k): continue
            if ram.hit(k):
                if m: st['ram'] += 1; st['ram_b'] += b
                if pol == 'lru-exc': ram.pop(k, lay)
            else:
                if pc.hit(k):
                    if m: st['cpu_pc'] += 1; st['cpu_pc_b'] += b
                else:
                    pc.put(k, b, lay)
                    if m: st['cold'] += 1; st['cold_b'] += b
                if pol == 'lru-inc': ram.put(k, b, lay)
            for kk in vr.put(k, b, lay):
                if pol == 'lru-exc' and kk != k: ram.put(kk, lay[kk[0]][1], lay)
    nt = (len(te) - half) / len(lay)
    return {k: v / nt for k, v in st.items()}


def main():
    lay, tr, _ = read_trace(sys.argv[1]); lay2, te, _ = read_trace(sys.argv[2])
    tr = extend(lay, tr); te = extend(lay2, te); lay.update(lay2)
    cnt = collections.Counter((il, e) for il, ids in tr for e in ids)
    tot = sum(n * b for n, b in lay.values()) / MiB
    print(f'layers {len(lay)}, experts {tot:.0f} MiB, test tokens {len(te) // len(lay)}, '
          f'read/token {sum(10 * b for _, b in lay.values()) / MiB:.0f} MiB')
    print(f'{"policy":8s} {"V":>5s} {"R":>6s} {"P":>5s} | {"RAM->VRAM n":>11s} {"MiB":>5s} | {"pcache n":>8s} {"MiB":>5s} | {"cold n":>6s} {"MiB":>5s}')
    grid = [(p, V, R, P) for p in sys.argv[3].split(',') for V in (5400,) for R in map(int, sys.argv[4].split(','))
            for P in map(int, sys.argv[5].split(','))] if len(sys.argv) > 5 else \
        [(p, 5400, R, P) for p in ('static', 'static-64', 'lru-inc', 'lru-exc') for R in (16000, 19000, 21000, 23000) for P in (0, 2000, 4000)]
    for pol, V, R, P in grid:
        r = run(pol, lay, te, cnt, V, R, P)
        print(f'{pol:8s} {V:5d} {R:6d} {P:5d} | {r.get("ram", 0):11.2f} {r.get("ram_b", 0) / MiB:5.0f} | '
              f'{r.get("cpu_pc", 0):8.2f} {r.get("cpu_pc_b", 0) / MiB:5.1f} | {r.get("cold", 0):6.2f} {r.get("cold_b", 0) / MiB:5.1f} | churn {r.get("churn_b", 0) / MiB:5.1f}', flush=True)



def homes(argv):
    # homes.py-style: static homes by TRAIN reads per byte: hottest R MiB -> RAM (pinned, VRAM LRU of V over them),
    # next X MiB -> RX store, rest -> mmap (page cache LRU P, else NVMe). Per token: VRAM misses, RX reads (and layers with one), pcache, NVMe
    lay, tr, _ = read_trace(argv[0]); lay2, te, _ = read_trace(argv[1]); tr = extend(lay, tr); te = extend(lay2, te); lay.update(lay2)
    cnt = collections.Counter((il, e) for il, ids in tr for e in ids)
    allk = [(il, e) for il in lay for e in range(lay[il][0])]
    order = sorted(allk, key=lambda k: -cnt[k] / lay[k[0]][1])
    nl = len(lay); half = len(te) // 2
    print(f'{"V":>5s} {"R":>6s} {"X":>5s} {"P":>5s} | {"VRAM miss n":>11s} {"MiB":>4s} | {"RX n":>5s} {"RX lay":>6s} | {"pc n":>5s} | {"nvme n":>6s}')
    for V in map(int, argv[2].split(',')):
        for R in map(int, argv[3].split(',')):
            for X in map(int, argv[4].split(',')):
                for P in map(int, argv[5].split(',')):
                    home = {}; used = 0
                    for k in order:
                        used += lay[k[0]][1]
                        home[k] = 0 if used <= R * MiB else 1 if used <= (R + X) * MiB else 2
                    vr = LRU(V * MiB); pc = LRU(P * MiB); st = collections.Counter(); lrx = set()
                    for i, (il, ids) in enumerate(te):
                        b = lay[il][1]; m = i >= half
                        if i % nl == 0: st['rxl'] += len(lrx) if m else 0; lrx = set()
                        for e in ids:
                            k = (il, e); h = home[k]
                            if h == 0:
                                if not vr.hit(k):
                                    vr.put(k, b, lay); st['vm'] += m; st['vm_b'] += b * m
                            elif h == 1: st['rx'] += m; lrx.add(il)
                            elif pc.hit(k): st['pc'] += m
                            else: pc.put(k, b, lay); st['nv'] += m
                    nt = (len(te) - half) / nl
                    print(f'{V:5d} {R:6d} {X:5d} {P:5d} | {st["vm"] / nt:11.2f} {st["vm_b"] / nt / MiB:4.0f} | {st["rx"] / nt:5.2f} {st["rxl"] / nt:6.2f} | '
                          f'{st["pc"] / nt:5.2f} | {st["nv"] / nt:6.2f}', flush=True)


if __name__ == '__main__':
    homes(sys.argv[2:]) if sys.argv[1] == 'homes' else main()
