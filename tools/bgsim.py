# bgsim.py TRACE [CFG...] : T0 of the REAL MoE cache (ClassLRU + CRF, per-group slots, CPU share with carry, CPU misses not cached)
# and of a background insertion of the misses that the CPU computed: after token t, up to B MiB of them are uploaded into the cache
# (delay 1 token: the next use is a hit). Byte-weighted hit rate and MiB of misses per token (CPU, upload, background), 2nd half of the trace.
# CFG = name:layers:cache_mib:share[:hostlist]  layers = all | a-b ; hostlist = file of experts always computed on the CPU (LLAMA_MOE_HOST_LIST)
# Env: POL=crf|lru, GLOBAL=1; B="0,10,20,40,80,inf" budgets; ADMIT=all|class|score (rule of the background insertion, see insert_bg); ORDER=crf|recent
import sys, os, math, struct, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace

N_CLASS, HALF, MiB = 8, 128.0, 2**20
POL = os.environ.get('POL', 'crf')        # crf: ClassLRU as the engine; lru: plain LRU (victim = oldest last use)
GLOBAL = os.environ.get('GLOBAL') == '1'   # one group with the whole budget (as polsim.py) instead of the per-layout groups


def groups_of(path):   # the layer groups of the cache (same expert layout), from the trace header
    data = open(path, 'rb').read(); pos = 16; res = []
    n_group = struct.unpack_from('<I', data, 12)[0]
    for _ in range(n_group):
        _, _, nl = struct.unpack_from('<3I', data, pos); pos += 12
        res.append(list(struct.unpack_from(f'<{nl}I', data, pos))); pos += 4 * nl + 16 + 24
        nt, = struct.unpack_from('<I', data, pos); pos += 4 + 8 * nt
    return res


class Group:
    def __init__(self, n_slots):
        self.n_slots = n_slots; self.free = n_slots
        self.lists = [collections.OrderedDict() for _ in range(N_CLASS)]   # key -> None, LRU first
        self.cls = {}                                                        # cached key -> class list

    def cached(self, k): return k in self.cls

    def move(self, k, c):
        old = self.cls.get(k)
        if old is not None: del self.lists[old][k]
        self.lists[c][k] = None; self.cls[k] = c

    def victim(self, sel, clock, last):   # None = a free slot; else the LRU key of each class not selected, max age/2^class, lower class on ties
        if self.free > 0: return None
        best, bs = None, -1.0
        for c in range(N_CLASS):
            for k in self.lists[c]:
                if k in sel: continue
                s = (clock[k[0]] - last[k]) / (1 if POL == 'lru' else 2**c)
                if s > bs: best, bs = k, s
                break
        assert best is not None
        return best

    def evict(self, k):
        del self.lists[self.cls.pop(k)][k]


def run(lay, te, grp, layers, cache_mib, share, host, B, admit='all', order='crf'):
    # per-group budget: proportional to the host bytes of the group (llama-moe-cache.cpp: each group caches the same fraction)
    gl = [[il for il in g if il in layers] for g in grp]; gl = [g for g in gl if g]
    if GLOBAL: gl = [sorted(layers)]
    tot = sum(512 * lay[il][1] for il in layers); G = {}; gof = {}
    for g in gl:
        hb = sum(512 * lay[il][1] for il in g); slot = max(lay[il][1] for il in g)
        G[tuple(g)] = Group(int(cache_mib * MiB * hb / tot) // slot)
        for il in g: gof[il] = G[tuple(g)]
    crf = collections.defaultdict(float); last = {}; clock = collections.defaultdict(int); carry = collections.defaultdict(int)
    share_q = round(share * 65536)
    cls_of = lambda k: min(N_CLASS - 1, int(math.log2(crf[k])))

    def use(k):
        il = k[0]; d = clock[il] - last.get(k, clock[il])
        crf[k] = crf[k] * 2 ** (-d / HALF) + 1.0; last[k] = clock[il]

    nl = len(layers); recs = [(il, ids) for il, ids in te if il in layers]
    ntok = len(recs) // nl; half = ntok // 2
    st = collections.Counter(); pend = []
    for i, (il, ids) in enumerate(recs):
        t = i // nl; meas = t >= half; b = lay[il][1]; g = gof[il]
        if i % nl == 0 and pend:   # start of a token: the background insertion of the CPU misses of the previous token
            st_bg = insert_bg(pend, g_of=gof, B=B, admit=admit, order=order, crf=crf, last=last, clock=clock, cls_of=cls_of, lay=lay)
            if meas: st['bg'] += st_bg
            pend = []
        uniq = list(dict.fromkeys(ids)); sel = {(il, e) for e in uniq}
        for e in uniq: use((il, e))
        hits = [e for e in uniq if (il, e) not in host and g.cached((il, e))]
        miss = [e for e in uniq if not ((il, e) not in host and g.cached((il, e)))]
        pin = [e for e in miss if (il, e) in host]; rest = [e for e in miss if (il, e) not in host]
        for e in hits: g.move((il, e), cls_of((il, e)))
        sq = share_q if g.free == 0 else 0
        acc = len(rest) * sq + carry[il]; carry[il] = acc & 0xffff; n_c = min(acc >> 16, len(rest))
        rest.sort(key=lambda e: (crf[(il, e)], e)); cpu, up = rest[:n_c], rest[n_c:]
        for e in sorted(up):
            k = (il, e); v = g.victim(sel, clock, last)
            if v is None: g.free -= 1
            else: g.evict(v)
            g.move(k, cls_of(k))
        clock[il] += 1
        pend += [(il, e) for e in cpu]
        if meas:
            st['hit'] += b * len(hits); st['cpu'] += b * (len(cpu) + len(pin)); st['up'] += b * len(up); st['pin'] += b * len(pin)
            st['tot'] += b * len(uniq)
    n = ntok - half
    return {k: v / n / MiB for k, v in st.items()} | {'h': st['hit'] / st['tot']}


def insert_bg(pend, g_of, B, admit, order, crf, last, clock, cls_of, lay):
    # the CPU misses of the last token, best first, until B MiB: each takes the victim of its group if the rule admits it
    if B <= 0: return 0
    if order == 'crf': pend = sorted(pend, key=lambda k: -crf[k])
    done = 0
    for k in pend:
        b = lay[k[0]][1]
        if done + b > B * MiB: break
        g = g_of[k[0]]
        if g.cached(k): continue
        v = g.victim((), clock, last)
        if v is not None:
            if admit == 'class' and cls_of(v) > cls_of(k): continue
            if admit == 'score':   # the victim's decayed CRF now against the candidate's
                cv = crf[v] * 2 ** (-(clock[v[0]] - last[v]) / HALF)
                if cv >= crf[k]: continue
            g.evict(v)
        else: g.free -= 1
        g.move(k, cls_of(k)); done += b
    return done


def main():
    path = sys.argv[1]; lay, te, _ = read_trace(path); grp = groups_of(path)
    cfgs = sys.argv[2:] or ['solo:all:5400:0.5:traces/cold-R21000.txt', 'A:8-31:2000:0.65']
    Bs = [float(x) for x in os.environ.get('B', '0,10,20,40,80,inf').split(',')]
    admit = os.environ.get('ADMIT', 'all'); order = os.environ.get('ORDER', 'crf')
    print(f'{path}: admit={admit} order={order}')
    print(f'{"cfg":22s} {"B MiB":>6s} | {"h":>6s} | {"miss":>6s} {"cpu":>6s} {"(host)":>6s} {"up":>6s} | {"bg up":>6s}  (MiB/token)')
    for c in cfgs:
        p = c.split(':'); name, ls, mib, share = p[0], p[1], float(p[2]), float(p[3])
        layers = sorted(lay) if ls == 'all' else [il for il in sorted(lay) if int(ls.split('-')[0]) <= il <= int(ls.split('-')[1])]
        host = set()
        if len(p) > 4:
            for line in open(p[4]):
                v = line.split(); host |= {(int(v[0]), int(x)) for x in v[1:]}
        for B in Bs:
            r = run(lay, te, grp, set(layers), mib, share, host, B, admit, order)
            print(f'{name + " s" + str(share):22s} {B:6.0f} | {r["h"]:6.1%} | {r["cpu"] + r["up"]:6.1f} {r["cpu"]:6.1f} {r.get("pin", 0):6.1f} {r["up"]:6.1f} | {r.get("bg", 0):6.1f}', flush=True)


if __name__ == '__main__':
    main()
