# routesim.py DUMP [--from BYTE] [--to BYTE] [--cfg all|A] : T0 of the lossy routing towards cached experts (LLAMA_ROUTE_*), no GPU.
# DUMP: LLAMA_ROUTE_DUMP file of an exact-routing run ("RTD1", then per token and MoE layer: i32 il, i32 n_tokens,
#       32 x (i32 id, f32 selection score, f32 sigmoid prob, f32 resident or -1), by score descending).
# Replays the routing with a simulated global LRU (closed loop: the routing changes the cache, the cache changes the routing) for
#   exact, PSR bias (score + a*cached, a = lam * mean margin score[1]-score[k]) and the rank cut tau (CECAR: ranks <= tau kept,
#   the others only if cached; zero-weight cached fillers touch the LRU as in the engine).
# Reports byte hit rate (2nd half), misses MiB/token, and the damage proxies per token and layer: displaced mass (exact normalized
# weight of the exact top-k experts that are not used) and TV distance between the exact and the used normalized weights.
# --cfg all: 28 layers in a 5400 MiB cache (3080 only). --cfg A: layers 8-31 in a 2000 MiB cache, 3-7 static, 32-39 on the RX.
import sys, os, struct, collections, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import EXPS_MIB

ap = argparse.ArgumentParser()
ap.add_argument('dump'); ap.add_argument('--from', dest='beg', type=int, default=4); ap.add_argument('--to', type=int, default=0)
ap.add_argument('--cfg', default='all'); ap.add_argument('--k', type=int, default=10)
ap.add_argument('--lams', default='0,0.05,0.1,0.2,0.3,0.5'); ap.add_argument('--taus', default='8,6,5,4')
ap.add_argument('--delta', type=float, default=0.0, help='mean margin (from the train part); 0: measure it on this part')
a = ap.parse_args()
K = a.k
data = open(a.dump, 'rb').read(); assert data[:4] == b'RTD1'
end = a.to or len(data); REC = 8 + 32 * 16
beg = max(4, a.beg); n = (end - beg) // REC
il, ids, sel, prb, res = [], [], [], [], []
for r in range(n):
    o = beg + r * REC; l, _ = struct.unpack_from('<2i', data, o); v = struct.unpack_from('<' + 'ifff' * 32, data, o + 8)
    il.append(l); ids.append(v[0::4]); sel.append(v[1::4]); prb.append(v[2::4]); res.append(v[3::4])
if a.cfg == 'all': cached = set(EXPS_MIB); static = set(); B = 5400
else: cached = {l for l in EXPS_MIB if 8 <= l <= 31}; static = {l for l in EXPS_MIB if 3 <= l <= 7}; B = 2000
B *= 2**20
eb = {l: EXPS_MIB[l] * 2**20 // 512 for l in EXPS_MIB}
n_layers = len(set(il)); ntok = n / n_layers
margin = [x[0] - x[K - 1] for x in sel]; mean = lambda v: sum(v) / len(v)
delta = a.delta or mean(margin)
print(f'records {n}, layers {n_layers}, tokens {ntok:.0f}; mean margin score[1]-score[{K}] = {mean(margin):.4f} (median {sorted(margin)[len(margin) // 2]:.4f}),'
      f' score[1]-score[32] = {mean([x[0] - x[31] for x in sel]):.4f}; delta used {delta:.4f}')
# the recorded physical residency (the engine's own cache, share 0.5, host list) for the exact run
rr = [x[j] for r, x in enumerate(res) if il[r] in cached for j in range(K)]
if rr and min(rr) >= 0: print(f'physical cache of the dump run: {mean(rr):.1%} of the exact top-{K} were resident (all records)')


def run(bonus=0.0, tau=0):
    od = collections.OrderedDict(); used = 0; hit = miss = 0; half = n // 2
    disp = tv = 0.0; ncnt = 0; deep = 0
    for r in range(n):
        l = int(il[r]); i = ids[r]; s = sel[r]; p = prb[r]
        if l not in cached and l not in static: continue
        if l in static: continue  # all resident: exact routing, no misses
        resid = [(l, e) in od for e in i]
        fill = []
        if tau and tau < K:
            chosen = [j for j in range(K) if j < tau or resid[j]]
            fill = [j for j in range(K, 32) if resid[j]][:K - len(chosen)]
        elif bonus:
            chosen = sorted(range(32), key=lambda j: -(s[j] + bonus * resid[j]))[:K]
            deep += max(chosen) >= 24
        else:
            chosen = list(range(K))
        se = sum(p[:K]); sc = sum(p[j] for j in chosen); cs = set(chosen)
        disp += sum(p[j] for j in range(K) if j not in cs) / se
        tv += 0.5 * (sum(abs((p[j] / sc if j in cs else 0) - p[j] / se) for j in range(K)) + sum(p[j] for j in chosen if j >= K) / sc); ncnt += 1
        for j in chosen + fill:
            k = (l, i[j]); b = eb[l]
            if k in od:
                od.move_to_end(k); hit += b * (r >= half)
            else:
                miss += b * (r >= half)
                while used + b > B: used -= od.popitem(last=False)[1]
                od[k] = b; used += b
    tokh = (n - n // 2) / n_layers
    return hit / (hit + miss), miss / tokh / 2**20, disp / ncnt, tv / ncnt, deep / max(ncnt, 1)


print(f'cfg {a.cfg} cache {B / 2**20:.0f} MiB; hits and misses on the 2nd half; damage per (token, cached layer)')
print(f'{"policy":18s} {"hits":>7s} {"miss MiB/tok":>12s} {"displaced":>10s} {"TV":>8s} {"rank>=25":>8s}')
for lam in [float(x) for x in a.lams.split(',')]:
    h, mm, d, t, dp = run(bonus=lam * delta)
    print(f'{"exact" if lam == 0 else f"bias lam={lam:g}":18s} {h:7.1%} {mm:12.1f} {d:10.4f} {t:8.4f} {dp:8.2%}', flush=True)
for tau in [int(x) for x in a.taus.split(',') if x]:
    h, mm, d, t, dp = run(tau=tau)
    print(f'{f"tau={tau}":18s} {h:7.1%} {mm:12.1f} {d:10.4f} {t:8.4f}', flush=True)
