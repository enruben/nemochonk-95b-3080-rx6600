# tracesim.py TRAIN.trace TEST.trace [BUDGET_MIB...] : offline routing analysis (no GPU, seconds).
# - skew per layer: share of decode reads that land in the top 5/10/25/50 % experts of the layer
# - static hot set: the experts with the most TRAIN reads per byte that fit in BUDGET MiB of VRAM; hit rate h on TRAIN and on TEST
# - dynamic LRU cache of BUDGET MiB replayed on TEST (cold start and warm start from the TRAIN hot set)
# - hybrid: static hot set of (BUDGET - D) MiB + LRU of D MiB for the rest
# - prefill: share of the experts (bytes) touched by a window of W tokens, from the decode records of TEST
import struct, sys, collections
# MiB of routed experts per block (tools/gguf_map.py)
EXPS_MIB = {3: 1176, 4: 840, 5: 936, 7: 1080, 8: 1080, 9: 936, 10: 1248, 12: 1176, 13: 1248, 14: 1248, 15: 1248, 17: 1080, 18: 1032,
            19: 1176, 20: 1248, 22: 1080, 23: 1080, 24: 1152, 25: 1080, 27: 1248, 28: 1152, 29: 984, 30: 1104, 32: 1104, 33: 1056,
            34: 1032, 36: 1080, 37: 1320}


def read_trace(path):
    data = open(path, 'rb').read(); assert data[:4] == b'MCT1', path
    pos = 4

    def take(fmt):
        nonlocal pos
        v = struct.unpack_from('<' + fmt, data, pos); pos += struct.calcsize('<' + fmt); return v
    n_layer, n_used, n_group = take('3I'); lay = {}
    for _ in range(n_group):
        _, n_expert, nl = take('3I'); layers = take(f'{nl}I'); take('2d'); take('3Q'); nt, = take('I'); nb2 = take(f'{nt}Q')
        # nb2: bytes of one expert per tensor, 2 tensors (up, down) per layer in the group
        for il in layers: lay[il] = (n_expert, EXPS_MIB[il] * 2**20 // n_expert)
    dec, pre = [], []   # decode: list of (il, ids) with 1 token; prefill: larger lookups
    while pos < len(data):
        if pos + 12 > len(data): break
        il, nu, n = struct.unpack_from("<3i", data, pos)
        if pos + 12 + 4 * n > len(data): break
        ids = struct.unpack_from(f"<{n}i", data, pos + 12); pos += 12 + 4 * n
        (dec if n == nu else pre).append((il, ids))
    return lay, dec, pre


def main():
    lay, tr, _ = read_trace(sys.argv[1]); lay2, te, te_pre = read_trace(sys.argv[2])
    budgets = [int(x) for x in sys.argv[3:]] or [2000, 4000, 6000, 8000, 10000, 12000]
    layers = sorted(lay); MiB = 2**20
    tot = sum(n * b for n, b in lay.values()) / MiB
    print(f'layers traced {layers[0]}-{layers[-1]} ({len(layers)}), experts {tot:.0f} MiB, '
          f'train {len(tr) // len(layers)} tok, test {len(te) // len(layers)} tok, bytes read per token {sum(10 * b for _, b in lay.values()) / MiB:.0f} MiB')
    cnt = collections.Counter(); cnt_te = collections.Counter()
    for il, ids in tr:
        for e in ids: cnt[(il, e)] += 1
    for il, ids in te:
        for e in ids: cnt_te[(il, e)] += 1
    print('\nskew (share of TEST decode reads in the top x % experts of each layer, ranked on TRAIN | ranked on TEST itself)')
    for il in layers:
        n = lay[il][0]; rk = sorted(range(n), key=lambda e: -cnt[(il, e)]); rk2 = sorted(range(n), key=lambda e: -cnt_te[(il, e)])
        t = sum(cnt_te[(il, e)] for e in range(n)) or 1; row = []
        for p in (5, 10, 25, 50):
            k = n * p // 100; row.append(f'{sum(cnt_te[(il, e)] for e in rk[:k]) / t:4.0%}|{sum(cnt_te[(il, e)] for e in rk2[:k]) / t:4.0%}')
        print(f'  blk {il:2d} ' + '  '.join(row) + f'   never used in train: {sum(1 for e in range(n) if not cnt[(il, e)])}')

    def hot(budget, c):   # static set: most reads per byte
        s = set(); used = 0
        for (il, e), v in sorted(c.items(), key=lambda kv: -kv[1] / lay[kv[0][0]][1]):
            b = lay[il][1]
            if used + b <= budget * MiB: s.add((il, e)); used += b
        return s

    def h_static(s, recs):   # byte-weighted hit rate
        hit = tot_b = 0
        for il, ids in recs:
            b = lay[il][1]
            for e in ids: tot_b += b; hit += b * ((il, e) in s)
        return hit / tot_b

    def h_lru(budget, recs, warm=(), fixed=frozenset()):
        od = collections.OrderedDict((k, 1) for k in warm); used = sum(lay[k[0]][1] for k in od); hit = tot_b = 0
        for il, ids in recs:
            b = lay[il][1]
            for e in ids:
                k = (il, e); tot_b += b
                if k in fixed: hit += b; continue
                if k in od: od.move_to_end(k); hit += b; continue
                while used + b > budget * MiB and od: used -= lay[od.popitem(last=False)[0][0]][1]
                if used + b <= budget * MiB: od[k] = 1; used += b
        return hit / tot_b

    print('\nhit rate h (bytes) on TEST decode | static = hot set from TRAIN | oracle = hot set from TEST itself')
    print('  budget MiB  static  oracle  LRU cold  LRU warm  static+LRU(1000)  static in-sample(TRAIN)')
    for B in budgets:
        s = hot(B, cnt); row = [h_static(s, te), h_static(hot(B, cnt_te), te), h_lru(B, te), h_lru(B, te, warm=sorted(s))]
        if B > 1000: s2 = hot(B - 1000, cnt); row.append(h_lru(1000, te, fixed=s2))
        else: row.append(float('nan'))
        row.append(h_static(s, tr))
        print(f'  {B:9d}  ' + '  '.join(f'{x:7.1%}' for x in row))
    print('\nprefill: share of expert bytes touched by a window of W tokens (TEST decode records, consecutive tokens)')
    nl = len(layers); toks = len(te) // nl
    for W in (128, 512, 1024, 2048):
        if W > toks: break
        us = []
        for s0 in range(0, toks - W + 1, W):
            seen = set()
            for il, ids in te[s0 * nl:(s0 + W) * nl]:
                for e in ids: seen.add((il, e))
            us.append(sum(lay[il][1] for il, _ in seen) / (tot * MiB))
        print(f'  W {W:5d}: u = {sum(us) / len(us):.2f} (min {min(us):.2f}, max {max(us):.2f}, {len(us)} windows)')
    if te_pre:
        for il, ids in te_pre[:nl]: pass
        big = [(il, ids) for il, ids in te_pre if len(ids) >= 10 * 64]
        if big: print(f'  real prompt lookups >= 64 tok: {len(big)}; mean share of the layer touched {sum(len(set(ids)) / lay[il][0] for il, ids in big) / len(big):.2f}')


if __name__ == "__main__": main()
