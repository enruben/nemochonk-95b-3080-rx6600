# rxsim.py TRAIN.trace TEST.trace COLD_LIST [HOP_US] [RX_US_PER_EXPERT] (env XS, NS: grid) | rxsim.py list ... (see dump_list) : T0 of "the RX computes misses of the 3080 cache".
# Baseline (3080 only, R2-V-T-R21): VRAM LRU of 5400 MiB over the 28 MoE layers; experts of COLD_LIST (LLAMA_MOE_HOST_LIST)
# are always computed by the CPU (pinned RAM is the rest); a miss of a pinned expert is computed by the CPU or uploaded to a
# VRAM slot, cpu share 0.5 with the engine's per-layer carry (only uploads enter the LRU).
# RX pool of X MiB, policies:
#   ex-top S : static set, train reads/byte ranks [S, S+X) MiB; exclusive: those never enter VRAM, every access goes to the RX
#   dup-top S: same set, duplicate: VRAM LRU and uploads as in the baseline, the RX takes the accesses the CPU would compute
#   cold     : static set = hottest X MiB of COLD_LIST (exclusive by construction: they never enter VRAM anyway)
#   cpu-top  : static set = hottest X MiB of the experts the CPU computes in the baseline replay of TRAIN (duplicate)
#   lru B    : dynamic LRU of X MiB fed by CPU-computed misses, upload budget B MiB/token (token bucket), duplicate
# Layer gate N: the RX is used in a layer only if it holds >= N of the experts that would otherwise go to the CPU; else CPU.
# Cost model (per token): per layer wait = max(0, max(cpu_ms*n_cpu, hop+rx_ms*n_rx) - O) + upload ms; O is calibrated so that
# the baseline wait equals WAIT0 (3.3 ms measured). Output: per token counts and predicted ms/token.
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiersim import read_trace, extend, LRU, MiB

CPU_CNT = None
V_MIB = 5400; SHARE = 0.5; CPU_MS = 0.10; UP_MS_PER_MIB = 0.26 / 26; WAIT0 = 3.3; T0_MS = 17.5


def load_cold(path):
    s = set()
    for line in open(path):
        p = line.split()
        if p: s.update((int(p[0]), int(e)) for e in p[1:])
    return s


def sim(lay, tr_cnt, te, cold, pol, X, arg, N, keep_per_layer=False):
    nl = len(lay); half = len(te) // 2
    vr = LRU(V_MIB * MiB)
    rx = None; rxset = set(); bucket = 0.0
    keys = [(il, e) for il in lay for e in range(lay[il][0])]
    if pol in ('ex-top', 'dup-top'):
        order = sorted(keys, key=lambda k: -tr_cnt[k] / lay[k[0]][1]); used = 0
        for k in order:
            b = lay[k[0]][1]; used += b
            if used <= arg * MiB: continue
            if used > (arg + X) * MiB: break
            rxset.add(k)
    elif pol == 'cold':
        used = 0
        for k in sorted(cold, key=lambda k: -tr_cnt[k] / lay[k[0]][1]):
            b = lay[k[0]][1]
            if used + b > X * MiB: break
            used += b; rxset.add(k)
    elif pol == 'cpu-top':   # hottest X MiB among what the CPU computes in the baseline replay of TRAIN (tr_cnt['cpu'])
        used = 0
        for k, _ in tr_cnt['cpu'].most_common():
            b = lay[k[0]][1]
            if used + b > X * MiB: continue
            used += b; rxset.add(k)
    elif pol == 'lru':
        rx = LRU(X * MiB)
    carry = collections.Counter(); st = collections.Counter(); per_layer = []
    sq = int(round(SHARE * 65536))
    for i, (il, ids) in enumerate(te):
        m = i >= half; b = lay[il][1]
        if pol == 'lru': bucket = min(bucket + arg / nl * MiB, 4 * arg * MiB + b)
        n_hit = n_up = n_cpu = 0; rx_cand = []; cpu_list = []
        for e in ids:
            k = (il, e)
            if pol == 'ex-top' and k in rxset: rx_cand.append(k); continue
            if vr.hit(k): n_hit += 1; continue
            if k in cold: to_cpu = True
            else:   # pinned miss: share to the CPU with the engine's carry, else upload into the LRU
                acc = sq + carry[il]; carry[il] = acc & 0xffff; to_cpu = bool(acc >> 16)
            if not to_cpu: n_up += 1; vr.put(k, b, lay); continue
            # duplicate policies: the RX takes what the CPU would compute, if it holds it
            if (pol in ('dup-top', 'cold', 'cpu-top') and k in rxset) or (pol == 'lru' and rx.hit(k)): rx_cand.append(k); continue
            cpu_list.append(k)
            if CPU_CNT is not None and i < len(te): CPU_CNT[k] += 1
        n_rx = len(rx_cand)
        if n_rx and n_rx < N: cpu_list += rx_cand; n_rx = 0   # layer gate: the few go to the CPU
        if pol == 'lru':
            for k in cpu_list:
                if bucket >= b: bucket -= b; rx.put(k, b, lay); st['rx_fill'] += m
        n_cpu = len(cpu_list)
        if m:
            st['acc'] += len(ids); st['hit'] += n_hit; st['up'] += n_up; st['cpu'] += n_cpu; st['rx'] += n_rx
            st['rxl'] += n_rx > 0; st['cold'] += sum(k in cold for k in cpu_list)
            per_layer.append((n_cpu, n_rx, n_up * b / MiB))
    nt = (len(te) - half) / nl
    return {k: v / nt for k, v in st.items()}, per_layer, nt


def cost(per_layer, nt, O, hop_ms, rx_ms):
    w = 0.0
    for n_cpu, n_rx, up_mib in per_layer:
        c = CPU_MS * n_cpu; r = (hop_ms + rx_ms * n_rx) if n_rx else 0.0
        w += max(0.0, max(c, r) - O) + up_mib * UP_MS_PER_MIB
    return w / nt


def main():
    hop_ms = float(sys.argv[4]) / 1000 if len(sys.argv) > 4 else 0.3
    rx_ms = float(sys.argv[5]) / 1000 if len(sys.argv) > 5 else 0.02
    lay, tr, _ = read_trace(sys.argv[1]); lay2, te, _ = read_trace(sys.argv[2])
    tr = extend(lay, tr); te = extend(lay2, te); lay.update(lay2)
    cold = load_cold(sys.argv[3])
    cnt = collections.Counter((il, e) for il, ids in tr for e in ids)
    print(f'layers {len(lay)}, cold list {len(cold)} experts {sum(lay[k[0]][1] for k in cold) / MiB:.0f} MiB; hop {hop_ms * 1e3:.0f} us + {rx_ms * 1e3:.0f} us/expert; CPU {CPU_MS * 1e3:.0f} us/expert')
    global CPU_CNT
    CPU_CNT = collections.Counter(); sim(lay, cnt, tr, cold, 'none', 0, 0, 1); cnt['cpu'] = CPU_CNT; CPU_CNT = None
    r0, pl0, nt = sim(lay, cnt, te, cold, 'none', 0, 0, 1)
    # calibrate O: baseline wait == WAIT0
    lo, hi = 0.0, 2.0
    for _ in range(50):
        O = (lo + hi) / 2
        if cost(pl0, nt, O, 0, 0) > WAIT0: lo = O
        else: hi = O
    O = (lo + hi) / 2
    print(f'calibrated per-layer overlap O = {O * 1e3:.0f} us (baseline wait {cost(pl0, nt, O, 0, 0):.2f} ms)')
    hdr = f'{"policy":8s} {"X":>5s} {"arg":>5s} {"N":>2s} | {"hit%":>5s} {"VRAM":>5s} {"RX":>5s} {"RXlay":>5s} {"CPU":>5s} {"cold":>5s} {"up":>5s} {"fill":>4s} | {"wait":>5s} {"ms/tok":>6s} {"gain":>5s}'
    print(hdr)
    def row(pol, X, arg, N):
        r, pl, _ = sim(lay, cnt, te, cold, pol, X, arg, N)
        w = cost(pl, nt, O, hop_ms, rx_ms); ms = T0_MS - WAIT0 + w
        print(f'{pol:8s} {X:5d} {arg:5d} {N:2d} | {100 * r["hit"] / r["acc"]:5.1f} {r["hit"]:5.1f} {r.get("rx", 0):5.1f} {r.get("rxl", 0):5.1f} {r["cpu"]:5.1f} '
              f'{r.get("cold", 0):5.1f} {r["up"]:5.1f} {r.get("rx_fill", 0):4.1f} | {w:5.2f} {ms:6.2f} {T0_MS - ms:+5.2f}', flush=True)
    row('none', 0, 0, 1)
    XS = [int(x) for x in os.environ.get('XS', '4096,5120,6144,6656').split(',')]
    NS = [int(x) for x in os.environ.get('NS', '1,2,3,4').split(',')]
    for X in XS:
        for N in NS:
            row('cold', X, 0, N)
            row('cpu-top', X, 0, N)
            for S in (0, 3000, 6000):
                row('ex-top', X, S, N)
                row('dup-top', X, S, N)
            for B in (2, 5, 10):
                row('lru', X, B, N)


def dump_list(argv):
    # rxsim.py list TRAIN.trace COLD_LIST X_MIB OUT : the 'cold' RX set (hottest X MiB of COLD_LIST by TRAIN reads/byte) as
    # LLAMA_MOE_RX_LIST (one line per layer "il e0 e1 ...")
    lay, tr, _ = read_trace(argv[0]); tr = extend(lay, tr); cold = load_cold(argv[1]); X = int(argv[2])
    cnt = collections.Counter((il, e) for il, ids in tr for e in ids)
    used = 0; by = collections.defaultdict(list)
    for k in sorted(cold, key=lambda k: -cnt[k] / lay[k[0]][1]):
        b = lay[k[0]][1]
        if used + b > X * MiB: break
        used += b; by[k[0]].append(k[1])
    with open(argv[3], 'w') as f:
        for il in sorted(by): f.write(f'{il} ' + ' '.join(map(str, sorted(by[il]))) + '\n')
    print(f'{sum(map(len, by.values()))} experts, {used / MiB:.0f} MiB in {len(by)} layers -> {argv[3]}')


if __name__ == '__main__':
    dump_list(sys.argv[2:]) if sys.argv[1] == 'list' else main()
