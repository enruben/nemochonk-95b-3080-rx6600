# cfgsim.py TEST.trace "STATIC_LAYERS:CACHE_MIB" ... : host MiB read per token for a split = whole layers static in VRAM + LRU cache
# over the other traced layers (ideal LRU, warm after the first half of the trace). Example: cfgsim.py traces/bench.trace 3,4,5,7:2000 :6000
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace
lay, te, _ = read_trace(sys.argv[1]); MiB = 2**20; nl = len(lay); half = len(te) // 2
for spec in sys.argv[2:]:
    st, mib = spec.split(':'); st = {int(x) for x in st.split(',') if x}; B = int(mib) * MiB
    od = collections.OrderedDict(); used = 0; miss = tot = 0
    for i, (il, ids) in enumerate(te):
        b = lay[il][1]
        for e in ids:
            if i >= half: tot += b
            if il in st: continue
            k = (il, e)
            if k in od: od.move_to_end(k); continue
            if i >= half: miss += b
            while used + b > B and od: used -= lay[od.popitem(last=False)[0][0]][1]
            if used + b <= B: od[k] = 1; used += b
    ntok = (len(te) - half) / nl
    host = sum(n * b for l, (n, b) in lay.items() if l not in st) / MiB; vram = sum(n * b for l, (n, b) in lay.items() if l in st) / MiB + int(mib)
    print(f'static {sorted(st)} + LRU {mib} MiB: VRAM {vram:.0f} MiB, host {host:.0f} MiB, miss {miss / ntok / MiB:6.1f} MiB/token of {tot / ntok / MiB:.0f} (h = {1 - miss / tot:.1%})')
