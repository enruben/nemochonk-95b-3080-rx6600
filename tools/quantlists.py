# quantlists.py R_MIB RX_MIB SUFFIX TRACE... : cold list (LLAMA_MOE_HOST_LIST) and RX list (LLAMA_MOE_RX_LIST) for another
# quantization of the same model, reusing the routing traces of IQ3_XXS with the expert sizes of that file (SIZES below).
# Writes traces/cold-SUFFIX.txt and traces/rx-SUFFIX.txt. Hot = most decode reads per byte that fit in R_MIB; RX = hottest cold.
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace
SIZES = {'IQ2_S': {3: 1176, 4: 732, 5: 840, 7: 888, 8: 840, 9: 888, 10: 1176, 12: 1248, 13: 984, 14: 1176, 15: 1248, 17: 984,
                   18: 936, 19: 1080, 20: 1080, 22: 984, 23: 1032, 24: 1080, 25: 1152, 27: 1080, 28: 984, 29: 936, 30: 1032,
                   32: 984, 33: 888, 34: 888, 36: 1104, 37: 1104}}
MiB = 2**20; R = int(sys.argv[1]) * MiB; X = int(sys.argv[2]) * MiB; suf = sys.argv[3]; S = SIZES[suf.split('-')[0]]
size = {il: m * MiB // 512 for il, m in S.items()}; cnt = collections.Counter()
for p in sys.argv[4:]:
    for il, ids in read_trace(p)[1]:
        for e in ids: cnt[(il, e)] += 1
order = sorted(((il, e) for il in S for e in range(512)), key=lambda k: (-cnt[k] / size[k[0]], k))
hot, rx, u, ux = set(), set(), 0, 0
for k in order:
    if u + size[k[0]] <= R: hot.add(k); u += size[k[0]]
    elif ux + size[k[0]] <= X and cnt[k] > 0: rx.add(k); ux += size[k[0]]
W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
with open(f'{W}/traces/cold-{suf}.txt', 'w') as f:
    for il in sorted(S): f.write(f'{il} ' + ' '.join(str(e) for e in range(512) if (il, e) not in hot) + '\n')
with open(f'{W}/traces/rx-{suf}.txt', 'w') as f:
    for il in sorted(S):
        l = [str(e) for e in range(512) if (il, e) in rx]
        if l: f.write(f'{il} ' + ' '.join(l) + '\n')
tot = sum(S.values()) * MiB
print(f'hot {u/MiB:.0f} MiB, cold {(tot-u)/MiB:.0f} MiB, of which RX {ux/MiB:.0f} MiB ({len(rx)} experts), left on mmap {(tot-u-ux)/MiB:.0f} MiB')
