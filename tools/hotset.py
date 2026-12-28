# hotset.py OUT_COLD.txt R_MIB TRACE... : static hot set for LLAMA_MOE_PIN_PARTIAL. The experts with the most decode reads per byte
# over the TRACEs (summed) that fit in R_MIB are hot (pinned in place, cached on the 3080); the others, and every expert of a MoE layer
# that no trace covers, go to OUT_COLD.txt as LLAMA_MOE_HOST_LIST lines "il e0 e1 ..." (the CPU computes them from mmap).
import sys, os, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tracesim import read_trace, EXPS_MIB
MiB = 2**20
out, R = sys.argv[1], int(sys.argv[2]) * MiB
cnt = collections.Counter(); size = {il: mib * MiB // 512 for il, mib in EXPS_MIB.items()}
for p in sys.argv[3:]:
    lay, dec, _ = read_trace(p)
    for il, ids in dec:
        for e in ids: cnt[(il, e)] += 1
hot = set(); used = 0
for (il, e), v in sorted(cnt.items(), key=lambda kv: (-kv[1] / size[kv[0][0]], kv[0])):
    if used + size[il] <= R: hot.add((il, e)); used += size[il]
with open(out, 'w') as f:
    n_cold = 0
    for il in sorted(EXPS_MIB):
        cold = [e for e in range(512) if (il, e) not in hot]; n_cold += len(cold)
        f.write(f'{il} ' + ' '.join(map(str, cold)) + '\n')
print(f'hot {len(hot)} experts {used / MiB:.0f} MiB, cold {n_cold} experts '
      f'{sum(size[il] for il in EXPS_MIB) * 512 / MiB - used / MiB:.0f} MiB -> {out}')
