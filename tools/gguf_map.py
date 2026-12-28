# gguf_map.py FILE : metadata of the architecture and MiB per block (experts / rest) from tensor offsets (no numpy)
import struct, sys, re, os, collections
f = open(sys.argv[1], 'rb'); rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
assert f.read(4) == b'GGUF'; ver, = rd('I'); nt, nkv = rd('QQ')
def s(): n, = rd('Q'); return f.read(n).decode('utf-8', 'replace')
SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    if t == 8: return s()
    if t == 9:
        at, n = rd('IQ'); return [val(at) for _ in range(n)]
    return rd(SZ[t])[0]
align = 32; arch = ''
for _ in range(nkv):
    k = s(); t, = rd('I'); v = val(t)
    if k == 'general.architecture': arch = v
    if k == 'general.alignment': align = v
    if arch and k.startswith(arch + '.'): print(k, v if not isinstance(v, list) else (len(v), v[:48]))
T = []
for _ in range(nt):
    n = s(); nd, = rd('I'); dims = rd('Q' * nd); ty, = rd('I'); off, = rd('Q'); T.append([off, n, dims, ty])
base = (f.tell() + align - 1) // align * align; end = os.path.getsize(sys.argv[1])
T.sort(); L = collections.defaultdict(lambda: collections.defaultdict(float)); other = {}; types = collections.defaultdict(set)
for i, (off, n, dims, ty) in enumerate(T):
    sz = ((T[i + 1][0] if i + 1 < len(T) else end - base) - off) / 2**20
    m = re.match(r'blk\.(\d+)\.(.*)', n)
    if m:
        k = 'exps' if '_exps' in m.group(2) else 'rest'; L[int(m.group(1))][k] += sz
        if k == 'exps': types[m.group(2)].add(ty)
    else: other[n] = (round(sz), dims, ty)
for b in sorted(L): print(b, {k: round(v) for k, v in L[b].items()})
print('non-block', other); print('expert types by tensor', dict(types))
print('total exps MiB', round(sum(v['exps'] for v in L.values())), 'rest MiB', round(sum(v['rest'] for v in L.values())))
