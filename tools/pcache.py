# pcache.py GGUF REGEX... : after the server has loaded, drop from the page cache the tensors that live on the GPUs
# (POSIX_FADV_DONTNEED) and read the host tensors (names matching any REGEX, plus token_embd) sequentially so that they are
# resident. Reason: the file (34.5 GiB) does not fit in the page cache; loading the GPU tensors through mmap evicts host
# experts, and decode then faults them back one page at a time (~6 t/s for the first ~1000 tokens).
import os, re, struct, sys, time
path = os.path.expanduser(sys.argv[1]); R = [re.compile(x) for x in sys.argv[2:]] + [re.compile(r'^token_embd\.')]
f = open(path, 'rb'); rd = lambda fmt: struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
assert f.read(4) == b'GGUF'; rd('I'); nt, nkv = rd('QQ')
def s(): n, = rd('Q'); return f.read(n).decode('utf-8', 'replace')
SZ = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def val(t):
    if t == 8: return s()
    if t == 9:
        at, n = rd('IQ'); return [val(at) for _ in range(n)]
    return rd(SZ[t])[0]
align = 32
for _ in range(nkv):
    k = s(); t, = rd('I'); v = val(t)
    if k == 'general.alignment': align = v
T = []
for _ in range(nt):
    n = s(); nd, = rd('I'); rd('Q' * nd); rd('I'); off, = rd('Q'); T.append((off, n))
base = (f.tell() + align - 1) // align * align; end = os.path.getsize(path); T.sort()
fd = os.open(path, os.O_RDONLY); host = gpu = 0; t0 = time.time(); buf = bytearray(64 << 20)
for i, (off, n) in enumerate(T):
    a = base + off; b = base + T[i + 1][0] if i + 1 < len(T) else end
    if any(r.search(n) for r in R):
        host += b - a; p = a
        while p < b:
            k = os.preadv(fd, [memoryview(buf)[:min(len(buf), b - p)]], p); p += k
    else:
        gpu += b - a; os.posix_fadvise(fd, a, b - a, os.POSIX_FADV_DONTNEED)
print(f"pcache: host {host / 2**30:.2f} GiB read, gpu {gpu / 2**30:.2f} GiB dropped, {time.time() - t0:.1f} s", flush=True)
