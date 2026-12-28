# amd_pstate.py [peak|standard|min_sclk|min_mclk] : holds a stable GPU power state on the RX 6600 while this process lives (unprivileged
# amdgpu context call; the kernel returns to "auto" when the process exits). Prints the kernel's level, then waits for SIGTERM/EOF on stdin.
import ctypes, os, sys, signal
L = {'none': 0, 'standard': 1, 'min_sclk': 2, 'min_mclk': 3, 'peak': 4}[sys.argv[1] if len(sys.argv) > 1 else 'peak']
node = os.path.realpath('/dev/dri/by-path/pci-' + os.path.basename(os.path.realpath('/sys/class/drm/card2/device')) + '-render')
d = ctypes.CDLL('libdrm_amdgpu.so.1'); fd = os.open(node, os.O_RDWR)
dev = ctypes.c_void_p(); ctx = ctypes.c_void_p(); a = ctypes.c_uint32(); b = ctypes.c_uint32(); out = ctypes.c_uint32()
assert d.amdgpu_device_initialize(fd, ctypes.byref(a), ctypes.byref(b), ctypes.byref(dev)) == 0
assert d.amdgpu_cs_ctx_create(dev, ctypes.byref(ctx)) == 0
r = d.amdgpu_cs_ctx_stable_pstate(ctx, 6, L, ctypes.byref(out))  # AMDGPU_CTX_OP_SET_STABLE_PSTATE
print(node, 'ret', r, open('/sys/class/drm/card2/device/power_dpm_force_performance_level').read().strip(), flush=True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); signal.pause()
