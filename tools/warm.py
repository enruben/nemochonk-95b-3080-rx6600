# warm.py CFG OUT : run the config's launch command, wait for /health, send WARM (env, default 2) requests of 512 greedy tokens
# (prompts outside the bench panel), print startup and warm-up speeds, write OUT = CFG without "launch" (same name).
import json, os, subprocess, sys, time, urllib.request
c = json.load(open(sys.argv[1])); u = c['base_url']; t0 = time.time()
subprocess.run(c['launch'], check=True)
while True:
    try:
        urllib.request.urlopen(u + '/health', timeout=5); break
    except Exception:
        if time.time() - t0 > c.get('health_timeout_s', 900): sys.exit('no health')
        try: os.kill(int(open('srv.pid').read()), 0)          # the server died while loading (e.g. OOM): stop waiting
        except Exception: sys.exit('server exited before /health (see logs/srv-NAME.log)')
        time.sleep(1)
print(f"startup {time.time() - t0:.1f} s", flush=True)
# host tensors = the -ot patterns placed on CPU; PCACHE=0 skips the page-cache step
a = c['launch']; pats = [y.rsplit('=', 1)[0] for i, x in enumerate(a) if i and a[i - 1] in ('-ot', '--override-tensor') for y in x.split(',') if y.endswith('=CPU')]
# the served quantization: NEMO_QUANT=... in the launch command (start.sh default IQ3_XXS)
q = next((x.split('=', 1)[1] for x in a if x.startswith('NEMO_QUANT=')), os.environ.get('NEMO_QUANT', 'IQ3_XXS'))
if os.environ.get('PCACHE', '1') != '0':
    subprocess.run([sys.executable, '-I', os.path.dirname(os.path.abspath(__file__)) + '/pcache.py',
                    '~/models/nemochonk-nano-95b-a7b/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-%s.gguf' % q, *pats], check=True)
P = ["Describe in detail how a modern CPU pipeline handles branch misprediction, with examples.",
     "Escribe una guía detallada para plantar un huerto urbano en un balcón, con calendario por estaciones."]
for i in range(int(os.environ.get('WARM', 2))):
    b = {'messages': [{'role': 'user', 'content': P[i % 2]}], 'temperature': 0, 'max_tokens': 512, 'cache_prompt': False}
    r = urllib.request.Request(u + '/v1/chat/completions', json.dumps(b).encode(), {'Content-Type': 'application/json'})
    t = json.load(urllib.request.urlopen(r, timeout=1800))['timings']
    print(f"warm {i}: gen {t['predicted_n']} tok {t['predicted_per_second']:.2f} t/s", flush=True)
c.pop('launch'); json.dump(c, open(sys.argv[2], 'w'), indent=1)
