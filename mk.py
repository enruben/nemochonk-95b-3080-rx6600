# Configs are run from the repo root (runq.sh cds there).
# [LLAMA_BIN=/path/llama-server] mk.py NAME ARGS...  -> configs/NAME.json (LLAMA_BIN selects a non-baseline build) for the skill's bench.py
import json, os, sys
n = sys.argv[1]; a = sys.argv[2:]
W = os.path.dirname(os.path.abspath(__file__)); H = os.path.expanduser("~")
t = lambda x: "~" + x[len(H):] if x.startswith(H + "/") else x   # no absolute home paths in configs; start.sh expands ~/
a = [t(x) for x in a]
json.dump({"name": n, "base_url": "http://127.0.0.1:8089", "model": "nemochonk", "launch": ["./start.sh", n, *(["--bin", t(os.environ["LLAMA_BIN"])] if os.environ.get("LLAMA_BIN") else []), "--", *a],
           "stop": ["./stop.sh"], "health_timeout_s": 900, "concurrency": 1, "prefill_lengths": [4096],
           "temperature": 0.0, "require_ac": False, "args": a}, open(f"{W}/configs/{n}.json", "w"), indent=1)
