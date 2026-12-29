#!/bin/bash
# start.sh NAME [--bin /path/llama-server] -- llama-server args...   (detached; pid in srv.pid; log in logs/srv-NAME.log)
# NEMO_QUANT=IQ2_S selects another quantization of the same family (default IQ3_XXS).
# GGML_VK_AMD_PSTATE=peak by default: with automatic clocks the RX 6600 corrupts the output (Qwen4 R5). Override from the env.
W="$(cd "$(dirname "$0")" && pwd)"; name=$1; shift
BIN=$HOME/src/llama.cpp-nemo/build/bin/llama-server
[ "$1" = "--bin" ] && { BIN=$2; shift 2; }
[ "$1" = "--" ] && shift
BIN="${BIN/#\~\//$HOME/}"; args=(); for a in "$@"; do args+=("${a/#\~\//$HOME/}"); done; set -- "${args[@]}"
cd "$W"; ./stop.sh
export GGML_VK_AMD_PSTATE=${GGML_VK_AMD_PSTATE:-peak}
# No gdb backtrace on abort: attaching gdb to a process with 21 GiB pinned ate ~5 GiB of RAM in seconds and was what caused the
# global OOMs of 2026-12-29 (the abort itself was usually a VRAM allocation failure).
export GGML_NO_BACKTRACE=${GGML_NO_BACKTRACE:-1}
M=$HOME/models/nemochonk-nano-95b-a7b
# Memory fence: the server runs in its own cgroup scope with a hard limit (NEMO_MEMMAX, default 28G of 31 GiB) and the
# highest OOM score, so that running out of memory kills only the server, never the desktop session (it happened: 2026-12-29).
ulimit -c 0   # no core dumps: dumping a 21 GiB pinned process is what exhausted memory on 2026-12-29
setsid nohup systemd-run --user --scope -q -p MemoryMax=${NEMO_MEMMAX:-28G} -p MemorySwapMax=2G sh -c 'echo 1000 > /proc/self/oom_score_adj; exec "$@"' sh $BIN -m $M/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-${NEMO_QUANT:-IQ3_XXS}.gguf \
  --host 127.0.0.1 --port 8089 --jinja --reasoning off -c 16384 -np 1 "$@" > $W/logs/srv-$name.log 2>&1 < /dev/null &
echo $! > $W/srv.pid
setsid nohup $W/tools/memwatch.sh $(cat $W/srv.pid) $W/logs/mem-$name.log > /dev/null 2>&1 < /dev/null &
