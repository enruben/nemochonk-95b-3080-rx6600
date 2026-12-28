#!/bin/bash
# graceful stop by PID (never by pattern), wait for exit
W="$(cd "$(dirname "$0")" && pwd)"; [ -f $W/srv.pid ] || exit 0
p=$(cat $W/srv.pid); kill -TERM $p 2>/dev/null
for i in $(seq 1 60); do kill -0 $p 2>/dev/null || break; sleep 1; done
kill -0 $p 2>/dev/null && kill -KILL $p; rm -f $W/srv.pid; exit 0
