#!/bin/bash
# memwatch.sh PID LOG : while PID lives, log MemAvailable / swap used / swap-in pages per second every second; if MemAvailable
# drops under MINAVAIL MiB (default 2000; under HARDAVAIL, default 900, kill -9) or swap grows more than SWAPGROW MiB (default 1500) over its value at start and passes SWAPOK MiB (default 2800: after a fresh boot swap starts empty and pinning the model moves ~2 GiB of the desktop to zram, which is normal), stop the
# server by its own PID (SIGTERM, then SIGKILL after 10 s; never through stop.sh, whose srv.pid may be the next server's) and log MEMWATCH_ABORT. Started by start.sh.
W="$(cd "$(dirname "$0")/.." && pwd)"; p=$1; log=$2; MIN=${MINAVAIL:-2000}; HARD=${HARDAVAIL:-900}; GROW=${SWAPGROW:-1500}; OK=${SWAPOK:-2800}
sw() { awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo; }
s0=$(sw); pin0=$(awk '/pswpin/{print $2}' /proc/vmstat); minav=999999; maxsw=$s0
while kill -0 $p 2>/dev/null; do
  av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); s=$(sw); pin=$(awk '/pswpin/{print $2}' /proc/vmstat)
  [ $av -lt $minav ] && minav=$av; [ $s -gt $maxsw ] && maxsw=$s
  echo "$(date +%T) avail $av swap $s swpin/s $((pin-pin0))" >> $log; pin0=$pin
  [ $av -lt $HARD ] && { echo "MEMWATCH_KILL avail $av" >> $log; kill -9 $p; break; }   # graceful stop is too slow with pinned memory
  if [ $av -lt $MIN ] || { [ $((s-s0)) -gt $GROW ] && [ $s -gt $OK ]; }; then echo "MEMWATCH_ABORT avail $av swap $s (start $s0)" >> $log; kill $p 2>/dev/null; for i in $(seq 1 40); do kill -0 $p 2>/dev/null || break; sleep 0.25; done; kill -9 $p 2>/dev/null; break; fi
  sleep 0.25
done
echo "END minavail $minav maxswap $maxsw startswap $s0" >> $log
