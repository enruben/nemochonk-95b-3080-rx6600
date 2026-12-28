#!/bin/bash
# memwatch.sh PID LOG : while PID lives, log MemAvailable / swap used / swap-in pages per second every second; if MemAvailable
# drops under MINAVAIL MiB (default 1200) or swap grows more than SWAPGROW MiB (default 1500) over its value at start, stop the
# server through stop.sh (graceful by PID) and log MEMWATCH_ABORT. Started by start.sh.
W="$(cd "$(dirname "$0")/.." && pwd)"; p=$1; log=$2; MIN=${MINAVAIL:-1200}; GROW=${SWAPGROW:-1500}
sw() { awk '/SwapTotal/{t=$2}/SwapFree/{f=$2}END{print int((t-f)/1024)}' /proc/meminfo; }
s0=$(sw); pin0=$(awk '/pswpin/{print $2}' /proc/vmstat); minav=999999; maxsw=$s0
while kill -0 $p 2>/dev/null; do
  av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo); s=$(sw); pin=$(awk '/pswpin/{print $2}' /proc/vmstat)
  [ $av -lt $minav ] && minav=$av; [ $s -gt $maxsw ] && maxsw=$s
  echo "$(date +%T) avail $av swap $s swpin/s $((pin-pin0))" >> $log; pin0=$pin
  if [ $av -lt $MIN ] || [ $((s-s0)) -gt $GROW ]; then echo "MEMWATCH_ABORT avail $av swap $s (start $s0)" >> $log; $W/stop.sh; break; fi
  sleep 1
done
echo "END minavail $minav maxswap $maxsw startswap $s0" >> $log
