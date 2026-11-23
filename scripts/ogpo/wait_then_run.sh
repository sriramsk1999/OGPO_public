#!/bin/bash
# Wait until all given PIDs have exited, then run a command (used to queue runs behind others on a GPU).
#
# Usage:
#   nohup bash scripts/ogpo/wait_then_run.sh "PID1 PID2" <command...> > run.out 2>&1 &
#
# Polls every 5 minutes, then waits 2 more minutes so the finished runs' GPU memory is released.
pids="$1"; shift
echo "[wait_then_run] $(date): waiting for PIDs: $pids"
while :; do
  alive=0
  for p in $pids; do kill -0 "$p" 2>/dev/null && alive=1; done
  [ "$alive" -eq 0 ] && break
  sleep 300
done
sleep 120
echo "[wait_then_run] $(date): PIDs exited, starting: $*"
exec "$@"
