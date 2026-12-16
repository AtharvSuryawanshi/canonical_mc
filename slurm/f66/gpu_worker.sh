#!/bin/bash
# Work-stealing GPU worker: claims networks from $F66_STATE/queue.txt in order (atomic mkdir in $CLAIMS), and per network
# runs lesion_fingerprint.py, then lesion_components_k50.py (the k50 needs the fingerprint). Finished outputs are
# skipped. A failed network keeps its claim in this round; the retry round (gpu.sjob with a fresh CLAIMS)
# picks up every network still missing an output. usage: gpu_worker.sh <name>
W=$1
CACHE=results/cache/front_all_f66
LOG=$F66_STATE/logs/worker_${SLURM_JOB_ID}_${W}.log
echo "$(hostname) worker $W start $(date '+%F %T') claims $CLAIMS" >> "$LOG"
run_of() { [ "$1" = control ] && echo l1front || echo front66; }
while read -r net; do
  [ -z "$net" ] && continue
  p=${net%:*}; s=${net#*:}; r=$(run_of "$p")
  fp=$CACHE/$r/${p}_s${s}_fingerprint.npz; k5=$CACHE/$r/${p}_s${s}_components.npz
  [ -f "$fp" ] && [ -f "$k5" ] && continue
  [ -f "$F66_STATE/STOP" ] && break
  mkdir "$CLAIMS/${p}_s${s}" 2>/dev/null || continue
  NLOG=$F66_STATE/logs/net_${p}_s${s}.log
  echo "== $(hostname) worker $W $net $(date '+%F %T')" >> "$NLOG"
  rc=0
  [ -f "$fp" ] || python -u results/scripts/lesion_fingerprint.py --only "$net" --device cuda --threads 4 >> "$NLOG" 2>&1 < /dev/null || rc=$?
  [ $rc -eq 0 ] && { [ -f "$k5" ] || python -u results/scripts/lesion_components_k50.py --only "$net" --device cuda \
      --threads 4 --chunk 256 >> "$NLOG" 2>&1 < /dev/null || rc=$?; }
  echo "EXIT $rc $(date '+%F %T')" >> "$NLOG"
  echo "$(date '+%F %T') $net exit $rc" >> "$LOG"
done < "$F66_STATE/queue.txt"
echo "$(date '+%F %T') worker $W finished" >> "$LOG"
