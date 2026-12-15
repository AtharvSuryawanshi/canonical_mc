#!/bin/bash
# Work-stealing worker for lesion_masks.py: claims networks from ~/masks/queue.txt in order (atomic mkdir),
# skips finished ones (*_masks.npz exists), stops claiming seed>=1 networks after CLAIM_DEADLINE (epoch s), and after
# each network regenerates lesion_masks_summary.txt (under flock).  usage: worker.sh <name> <threads>
W=$1; T=$2
source ~/masks/config.sh
cd /home/go23tan/canonical_mc
export CMC_FRONT=l1 OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
WLOG=$LOGDIR/worker_${W}.log
{ hostname; echo "worker $W start $(date '+%F %T') threads $T args $ARGS"; } >> $WLOG
while read -r net; do
  [ -z "$net" ] && continue
  p=${net%:*}; s=${net#*:}
  [ -f $OUTDIR/${p}_s${s}_masks.npz ] && continue
  now=$(date +%s)
  if [ "$s" != "0" ] && [ $now -gt $CLAIM_DEADLINE ]; then continue; fi
  [ $now -gt $HARD_END ] && break
  mkdir ~/masks/claims/${p}_s${s} 2>/dev/null || continue
  echo "$(hostname) $W $(date '+%F %T') claims $net" >> ~/masks/claims/${p}_s${s}/who
  echo "$(date '+%F %T') claims $net" >> $WLOG
  NLOG=$LOGDIR/$(hostname)_${p}_s${s}.log
  { hostname; echo "worker $W net $net start $(date '+%F %T')"; } > $NLOG
  nice -n 10 $PY -u results/scripts/lesion_masks.py --only $net --threads $T $ARGS >> $NLOG 2>&1 < /dev/null
  rc=$?
  echo "EXIT $rc $(date '+%F %T')" >> $NLOG
  echo "$(date '+%F %T') $net exit $rc: $(grep masks.npz $NLOG | tail -1)" >> $WLOG
  if [ $rc -ne 0 ]; then
    n=$(cat ~/masks/claims/${p}_s${s}/fails 2>/dev/null || echo 0); n=$((n+1)); echo $n > ~/masks/claims/${p}_s${s}/fails
    if [ $n -lt 2 ]; then mv ~/masks/claims/${p}_s${s} ~/masks/claims/retry_${p}_s${s}_$(date +%s); fi
  else
    ( flock 9; $PY results/scripts/lesion_masks.py --summary >> $WLOG 2>&1 < /dev/null ) 9> ~/masks/summary.lock
  fi
done < ~/masks/queue.txt
echo "$(date '+%F %T') worker $W finished" >> $WLOG
