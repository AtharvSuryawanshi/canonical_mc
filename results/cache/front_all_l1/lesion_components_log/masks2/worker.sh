#!/bin/bash
# Work-stealing worker for lesion_components_k50.py: claims networks from ~/masks2/queue.txt in order (atomic mkdir),
# skips finished ones (*_components.npz exists), stops claiming after SUBMIT_DEADLINE.
# usage: worker.sh <name> <threads> <device cpu|cuda>
W=$1; T=$2; DEV=${3:-cpu}
source ~/masks2/config.sh
cd /home/go23tan/canonical_mc
export CMC_FRONT=l1 OMP_NUM_THREADS=$T MKL_NUM_THREADS=$T
EXTRA=""; [ "$DEV" = cuda ] && EXTRA="--chunk 256"
WLOG=$LOGDIR/worker_${W}.log
{ hostname; echo "worker $W start $(date '+%F %T') threads $T device $DEV args $ARGS $EXTRA"; [ "$DEV" = cuda ] && nvidia-smi -L; } >> $WLOG
while read -r net; do
  [ -z "$net" ] && continue
  source ~/masks2/config.sh
  p=${net%:*}; s=${net#*:}
  [ -f $OUTDIR/${p}_s${s}_components.npz ] && continue
  [ $(date +%s) -gt $SUBMIT_DEADLINE ] && break
  [ -f ~/masks2/STOP ] && break
  mkdir ~/masks2/claims/${p}_s${s} 2>/dev/null || continue
  echo "$(hostname) $W $(date '+%F %T') claims $net" >> ~/masks2/claims/${p}_s${s}/who
  echo "$(date '+%F %T') claims $net" >> $WLOG
  NLOG=$LOGDIR/$(hostname)_${p}_s${s}.log
  { hostname; echo "worker $W net $net start $(date '+%F %T') device $DEV"; } > $NLOG
  nice -n 10 $PY -u results/scripts/lesion_components_k50.py --only $net --threads $T --device $DEV $EXTRA $ARGS >> $NLOG 2>&1 < /dev/null
  rc=$?
  echo "EXIT $rc $(date '+%F %T')" >> $NLOG
  echo "$(date '+%F %T') $net exit $rc: $(grep components.npz $NLOG | tail -1 | cut -c1-200)" >> $WLOG
  if [ $rc -ne 0 ]; then
    n=$(cat ~/masks2/fails_${p}_s${s} 2>/dev/null || echo 0); n=$((n+1)); echo $n > ~/masks2/fails_${p}_s${s}
    if [ $n -lt 2 ]; then mv ~/masks2/claims/${p}_s${s} ~/masks2/claims/retry_${p}_s${s}_$(date +%s); fi
  fi
done < ~/masks2/queue.txt
echo "$(date '+%F %T') worker $W finished" >> $WLOG
