#!/bin/bash
# Self-contained driver (tmux session 'masks'): keeps N_LOCAL local workers alive on amygdala and N_SLURM cpu-parallel
# Slurm workers queued, logs progress every 10 min to the main log, writes the final summary + scp commands at the end.
source ~/masks/config.sh
cd /home/go23tan/canonical_mc
echo "$(date '+%F %T') DRIVER start on $(hostname): N_LOCAL=$N_LOCAL x $T_LOCAL threads, N_SLURM=$N_SLURM x $T_SLURM cpus; ARGS=$ARGS; claim deadline $(date -d @$CLAIM_DEADLINE '+%F %T'), hard end $(date -d @$HARD_END '+%F %T')" >> $MAINLOG
declare -A LPID
remaining() {  # networks still to do that may still be claimed
  local n=0; local now=$(date +%s)
  while read -r net; do p=${net%:*}; s=${net#*:}
    [ -f $OUTDIR/${p}_s${s}_masks.npz ] && continue
    [ "$s" != "0" ] && [ $now -gt $CLAIM_DEADLINE ] && [ ! -d ~/masks/claims/${p}_s${s} ] && continue
    n=$((n+1)); done < ~/masks/queue.txt; echo $n; }
unclaimed() { local n=0; local now=$(date +%s)
  while read -r net; do p=${net%:*}; s=${net#*:}
    [ -f $OUTDIR/${p}_s${s}_masks.npz ] && continue; [ -d ~/masks/claims/${p}_s${s} ] && continue
    [ "$s" != "0" ] && [ $now -gt $CLAIM_DEADLINE ] && continue
    n=$((n+1)); done < ~/masks/queue.txt; echo $n; }
last=0
while true; do
  now=$(date +%s)
  [ $now -gt $HARD_END ] && { echo "$(date '+%F %T') DRIVER: hard end reached" >> $MAINLOG; break; }
  [ -f ~/masks/STOP ] && { echo "$(date '+%F %T') DRIVER: STOP file" >> $MAINLOG; break; }
  rem=$(remaining); unc=$(unclaimed)
  [ $rem -eq 0 ] && { echo "$(date '+%F %T') DRIVER: all claimable networks done" >> $MAINLOG; break; }
  if [ $unc -gt 0 ]; then
    for i in $(seq 1 $N_LOCAL); do
      if [ -z "${LPID[$i]}" ] || ! kill -0 ${LPID[$i]} 2>/dev/null; then
        source ~/masks/config.sh
        [ $i -gt $N_LOCAL ] && continue
        bash ~/masks/worker.sh local$i $T_LOCAL & LPID[$i]=$!
        echo "$(date '+%F %T') DRIVER: started local worker $i pid ${LPID[$i]}" >> $MAINLOG
      fi
    done
    ns=$(squeue -u $USER -h -n masks_w | wc -l)
    if [ $ns -lt $N_SLURM ]; then
      tl=$(( (HARD_END - now) / 60 )); [ $tl -gt 30 ] && for j in $(seq $((ns+1)) $N_SLURM); do
        jid=$(sbatch --parsable -p cpu-parallel -J masks_w -c $T_SLURM --mem 4800M -t $tl -o $LOGDIR/slurm_%j.out \
              --wrap "hostname; bash ~/masks/worker.sh slurm\$SLURM_JOB_ID $T_SLURM")
        echo "$(date '+%F %T') DRIVER: submitted slurm worker $jid (-t $tl min)" >> $MAINLOG
      done
    fi
  fi
  if [ $((now - last)) -ge 600 ]; then
    done_n=$(ls $OUTDIR/*_masks.npz 2>/dev/null | wc -l)
    running=$(for d in ~/masks/claims/*_s?; do b=$(basename $d); [ -f $OUTDIR/${b}_masks.npz ] || echo -n "$b "; done)
    echo "$(date '+%F %T') PROGRESS: $done_n masks.npz done, $rem remaining ($unc unclaimed); running: $running; slurm: $(squeue -u $USER -h -n masks_w -o '%i:%T:%N' | tr '\n' ' '); load $(cut -d' ' -f1 /proc/loadavg)" >> $MAINLOG
    last=$now
  fi
  sleep 60
done
echo "$(date '+%F %T') DRIVER: waiting for running workers" >> $MAINLOG
for i in "${!LPID[@]}"; do wait ${LPID[$i]} 2>/dev/null; done
while [ $(squeue -u $USER -h -n masks_w -t R | wc -l) -gt 0 ]; do sleep 60; done
scancel -u $USER -n masks_w 2>/dev/null
CMC_FRONT=l1 $PY results/scripts/lesion_masks.py --summary >> $MAINLOG 2>&1
echo "$(date '+%F %T') DRIVER: finished; $(ls $OUTDIR/*_masks.npz | wc -l) networks" >> $MAINLOG
bash ~/masks/scp_cmds.sh >> $MAINLOG
