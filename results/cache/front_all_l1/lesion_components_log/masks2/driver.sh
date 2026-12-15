#!/bin/bash
# Driver (tmux session comp_agent window 'driver'): keeps N_LOCAL local workers on amygdala, N_SLURM cpu-parallel and
# N_GPU gpu Slurm workers alive while unclaimed networks remain and before SUBMIT_DEADLINE; logs progress every 10 min.
source ~/masks2/config.sh
cd /home/go23tan/canonical_mc
echo "$(date '+%F %T') DRIVER start on $(hostname): local $N_LOCAL x $T_LOCAL, slurm cpu $N_SLURM x $T_SLURM, gpu $N_GPU; ARGS=$ARGS" >> $MAINLOG
declare -A LPID
unclaimed() { local n=0
  while read -r net; do [ -z "$net" ] && continue; p=${net%:*}; s=${net#*:}
    [ -f $OUTDIR/${p}_s${s}_components.npz ] && continue; [ -d ~/masks2/claims/${p}_s${s} ] && continue
    n=$((n+1)); done < ~/masks2/queue.txt; echo $n; }
last=0
while true; do
  source ~/masks2/config.sh
  now=$(date +%s)
  [ $now -gt $SUBMIT_DEADLINE ] && { echo "$(date '+%F %T') DRIVER: submit deadline reached" >> $MAINLOG; break; }
  [ -f ~/masks2/STOP ] && { echo "$(date '+%F %T') DRIVER: STOP file" >> $MAINLOG; break; }
  unc=$(unclaimed)
  [ $unc -eq 0 ] && { echo "$(date '+%F %T') DRIVER: nothing left to claim" >> $MAINLOG; break; }
  tl=$(( (HARD_END - now) / 60 - 20 ))
  for i in $(seq 1 $N_LOCAL); do
    if [ -z "${LPID[$i]}" ] || ! kill -0 ${LPID[$i]} 2>/dev/null; then
      bash ~/masks2/worker.sh local$i $T_LOCAL cpu & LPID[$i]=$!
      echo "$(date '+%F %T') DRIVER: started local worker $i pid ${LPID[$i]}" >> $MAINLOG
    fi
  done
  ns=$(squeue -u $USER -h -n comp_w | wc -l)
  if [ $ns -lt $N_SLURM ] && [ $tl -gt 60 ]; then for j in $(seq $((ns+1)) $N_SLURM); do
    jid=$(sbatch --parsable -p cpu-parallel -J comp_w -c $T_SLURM --mem 4800M -t $tl -o $LOGDIR/slurm_%j.out \
          --wrap "hostname; bash ~/masks2/worker.sh slurm\$SLURM_JOB_ID $T_SLURM cpu")
    echo "$(date '+%F %T') DRIVER: submitted cpu worker $jid (-t $tl min)" >> $MAINLOG; done; fi
  ng=$(squeue -u $USER -h -n comp_g | wc -l)
  if [ $ng -lt $N_GPU ] && [ $tl -gt 60 ]; then for j in $(seq $((ng+1)) $N_GPU); do
    jid=$(sbatch --parsable -p gpu --gres=gpu:1 -J comp_g -c 8 --mem 16G -t $tl -o $LOGDIR/slurm_%j.out \
          --wrap "hostname; bash ~/masks2/worker.sh gpu\${SLURM_JOB_ID}a 4 cuda & sleep 30; bash ~/masks2/worker.sh gpu\${SLURM_JOB_ID}b 4 cuda & wait")
    echo "$(date '+%F %T') DRIVER: submitted gpu worker $jid (-t $tl min)" >> $MAINLOG; done; fi
  if [ $((now - last)) -ge 600 ]; then
    done_n=$(ls $OUTDIR/*_components.npz 2>/dev/null | wc -l)
    running=$(for d in ~/masks2/claims/*_s?; do [ -d "$d" ] || continue; b=$(basename $d); [ -f $OUTDIR/${b}_components.npz ] || echo -n "$b "; done)
    echo "$(date '+%F %T') PROGRESS: $done_n components.npz done, $unc unclaimed; running: $running; slurm: $(squeue -u $USER -h -o '%j:%i:%T:%N' | tr '\n' ' '); load $(cut -d' ' -f1 /proc/loadavg)" >> $MAINLOG
    last=$now
  fi
  sleep 60
done
echo "$(date '+%F %T') DRIVER: loop ended; workers finish their current network" >> $MAINLOG
