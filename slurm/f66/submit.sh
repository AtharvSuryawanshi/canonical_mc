#!/bin/bash
# Submit the whole f66 chain (PLAN.md in results/cache/front_all_f66). Run on the login node from anywhere.
#   1a f66_cpu  array 0-7, CPU parts                                   (no dependency)
#   1b+2 f66_gpu x2, one A40 each: lesion,lesionw shard, then fingerprint + k50 workers on the shared queue
#   retry f66_gpu x1 after both (afterany), fresh claims: every network still missing an output
#   3 f66_final after everything (afterany): gaps, tables, histograms, summary, checks, DONE.txt
set -euo pipefail
cd /home/go23tan/canonical_mc
STATE=$HOME/f66; mkdir -p $STATE/logs
PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
CMC_FRONT=f66 $PY - > $STATE/queue.txt <<'PYEOF'
import sys; sys.path.insert(0, "results/scripts")
from front_all import networks
d = networks()
order = sorted(d.itertuples(), key=lambda r: (r.point != "control", r.seed, r.point))   # control, then seed 0 of all points, ...
print("\n".join(f"{r.point}:{r.seed}" for r in order))
PYEOF
echo "queue: $(wc -l < $STATE/queue.txt) networks"
NS=8
j1=$(sbatch --parsable --array=0-$((NS-1)) slurm/f66/cpu.sjob $NS)
g1=$(sbatch --parsable slurm/f66/gpu.sjob 0 2 $STATE/claims_r1)
g2=$(sbatch --parsable slurm/f66/gpu.sjob 1 2 $STATE/claims_r1)
g3=$(sbatch --parsable --dependency=afterany:$g1:$g2 slurm/f66/gpu.sjob 0 1 $STATE/claims_r2)
f=$(sbatch --parsable --dependency=afterany:$j1:$g3 slurm/f66/final.sjob)
echo "cpu $j1 gpu $g1 $g2 retry $g3 final $f" | tee $STATE/jobs.txt
