# sourced by driver.sh and worker.sh (edit to change worker counts; the driver re-reads N_LOCAL when restarting)
PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
LOGDIR=/home/go23tan/canonical_mc/results/cache/front_all_l1/lesion_masks_log
OUTDIR=/home/go23tan/canonical_mc/results/cache/front_all_l1/l1front
MAINLOG=$LOGDIR/tuwzc1n-amygdala_2026-12-11.log
ARGS=""
N_LOCAL=5
T_LOCAL=8
N_SLURM=6
T_SLURM=16
CLAIM_DEADLINE=1797039000   # seeds 1,2: no new claims after this
HARD_END=1797046200         # 12 h after the agent start (16:36)
