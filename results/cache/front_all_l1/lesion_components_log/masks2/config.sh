# sourced by driver.sh and worker.sh (re-read each loop: edit to change worker counts)
PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
LOGDIR=/home/go23tan/canonical_mc/results/cache/front_all_l1/lesion_components_log
OUTDIR=/home/go23tan/canonical_mc/results/cache/front_all_l1/l1front
MAINLOG=$LOGDIR/tuwzc1n-amygdala_2026-12-14.log
ARGS=""                      # extra args for lesion_components_k50.py (set after the pilot)
N_LOCAL=0; T_LOCAL=16        # amygdala workers (nice 10; <= half the 112 cores)
N_SLURM=0; T_SLURM=16        # cpu-parallel workers
N_GPU=2                      # gpu partition workers (1 A40 each)
SUBMIT_DEADLINE=1797299400   # 2026-12-15 02:50: no new claims / submissions after this
HARD_END=1797306600          # 2026-12-15 04:50
