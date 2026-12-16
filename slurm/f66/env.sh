# Sourced by the f66 jobs: conda env, the f66 network set, the shared state directory (logs, queue, claims: not git).
source /opt/software/lmod/lmod/init/bash
module use /opt/software/modulefiles
module load miniconda3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:-cmc_env}"
export MPLBACKEND=Agg CMC_FRONT=f66
export F66_STATE="${F66_STATE:-$HOME/f66}"
export CPU_PARTS="weights,sparse,tv,l2l,l2ltop,motifs9,motifs9d,popsparse,hebb"
cd /home/go23tan/canonical_mc
