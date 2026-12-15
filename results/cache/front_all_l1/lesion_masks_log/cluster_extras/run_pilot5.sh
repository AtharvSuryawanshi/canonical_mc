PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
export CMC_FRONT=l1
L="--lams 0.002 0.005 0.01 0.02 0.05 --steps 200 --anneal 100"
for net in control:0 f10:0; do n=${net/:/_}
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --keep0 0.5 > ~/masks/pilot5/${n}_k5.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --keep0 0.2 > ~/masks/pilot5/${n}_k2.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --keep0 0.5 --mu 5 > ~/masks/pilot5/${n}_k5_mu5.log 2>&1 &
done
