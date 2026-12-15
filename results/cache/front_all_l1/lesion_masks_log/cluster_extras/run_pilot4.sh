PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
export CMC_FRONT=l1
L="--lams 0.002 0.005 0.01 0.02 0.05 --steps 250 --anneal 100"
for net in control:0 f10:0; do n=${net/:/_}
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --cap 1.0 > ~/masks/pilot4/${n}_acc.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --cap 1.0 --tau-ang 0.4 --mu 5 > ~/masks/pilot4/${n}_acc_t4_mu5.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net $L --cap 1.0 --w-loss 0.5 --lr 0.2 > ~/masks/pilot4/${n}_acc_wl5_lr2.log 2>&1 &
done
