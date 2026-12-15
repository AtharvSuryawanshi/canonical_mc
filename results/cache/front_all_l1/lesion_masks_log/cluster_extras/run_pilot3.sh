PY=/opt/software/conda/userenvs/miniconda/go23tan/cmc_env/bin/python
export CMC_FRONT=l1
for net in control:0 f10:0; do n=${net/:/_}
 nice -n 10 $PY -u ~/masks/pilot.py $net --anneal 50 --steps 300 --lams 0.002 0.005 0.01 0.02 0.05 > ~/masks/pilot3/${n}_a50.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net --anneal 50 --steps 300 --margin 0.05 --lams 0.002 0.005 0.01 0.02 0.05 > ~/masks/pilot3/${n}_a50_m05.log 2>&1 &
 nice -n 10 $PY -u ~/masks/pilot.py $net --anneal 200 --steps 300 --margin 0.05 --lams 0.002 0.005 0.01 0.02 0.05 > ~/masks/pilot3/${n}_a200_m05.log 2>&1 &
done
