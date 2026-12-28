#!/bin/bash
# full pipeline after build.sh and data download; about 6 h on two cores
cd "$(dirname "$0")"; set -e
if [ "$1" = all ]; then python3 src/forecast.py BLUE HPC2N SP2 PIK ANL CTC; python3 experiments/grid.py tune > results/tune.log; python3 experiments/select_settings.py; fi
(for sd in 0 1 2; do for t in BLUE HPC2N SP2 PIK ANL CTC; do for m in sac sacmpc; do echo $m $t $sd; done; done; done) > results/sacjobs.txt
python3 experiments/grid.py test > results/test.log
xargs -P 2 -L 1 python3 src/sac.py < results/sacjobs.txt > results/sac.log 2>&1
python3 experiments/extra.py > results/extra.log 2>&1
python3 experiments/forecasters.py > results/forecasters.log 2>&1
python3 experiments/analyse.py > results/analysis.txt 2>&1
echo finished > results/done.txt
